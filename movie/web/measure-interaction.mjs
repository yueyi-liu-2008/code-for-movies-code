// Project the same editable meshes and two-link arms used by the guide renderer.
import { readFileSync } from 'node:fs';
import * as THREE from './vendor/three.module.js';
import { makeWhiteModels } from './white-model.js';
import { makeHandContacts } from './hand-contact.js';

const {world, shots, samples, width, height, prop_colors, identity_colors} = JSON.parse(readFileSync(0, 'utf8'));
const figures = makeWhiteModels(THREE, world, prop_colors ?? {}, identity_colors ?? {});
const byId = new Map(figures.map(f => [f.entity.id, f]));
const poseHands = makeHandContacts(THREE, figures);
const vec = () => new THREE.Vector3();
const position = node => node.getWorldPosition(vec());
const camera = new THREE.PerspectiveCamera(45, width / height, .03, 250);
const ray = new THREE.Raycaster();
const project = p => {
  const q = p.clone().project(camera);
  return q.z >= -1 && q.z <= 1 ? [(q.x + 1)*width/2, (1-q.y)*height/2] : [-width, -height];
};

function distanceToProp(p, items) {
  const tri = new THREE.Triangle(), nearest = vec();
  let best = Infinity;
  for (const m of items) {
    const g = m.geometry, pos = g.getAttribute('position');
    const indices = g.index;
    const at = (v, i) => v.fromBufferAttribute(pos, indices ? indices.getX(i) : i).applyMatrix4(m.matrixWorld);
    const n = indices ? indices.count : pos.count;
    for (let i=0; i<n; i+=3) {
      at(tri.a, i); at(tri.b, i+1); at(tri.c, i+2);
      const gap = p.distanceTo(tri.closestPointToPoint(p, nearest));
      if (Number.isFinite(gap)) best = Math.min(best, gap);
    }
  }
  return best;
}

function inspect(sample) {
  const {shot: index, frame, entities, lens, event, barriers} = sample;
  for (const f of figures) {
    const state = entities[f.entity.id];
    f.root.visible = !!state;
    if (state) { f.root.position.fromArray(state[0]); f.root.rotation.y = state[1]; }
  }
  poseHands(shots[index], frame);
  const visible = [], owner = new Map();
  for (const f of figures.filter(f => f.root.visible)) {
    f.root.updateMatrixWorld(true);
    f.root.traverse(obj => { if (obj.isMesh && !obj.userData.nonRay) { visible.push(obj); owner.set(obj, f.entity.id); } });
  }
  camera.position.fromArray(lens.position);
  camera.lookAt(...lens.target);
  camera.fov = lens.fov;
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld(true);

  const prop = byId.get(event.prop);
  const propMeshes = visible.filter(m => owner.get(m) === event.prop);
  const palms = {};
  for (const [id, sides] of [[event.giver, [event.giving_hand]], [event.receiver, event.taking_hands]]) {
    palms[id] = sides.flatMap(side => {
      const node = byId.get(id).nodes.get('hand_' + side);
      if (!node) return [];
      const p = position(node);
      return [{side, xy: project(p), gap_cm: Math.round(distanceToProp(p, propMeshes)*1000)/10}];
    });
  }

  const rails = [];
  for (const [eid, pid, axis] of barriers) {
    const f = byId.get(eid), node = f.nodes.get(pid);
    if (!f.root.visible) continue;
    // The visible walking surfaces are on opposite sides of this straight span.
    const p = position(node), direction = vec().setComponent(axis, 1).applyQuaternion(node.getWorldQuaternion(new THREE.Quaternion()));
    const normal = vec().set(direction.z, 0, -direction.x).normalize();
    const signs = [event.giver, event.receiver].map(a => position(byId.get(a).root).sub(p).dot(normal));
    const part = f.entity.parts.find(p => p.id === pid);
    const points = [];
    for (let i=0;i<=24;i++) {
      const pt = node.localToWorld(vec().setComponent(axis, (i/25 - .48)*part.size[axis]));
      const xy = project(pt);
      if (xy[0] < 3 || xy[0] >= width-3 || xy[1] < 3 || xy[1] >= height-3) continue;
      ray.set(camera.position, pt.clone().sub(camera.position).normalize());
      const hit = ray.intersectObjects(visible, false)[0]?.object;
      if (hit?.parent === node) points.push(xy);
    }
    rails.push({entity: eid, part: pid, opposite_sides: signs[0] * signs[1] < 0, visible_points: points});
  }
  return {palms, rails};
}
process.stdout.write(JSON.stringify(samples.map(inspect)));
