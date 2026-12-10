import * as THREE from '../vendor/three.module.js';
import { makeWhiteModels } from './white-model.js';
import { guideLighting } from './lighting.js';
import { makeHandContacts } from './hand-contact.js';
import { makeWalkCycles } from './walk-cycle.js';

const data = await fetch('./scene.json').then(response => response.json());
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true, logarithmicDepthBuffer: true });
renderer.setPixelRatio(new URLSearchParams(location.search).get('samples') === '2' ? 2 : 1);
renderer.setSize(data.width, data.height);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.9;
document.body.appendChild(renderer.domElement);

const MOOD_PRESETS = {
  day: {
    mood: 'day',
    background: '#cfd9e0',
    hemiSky: 0xf7faff, hemiGround: 0x85817b, hemiIntensity: 1.30,
    keyColor: 0xfff1df, keyIntensity: 2.55,
    rimColor: 0xe2efff, rimIntensity: 1.00,
  },
  dusk: {
    mood: 'dusk',
    background: '#8b98a4',
    hemiSky: 0xd8e2ec, hemiGround: 0x62656a, hemiIntensity: 1.00,
    keyColor: 0xffe8cf, keyIntensity: 1.95,
    rimColor: 0xc7dcff, rimIntensity: 0.85,
  },
  interior: {
    mood: 'interior',
    background: '#525a64',
    hemiSky: 0xeff3f8, hemiGround: 0x6b6862, hemiIntensity: 1.10,
    keyColor: 0xfff0dc, keyIntensity: 2.05,
    rimColor: 0xd7e7ff, rimIntensity: 0.85,
  },
  night: {
    mood: 'night',
    background: '#1d2430',
    hemiSky: 0x6b82a3, hemiGround: 0x2b2f38, hemiIntensity: 0.62,
    keyColor: 0xdce8ff, keyIntensity: 1.35,
    rimColor: 0x9ab8e8, rimIntensity: 0.72,
  },
};

const worldScenesById = new Map((data.world.scenes ?? []).map(s => [s.id, s]));

function inferShotMood(shot) {
  const sceneMeta = shot ? worldScenesById.get(shot.scene_id) : null;
  const enc = sceneMeta?.enclosure;
  const hasEncParts = Boolean(enc && ((enc.ceiling?.length ?? 0) > 0 || (enc.walls?.length ?? 0) >= 3));
  const hasShellEntity = Boolean(shot) && (data.world.entities ?? []).some(e =>
    e.scene_id === shot.scene_id &&
    e.kind === 'architecture' &&
    (e.parts ?? []).some(p => p.id === 'ceiling'));
  const enclosed = hasEncParts || hasShellEntity;
  const nightRe = /\b(?:night|nighttime|midnight|moonlight|moonlit|after dark|pitch[- ]dark|darkness|streetlamp)\b|夜里|夜晚|夜间|深夜|黑夜|月光|路灯亮/i;
  const duskRe = /\b(?:dusk|twilight|dawn|sunrise|sunset|overcast|rain|rainy|drizzle|storm|fog|mist|dim|gloomy|cloudy)\b|黄昏|傍晚|黎明|清晨|阴天|阴雨|小雨|微光|薄雾/i;
  const dayRe = /\b(?:day|daytime|daylight|sunny|noon|midday|afternoon|bright sun)\b|白天|晴天|正午|日光/i;
  const matchMood = text => {
    if (!text) return null;
    if (nightRe.test(text)) return MOOD_PRESETS.night;
    if (duskRe.test(text)) return MOOD_PRESETS.dusk;
    if (dayRe.test(text)) return enclosed ? MOOD_PRESETS.interior : MOOD_PRESETS.day;
    return null;
  };
  return (
    matchMood(shot?.description) ??
    matchMood(sceneMeta?.description) ??
    matchMood(data.look) ??
    (enclosed ? MOOD_PRESETS.interior : MOOD_PRESETS.day)
  );
}

const scene = new THREE.Scene();
scene.background = new THREE.Color('#cfd9e0');

let fallbackGround;
if (!Array.isArray(data.world.connections)) {
  fallbackGround = new THREE.Mesh(
    new THREE.PlaneGeometry(100, 100),
    new THREE.MeshStandardMaterial({ color: '#dcdad2', roughness: 0.95 }),
  );
  fallbackGround.receiveShadow = true;
  fallbackGround.rotation.x = -Math.PI / 2;
  fallbackGround.position.y = -0.002;
  scene.add(fallbackGround);
}

const camera = new THREE.PerspectiveCamera(45, data.width / data.height, 0.12, 160);
const propColors = new Map(Object.entries(data.prop_colors ?? {}));
const identityColors = new Map(Object.entries(data.identity_colors ?? {}));
const entities = makeWhiteModels(THREE, data.world, propColors, identityColors);
const poseWalk = makeWalkCycles(THREE, entities, data.fps ?? 24);
const poseHands = makeHandContacts(THREE, entities);
// Older scenes may already contain a modeled ground without connectivity metadata.
// Keep the default plane only for views that actually lack a ground surface.
const floorOwners = new Set((data.world.scenes ?? []).flatMap(s =>
  (s.enclosure?.floor ?? []).map(ref => ref.entity_id)));
const modeledGround = entities.filter(({ entity }) => floorOwners.has(entity.id) ||
  (entity.kind === 'architecture' && entity.parts.some(part =>
    /(?:^|[_ -])(?:floor|ground|paving|pavement|roadbed)(?:$|[_ -](?:slab|surface|plane)$)/i.test(part.id)
    && part.shape === 'box' && part.size[1] < Math.min(part.size[0], part.size[2]))));
scene.add(...entities.map(({ root }) => root));
const lightAt = guideLighting(THREE, renderer, scene, entities);
const shots = data.shots.map(shot => ({
  ...shot,
  tracks: new Map(shot.tracks.map(track => [track.entity_id, track])),
  visibleScenes: new Set(shot.visible_scene_ids ?? [shot.scene_id]),
  hiddenEntities: new Set(shot.hidden_entity_ids ?? []),
  heldPoses: new Map(Object.entries(shot.held_poses ?? {})),
}));

function surround(keys, frame) {
  if (frame <= keys[0].frame) return [keys[0], keys[0], 0];
  const after = keys.findIndex(key => key.frame > frame);
  if (after === -1) return [keys.at(-1), keys.at(-1), 0];
  const previous = keys[after - 1];
  const following = keys[after];
  return [previous, following, (frame - previous.frame) / (following.frame - previous.frame)];
}

function blendVector(start, end, weight) {
  return start.map((value, index) => THREE.MathUtils.lerp(value, end[index], weight));
}

function blendYaw(start, end, weight) {
  const smallestTurn = Math.atan2(Math.sin(end - start), Math.cos(end - start));
  return start + weight * smallestTurn;
}

let cameraState;
function seek(time) {
  const frame = THREE.MathUtils.clamp(Math.round(time * data.fps), 0, data.frames - 1);
  const shot = shots.find(shot => frame >= shot.start_frame && frame < shot.end_frame);
  const [previousCamera, followingCamera, cameraWeight] = surround(shot.camera, frame);
  camera.position.fromArray(blendVector(previousCamera.position, followingCamera.position, cameraWeight));
  const target = blendVector(previousCamera.target, followingCamera.target, cameraWeight);
  camera.lookAt(...target);
  camera.fov = THREE.MathUtils.lerp(previousCamera.fov, followingCamera.fov, cameraWeight);
  camera.updateProjectionMatrix();

  for (const { entity, root } of entities) {
    const track = shot.tracks.get(entity.id);
    const resting = shot.heldPoses.get(entity.id) ?? entity;
    root.visible = !shot.hiddenEntities.has(entity.id) && (Boolean(track) || shot.visibleScenes.has(resting.scene_id));
    if (!root.visible) continue;
    // Apply whole-entity trajectories before solving any authored hand contacts.
    const [previous, next, weight] = track ? surround(track.keys, frame) : [resting, resting, 0];
    root.position.fromArray(blendVector(previous.position, next.position, weight));
    root.rotation.y = blendYaw(previous.yaw, next.yaw, weight);
  }
  poseWalk(shot, frame);
  poseHands(shot, frame);
  if (fallbackGround) fallbackGround.visible = !modeledGround.some(({ root }) => root.visible);
  const moodState = inferShotMood(shot);
  scene.background.set(moodState.background);
  lightAt(...target, moodState);

  cameraState = {
    frame,
    time: frame / data.fps,
    scene_id: shot.scene_id,
    visible_scene_ids: [...shot.visibleScenes],
    hard_cut: frame !== 0 && frame === shot.start_frame,
    position: camera.position.toArray(),
    target,
    quaternion: camera.quaternion.toArray(),
    fov: camera.fov,
  };
  renderer.render(scene, camera);
}

// Calibration samples the same visible triangle meshes and lens as the submitted guide.
function calibrate(spec) {
  camera.position.fromArray(spec.camera.position);
  camera.lookAt(...spec.camera.target);
  camera.fov = spec.camera.fov;
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld(true);
  const moodState = inferShotMood(shots[0]);
  scene.background.set(moodState.background);
  lightAt(...spec.camera.target, moodState);
  renderer.render(scene, camera);
  const roots = new Map(entities.filter(({root}) => root.visible).map(({entity, root}) => [root, entity.id]));
  if (fallbackGround?.visible) roots.set(fallbackGround, '__ground__');
  const meshes = [];
  for (const [root, id] of roots) {
    root.traverseVisible(object => {
      if (object.isMesh && !object.userData.clearPane && !object.userData.nonRay) meshes.push([object, id]);
    });
  }
  const ray = new THREE.Raycaster();
  const owners = new Map(meshes);
  const objects = [...owners.keys()];
  // Each extent comes from the complete visible mesh, including unmarked parts.
  // Pixel projection of these points can be refined locally without another scene export.
  if (Array.isArray(spec.bounds_entities)) {
    const requested = new Set(spec.bounds_entities);
    const vertices = new Map();
    const point = new THREE.Vector3();
    for (const [object, id] of meshes) {
      if (!requested.has(id)) continue;
      if (!vertices.has(id)) vertices.set(id, new Map());
      const distinct = vertices.get(id);
      const positions = object.geometry.getAttribute('position');
      if (!positions) continue;
      for (let i = 0; i < positions.count; i += 1) {
        point.fromBufferAttribute(positions, i).applyMatrix4(object.matrixWorld);
        const xyz = [point.x, point.y, point.z].map(value => Math.round(value * 1e5) / 1e5);
        distinct.set(xyz.join(','), xyz);
      }
    }
    const bounds = {};
    for (const [id, table] of vertices) {
      const xyz = [...table.values()];
      if (!xyz.length) continue;
      const silhouette = Array.from({length: 16}, (_, i) => ({
        dx: Math.cos(i * Math.PI / 8), dy: Math.sin(i * Math.PI / 8), score: -Infinity, point: null,
      }));
      let clipped = false;
      for (const v of xyz) {
        point.fromArray(v).project(camera);
        if (Math.abs(point.x) >= 0.995 || Math.abs(point.y) >= 0.995 || Math.abs(point.z) >= 1) {
          clipped = true;
          break;
        }
        for (const edge of silhouette) {
          const score = point.x * edge.dx + point.y * edge.dy;
          if (score > edge.score) { edge.score = score; edge.point = v; }
        }
      }
      if (clipped) continue;
      // Only use full mesh bounds if the extremities can be seen from this pose.
      // A ray exactly on a vertex can miss its triangle. A closer different mesh
      // is positive occlusion evidence, while a hit behind the vertex is irrelevant.
      const occluded = silhouette.some(edge => {
        point.fromArray(edge.point).sub(camera.position);
        const distance = point.length();
        ray.set(camera.position, point.normalize());
        const hit = ray.intersectObjects(objects, false)[0];
        return hit && owners.get(hit.object) !== id && hit.distance + 0.005 < distance;
      });
      if (!occluded) bounds[id] = xyz;
    }
    return {hits: bounds};
  }
  const pixels = spec.points ?? [];
  const hits = pixels.map(({xy, entity}) => {
    // At a silhouette a rounded model estimate can land just outside the requested
    // part. Snap only to its known entity within one percent of the image.
    const offsets = [[0, 0], [0, .45], [0, -.45], [.45, 0], [-.45, 0],
                     [0, .9], [0, -.9], [.9, 0], [-.9, 0]];
    for (const [dx, dy] of offsets) {
      ray.setFromCamera(new THREE.Vector2((xy[0]+dx)/50-1, 1-(xy[1]+dy)/50), camera);
      const hit = ray.intersectObjects(objects, false)[0];
      if (hit && (!entity || entity === owners.get(hit.object))) {
        return {world: hit.point.toArray(), entity: owners.get(hit.object), sample: [xy[0]+dx,xy[1]+dy]};
      }
      if (!entity) break;
    }
    return null;
  });
  return {hits, png: spec.still ? renderer.domElement.toDataURL('image/png').split(',')[1] : null};
}

window.reconstruction = { seek, calibrate, pause() {}, getCameraState: () => cameraState };
seek(0);
