// Coarse, two-link reaching on the existing editable arm hierarchy.
export function makeHandContacts(THREE, figures) {
  const entities = new Map(figures.map(item => [item.entity.id, item]));
  const arms = new Map();
  const posed = new Set();
  for (const {entity, nodes} of figures) {
    if (entity.kind !== 'person' || !nodes) continue;
    const parts = new Map(entity.parts.map(p => [p.id, p]));
    const sides = new Map();
    for (const side of ['left', 'right']) {
      const upper = nodes.get('upper_arm_' + side);
      const fore = nodes.get('forearm_' + side);
      const hand = nodes.get('hand_' + side);
      if (!upper || fore?.parent !== upper || hand?.parent !== fore) continue;
      const pivot = part => new THREE.Vector3(0, parts.get(part + side).size[1] / 2, 0);
      sides.set(side, {
        upper, fore, hand, shoulder: pivot('upper_arm_'), elbow: pivot('forearm_'),
        rest: [upper, fore].map(joint => [joint.position.clone(), joint.quaternion.clone()]),
      });
    }
    arms.set(entity.id, sides);
  }

  function swing(joint, pivot, fixed, from, to) {
    // The stored groups are centered on the mesh. Rotate about its anatomical
    // end, leaving the true joint fixed and preserving all descendant details.
    const delta = new THREE.Quaternion().setFromUnitVectors(from.normalize(), to.normalize());
    const rotated = delta.multiply(joint.getWorldQuaternion(new THREE.Quaternion()));
    const parentRotation = joint.parent.getWorldQuaternion(new THREE.Quaternion());
    joint.quaternion.copy(parentRotation.invert().multiply(rotated));
    joint.position.copy(joint.parent.worldToLocal(fixed.clone()))
      .sub(pivot.clone().applyQuaternion(joint.quaternion));
    joint.updateWorldMatrix(false, true);
  }

  function reach(id, side, prop, blend, useBoth) {
    const arm = arms.get(id)?.get(side);
    if (!arm || blend <= 0) return;
    // Reset only the IK-controlled arm to rest before solving so non-carrying arms keep walk-cycle swing.
    [arm.upper, arm.fore].forEach((node, i) => {
      node.position.copy(arm.rest[i][0]);
      node.quaternion.copy(arm.rest[i][1]);
    });
    arm.upper.updateWorldMatrix(false, true);
    const actor = entities.get(id).root;
    const shoulder = arm.upper.localToWorld(arm.shoulder.clone());
    const elbow = arm.fore.localToWorld(arm.elbow.clone());
    const hand = arm.hand.getWorldPosition(new THREE.Vector3());
    const [width, height, depth] = prop.entity.size;
    const target = prop.root.localToWorld(new THREE.Vector3(0, height * .45, 0));
    const sideSign = side === 'left' ? -1 : 1;
    const actorRotation = actor.getWorldQuaternion(new THREE.Quaternion());
    // Two palms contact opposite flanks of a small prop; a single hand follows
    // the facing surface. Never pull the tracked object toward a hand.
    const offset = useBoth
      ? new THREE.Vector3(sideSign, 0, 0).applyQuaternion(actorRotation)
      : shoulder.clone().sub(target).setY(0).normalize();
    const localOffset = offset.clone().applyQuaternion(prop.root.getWorldQuaternion(new THREE.Quaternion()).invert());
    const radius = .42 * (Math.abs(localOffset.x) * width + Math.abs(localOffset.z) * depth);
    target.addScaledVector(offset, Math.min(radius, .09));
    target.lerpVectors(hand, target.clone(), blend);
    const aim = target.clone().sub(shoulder);
    const a = shoulder.distanceTo(elbow), b = elbow.distanceTo(hand);
    if (a < 1e-5 || b < 1e-5 || aim.lengthSq() < 1e-8) return;
    const distance = THREE.MathUtils.clamp(aim.length(), Math.abs(a-b) + 1e-5, a+b-1e-5);
    aim.normalize();
    const along = (a*a - b*b + distance*distance) / (2*distance);
    const bend = Math.sqrt(Math.max(0, a*a - along*along));
    const pole = new THREE.Vector3(.45 * sideSign, -1, -.12).applyQuaternion(actorRotation);
    pole.addScaledVector(aim, -pole.dot(aim));
    if (pole.lengthSq() < 1e-6) pole.crossVectors(aim, new THREE.Vector3(0, 0, 1));
    pole.normalize();
    // While extending/retracting, also ease the bend plane from the authored
    // rest elbow so a smooth palm path does not hide a popping elbow.
    const restPole = elbow.clone().sub(shoulder);
    restPole.addScaledVector(aim, -restPole.dot(aim));
    if (blend < 1 && restPole.lengthSq() > 1e-8) {
      restPole.normalize();
      const turn = new THREE.Quaternion().setFromUnitVectors(restPole, pole);
      pole.copy(restPole).applyQuaternion(new THREE.Quaternion().slerp(turn, blend));
    }
    const joint = shoulder.clone().addScaledVector(aim, along).addScaledVector(pole, bend);
    swing(arm.upper, arm.shoulder, shoulder, elbow.sub(shoulder), joint.clone().sub(shoulder));
    const end = shoulder.clone().addScaledVector(aim, distance);
    const rotatedHand = arm.hand.getWorldPosition(new THREE.Vector3());
    swing(arm.fore, arm.elbow, joint, rotatedHand.sub(joint), end.sub(joint));
    posed.add(arm);
  }

  return (shot, frame) => {
    posed.clear();
    for (const event of shot.hand_contacts ?? []) {
      const prop = entities.get(event.prop);
      if (!prop?.root.visible || !entities.get(event.receiver)?.root.visible) continue;
      let receiving = 1;
      if (event.giver) {
        const overlap = Math.max(1, Math.min(4, Math.floor((shot.end_frame - shot.start_frame) / 14)));
        const travel = Math.max(2, Math.min(18, Math.floor((shot.end_frame - shot.start_frame) / 3)));
        const t = event.contact_frame;
        const release = THREE.MathUtils.smoothstep(frame, t + overlap, t + overlap + travel);
        if (entities.get(event.giver)?.root.visible) reach(event.giver, event.giving_hand, prop, 1-release, false);
        receiving = THREE.MathUtils.smoothstep(frame, t - travel, t - overlap);
      } else {
        if (event.start_frame != null && event.start_frame > shot.start_frame) {
          if (frame < event.start_frame - 6) continue;
          receiving *= THREE.MathUtils.smoothstep(frame, event.start_frame - 5, event.start_frame + 1);
        }
        if (event.end_frame != null && event.end_frame < shot.end_frame - 1) {
          if (frame > event.end_frame + 6) continue;
          receiving *= 1 - THREE.MathUtils.smoothstep(frame, event.end_frame - 1, event.end_frame + 5);
        }
      }
      if (receiving <= 1e-4) continue;
      for (const side of event.taking_hands) reach(event.receiver, side, prop, receiving, event.taking_hands.length > 1);
    }
  };
}
