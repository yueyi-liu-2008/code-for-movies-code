// Deterministic zero-token procedural walk-cycle animation on the articulated person rig.
export function makeWalkCycles(THREE, figures, fps = 24) {
  const rigs = new Map();

  for (const { entity, root, nodes } of figures) {
    if (entity.kind !== 'person' || !nodes) continue;
    const parts = new Map((entity.parts ?? []).map(p => [p.id, p]));
    const pelvis = nodes.get('pelvis');
    if (!pelvis) continue;

    const limbs = {};
    for (const side of ['left', 'right']) {
      const thigh = nodes.get('thigh_' + side);
      const shin = nodes.get('shin_' + side);
      const upperArm = nodes.get('upper_arm_' + side);
      const forearm = nodes.get('forearm_' + side);
      if (thigh && shin && shin.parent === thigh) {
        limbs['thigh_' + side] = {
          node: thigh,
          pivot: new THREE.Vector3(0, (parts.get('thigh_' + side)?.size?.[1] ?? 0.4) * 0.5, 0),
          restPos: thigh.position.clone(),
          restQuat: thigh.quaternion.clone(),
        };
        limbs['shin_' + side] = {
          node: shin,
          pivot: new THREE.Vector3(0, (parts.get('shin_' + side)?.size?.[1] ?? 0.38) * 0.5, 0),
          restPos: shin.position.clone(),
          restQuat: shin.quaternion.clone(),
        };
      }
      if (upperArm && forearm && forearm.parent === upperArm) {
        limbs['upper_arm_' + side] = {
          node: upperArm,
          pivot: new THREE.Vector3(0, (parts.get('upper_arm_' + side)?.size?.[1] ?? 0.3) * 0.5, 0),
          restPos: upperArm.position.clone(),
          restQuat: upperArm.quaternion.clone(),
        };
        limbs['forearm_' + side] = {
          node: forearm,
          pivot: new THREE.Vector3(0, (parts.get('forearm_' + side)?.size?.[1] ?? 0.27) * 0.5, 0),
          restPos: forearm.position.clone(),
          restQuat: forearm.quaternion.clone(),
        };
      }
    }
    if (!Object.keys(limbs).length) continue;
    rigs.set(entity.id, {
      entity,
      root,
      pelvis,
      pelvisRestPos: pelvis.position.clone(),
      pelvisRestQuat: pelvis.quaternion.clone(),
      height: Math.max(1.0, entity.size?.[1] ?? 1.7),
      limbs,
    });
  }

  const xAxis = new THREE.Vector3(1, 0, 0);
  const deltaQuat = new THREE.Quaternion();
  const baseQuat = new THREE.Quaternion();
  const identityQuat = new THREE.Quaternion();
  const rotatedPivot = new THREE.Vector3();

  function pitchAboutTopPivot(limb, angleRad, relaxToNeutral = 0) {
    if (!limb) return;
    if (Math.abs(angleRad) < 1e-5 && relaxToNeutral <= 1e-4) return;
    // Rotate centered segment around its top anatomical joint (hip, knee, shoulder, elbow)
    // in parent-local space so child meshes stay strictly joined at the socket.
    // When walking, optionally relax stiff outstretched authored arm poses toward hanging neutral.
    const jointInParent = limb.restPos.clone().add(limb.pivot.clone().applyQuaternion(limb.restQuat));
    baseQuat.copy(limb.restQuat);
    if (relaxToNeutral > 0) {
      baseQuat.slerp(identityQuat, Math.min(1, relaxToNeutral));
    }
    deltaQuat.setFromAxisAngle(xAxis, angleRad);
    limb.node.quaternion.copy(baseQuat).multiply(deltaQuat);
    rotatedPivot.copy(limb.pivot).applyQuaternion(limb.node.quaternion);
    limb.node.position.copy(jointInParent).sub(rotatedPivot);
  }

  function motionState(keys, frame) {
    if (!keys || keys.length < 2) return { speed: 0, arcDist: 0 };
    if (frame <= keys[0].frame) {
      const dt = (keys[1].frame - keys[0].frame) / fps;
      if (dt <= 0) return { speed: 0, arcDist: 0 };
      const d = Math.hypot(keys[1].position[0] - keys[0].position[0], keys[1].position[2] - keys[0].position[2]);
      return { speed: d / dt, arcDist: 0 };
    }
    let arcDist = 0;
    let speed = 0;
    for (let i = 0; i < keys.length - 1; i++) {
      const a = keys[i];
      const b = keys[i + 1];
      const dx = b.position[0] - a.position[0];
      const dz = b.position[2] - a.position[2];
      const segDist = Math.hypot(dx, dz);
      const dt = (b.frame - a.frame) / fps;
      if (frame >= b.frame) {
        arcDist += segDist;
        continue;
      }
      if (frame >= a.frame && dt > 0) {
        const w = (frame - a.frame) / (b.frame - a.frame);
        arcDist += w * segDist;
        speed = segDist / dt;
        // Ease smoothly into/out of a walk near segment boundaries when adjacent segment is stationary.
        const prevStatic = i === 0
          ? false
          : Math.hypot(a.position[0] - keys[i - 1].position[0], a.position[2] - keys[i - 1].position[2]) < 0.08;
        const nextStatic = i + 2 >= keys.length
          ? true
          : Math.hypot(keys[i + 2].position[0] - b.position[0], keys[i + 2].position[2] - b.position[2]) < 0.08;
        if (prevStatic && frame - a.frame < 6) {
          speed *= THREE.MathUtils.smoothstep(frame, a.frame, a.frame + 6);
        }
        if (nextStatic && b.frame - frame < 6) {
          speed *= THREE.MathUtils.smoothstep(b.frame - frame, 0, 6);
        }
        return { speed, arcDist };
      }
    }
    return { speed: 0, arcDist };
  }

  return (shot, frame) => {
    for (const [id, rig] of rigs) {
      // Always restore rest transforms first so out-of-order seek() and hand IK stay deterministic.
      rig.pelvis.position.copy(rig.pelvisRestPos);
      rig.pelvis.quaternion.copy(rig.pelvisRestQuat);
      for (const limb of Object.values(rig.limbs)) {
        limb.node.position.copy(limb.restPos);
        limb.node.quaternion.copy(limb.restQuat);
      }

      if (!rig.root.visible) continue;
      const track = shot.tracks.get(id);
      if (!track || !track.keys || track.keys.length < 2) {
        rig.root.updateMatrixWorld(true);
        continue;
      }

      const { speed, arcDist } = motionState(track.keys, frame);
      if (speed <= 0.12) {
        rig.root.updateMatrixWorld(true);
        continue;
      }

      const amp = THREE.MathUtils.smoothstep(speed, 0.12, 0.55) * Math.min(1.25, 0.78 + 0.25 * speed);
      const strideLen = 0.70 * rig.height;
      const phi = (arcDist / strideLen) * Math.PI * 2;
      const sL = Math.sin(phi);
      const sR = -sL;

      // In Three.js (+Y up, +Z forward, +X right): negative rotation.x swings downward limbs FORWARD (+Z),
      // positive rotation.x swings them BACKWARD (-Z). Knees bend backward (>=0); elbows bend forward (<=0).
      pitchAboutTopPivot(rig.limbs.thigh_left, -0.44 * amp * sL);
      pitchAboutTopPivot(rig.limbs.thigh_right, -0.44 * amp * sR);
      pitchAboutTopPivot(rig.limbs.shin_left, amp * (0.08 + 0.44 * Math.max(0, Math.sin(phi + 0.85))));
      pitchAboutTopPivot(rig.limbs.shin_right, amp * (0.08 + 0.44 * Math.max(0, Math.sin(phi + Math.PI + 0.85))));

      // Counter-phase arm swing (overridden cleanly by poseHands() on whichever arm is carrying a prop).
      // Smoothly relax stiff outstretched rest arm poses while walking so actors don't zombie-walk.
      const relaxArm = Math.min(1, amp * 1.15);
      pitchAboutTopPivot(rig.limbs.upper_arm_left, 0.34 * amp * sL, relaxArm);
      pitchAboutTopPivot(rig.limbs.upper_arm_right, 0.34 * amp * sR, relaxArm);
      pitchAboutTopPivot(rig.limbs.forearm_left, -amp * (0.14 + 0.18 * Math.max(0, -sL)), relaxArm);
      pitchAboutTopPivot(rig.limbs.forearm_right, -amp * (0.14 + 0.18 * Math.max(0, -sR)), relaxArm);

      // Subtle double-frequency pelvis vertical stride bob (~2.2 cm).
      rig.pelvis.position.y = rig.pelvisRestPos.y + 0.022 * amp * Math.cos(2 * phi);
      rig.root.updateMatrixWorld(true);
    }
  };
}
