/** Keep the shadow map in the photographed space as the subject and camera travel. */
export function guideLighting(THREE, renderer, scene, models) {
  const hemi = new THREE.HemisphereLight(0xf7faff, 0x85817b, 1.30);
  scene.add(hemi);
  const light = new THREE.DirectionalLight(0xfff1df, 2.55);
  light.position.set(-4.8, 6.2, 3.5);
  scene.add(light);
  const rim = new THREE.DirectionalLight(0xe2efff, 1.00);
  rim.position.set(3.7, 3.2, -5.4);
  scene.add(rim);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  light.castShadow = true;
  light.shadow.mapSize.set(2048, 2048);
  Object.assign(light.shadow.camera, { left: -8, right: 8, top: 8, bottom: -8, near: 0.2, far: 42 });
  light.shadow.camera.updateProjectionMatrix();
  light.shadow.bias = -0.00025;
  light.shadow.normalBias = 0.012;
  scene.add(light.target);
  for (const { entity, root, nodes } of models) {
    const isEnclosureEntity = entity.structure_type === 'room_enclosure' ||
      (entity.kind === 'architecture' &&
        (entity.parts ?? []).some(p => p.id === 'ceiling' || /^wall_\d+/.test(p.id)));
    root.traverse(object => {
      if (!object.isMesh || object.userData.nonRay) return;
      if (object.userData.clearPane || object.material?.transparent) {
        object.castShadow = false;
        return;
      }
      object.receiveShadow = true;
      object.castShadow = entity.kind === 'person' || entity.kind === 'prop';
    });
    if (entity.kind === 'architecture') {
      for (const [name, group] of nodes) {
        const isHorizontalShell = /^(?:floor|ground|ceiling|soffit|terrain_)/i.test(name);
        // Enclosing ceilings and outer shell walls stay shadow-non-casting so interiors remain lit.
        const isEnclosingWall = isEnclosureEntity && /^wall(?:_|$)/i.test(name);
        const shouldCast = !isHorizontalShell && !isEnclosingWall;
        for (const child of group.children) {
          if (child.isMesh && !child.userData.clearPane && !child.userData.nonRay && !child.material?.transparent) {
            child.castShadow = shouldCast;
          }
        }
      }
    }
  }
  const keyDir = light.position.clone().normalize();
  const _box = new THREE.Box3();
  const _meshBox = new THREE.Box3();
  const _center = new THREE.Vector3();
  const _size = new THREE.Vector3();
  const _right = new THREE.Vector3().crossVectors(new THREE.Vector3(0, 1, 0), keyDir).normalize();
  const _up = new THREE.Vector3().crossVectors(keyDir, _right).normalize();
  let prevExtent = 8;
  let prevOffsetLen = 20;
  return (x, y, z, moodState = null) => {
    if (moodState) {
      hemi.color.set(moodState.hemiSky);
      hemi.groundColor.set(moodState.hemiGround);
      hemi.intensity = moodState.hemiIntensity;
      light.color.set(moodState.keyColor);
      light.intensity = moodState.keyIntensity;
      rim.color.set(moodState.rimColor);
      rim.intensity = moodState.rimIntensity;
    }
    _box.makeEmpty();
    for (const { root } of models) {
      if (!root.visible) continue;
      root.updateMatrixWorld(true);
      root.traverseVisible(obj => {
        if (!obj.isMesh || !obj.castShadow) return;
        if (!obj.geometry.boundingBox) obj.geometry.computeBoundingBox();
        if (obj.geometry.boundingBox && !obj.geometry.boundingBox.isEmpty()) {
          _meshBox.copy(obj.geometry.boundingBox).applyMatrix4(obj.matrixWorld);
          _box.union(_meshBox);
        }
      });
    }
    let halfExtent = 8;
    let tx = x;
    let ty = y;
    let tz = z;
    if (!_box.isEmpty()) {
      _box.getCenter(_center);
      _box.getSize(_size);
      const boxRadius = 0.5 * _size.length();
      if (boxRadius <= 24) {
        // Freeze shadow frustum center and extent to the static scene bounds so shadows never swim as the camera glides.
        tx = Math.round(_center.x * 4) / 4;
        ty = Math.round(_center.y * 4) / 4;
        tz = Math.round(_center.z * 4) / 4;
        halfExtent = Math.max(8, Math.min(28, Math.ceil(boxRadius * 1.15 * 2) / 2));
      } else {
        const maxDx = Math.max(Math.abs(_box.min.x - x), Math.abs(_box.max.x - x));
        const maxDy = Math.max(Math.abs(_box.min.y - y), Math.abs(_box.max.y - y));
        const maxDz = Math.max(Math.abs(_box.min.z - z), Math.abs(_box.max.z - z));
        const radius = Math.hypot(maxDx, maxDy, maxDz);
        halfExtent = Math.max(8, Math.min(28, Math.ceil(radius * 1.12 * 2) / 2));
        const texel = (2 * halfExtent) / 2048;
        _center.set(x, y, z);
        const rx = Math.round(_center.dot(_right) / texel) * texel;
        const uy = Math.round(_center.dot(_up) / texel) * texel;
        const kz = _center.dot(keyDir);
        _center.copy(_right).multiplyScalar(rx).addScaledVector(_up, uy).addScaledVector(keyDir, kz);
        tx = _center.x;
        ty = _center.y;
        tz = _center.z;
      }
    }
    const offsetLen = Math.max(20, halfExtent * 1.75);
    light.target.position.set(tx, ty, tz);
    light.position.copy(light.target.position).addScaledVector(keyDir, offsetLen);
    if (Math.abs(halfExtent - prevExtent) > 0.25 || Math.abs(offsetLen - prevOffsetLen) > 0.25) {
      Object.assign(light.shadow.camera, {
        left: -halfExtent,
        right: halfExtent,
        top: halfExtent,
        bottom: -halfExtent,
        near: 0.2,
        far: Math.max(42, offsetLen + halfExtent * 2.4),
      });
      light.shadow.camera.updateProjectionMatrix();
      prevExtent = halfExtent;
      prevOffsetLen = offsetLen;
    }
  };
}
