function bindWorldOrbit(THREE, canvas, camera, target, draw, keyboardTarget = canvas) {
  const pointers = new Map();
  const rotation = new THREE.Spherical();
  const offset = new THREE.Vector3();
  const sideways = new THREE.Vector3();
  const upwards = new THREE.Vector3();

  const height = () => Math.max(1, canvas.clientHeight);
  const nearDistance = () => Math.max(0.08, camera.near * 4);

  function rotate(dx, dy) {
    rotation.setFromVector3(offset.copy(camera.position).sub(target));
    const radiansPerPixel = Math.PI * 2 / height();
    rotation.theta -= dx * radiansPerPixel;
    rotation.phi = THREE.MathUtils.clamp(rotation.phi - dy * radiansPerPixel, 0.04, Math.PI - 0.04);
    camera.position.copy(target).add(offset.setFromSpherical(rotation));
  }

  function pan(dx, dy) {
    camera.updateMatrix();
    const halfFieldOfView = THREE.MathUtils.degToRad(camera.getEffectiveFOV() / 2);
    const unitsPerPixel = 2 * camera.position.distanceTo(target) * Math.tan(halfFieldOfView) / height();
    sideways.setFromMatrixColumn(camera.matrix, 0).multiplyScalar(-dx * unitsPerPixel);
    upwards.setFromMatrixColumn(camera.matrix, 1).multiplyScalar(dy * unitsPerPixel);
    sideways.add(upwards);
    target.add(sideways);
    camera.position.add(sideways);
  }

  function zoom(scale) {
    offset.copy(camera.position).sub(target);
    const distance = THREE.MathUtils.clamp(offset.length() * scale, nearDistance(), camera.far * 0.55);
    camera.position.copy(target).add(offset.setLength(distance));
  }

  function update() {
    camera.lookAt(target);
    draw();
  }

  canvas.addEventListener('pointerdown', event => {
    const touch = event.pointerType === 'touch';
    if ((!touch && event.button > 2) || pointers.size >= 2 || pointers.has(event.pointerId)) return;
    if (pointers.size && (!touch || !pointers.values().next().value.touch)) return;
    pointers.set(event.pointerId, {
      x: event.clientX, y: event.clientY, touch, pan: !touch && event.button !== 0,
    });
    canvas.setPointerCapture(event.pointerId);
    canvas.setAttribute('data-dragging', '');
    if (!touch) {
      const focusTarget = canvas.tabIndex >= 0 ? canvas : keyboardTarget.querySelector('[aria-pressed="true"]');
      focusTarget?.focus({ preventScroll: true });
    }
    event.preventDefault();
  });

  canvas.addEventListener('pointermove', event => {
    const pointer = pointers.get(event.pointerId);
    if (!pointer) return;
    const dx = event.clientX - pointer.x;
    const dy = event.clientY - pointer.y;
    if (pointers.size === 2) {
      const other = [...pointers.values()].find(value => value !== pointer);
      const before = Math.hypot(pointer.x - other.x, pointer.y - other.y);
      const after = Math.hypot(event.clientX - other.x, event.clientY - other.y);
      zoom(Math.max(1, before) / Math.max(1, after));
      pan(dx / 2, dy / 2);
    } else if (!pointer.touch && (pointer.pan || event.shiftKey)) {
      pan(dx, dy);
    } else {
      rotate(dx, dy);
    }
    pointer.x = event.clientX;
    pointer.y = event.clientY;
    update();
  });

  function release(event) {
    if (pointers.delete(event.pointerId) && pointers.size === 0) canvas.removeAttribute('data-dragging');
  }
  for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) canvas.addEventListener(type, release);
  canvas.addEventListener('contextmenu', event => event.preventDefault());

  canvas.addEventListener('wheel', event => {
    const pixels = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? height() : 1);
    zoom(Math.exp(THREE.MathUtils.clamp(pixels * 0.0015, -1, 1)));
    update();
    event.preventDefault();
  }, { passive: false });

  keyboardTarget.addEventListener('keydown', event => {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    const step = height() / 32;
    const direction = {
      ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step],
    }[event.key];
    if (direction) {
      if (event.shiftKey) pan(...direction);
      else rotate(...direction);
    } else if (event.key === '+' || event.key === '=') {
      zoom(0.85);
    } else if (event.key === '-') {
      zoom(1 / 0.85);
    } else {
      return;
    }
    update();
    event.preventDefault();
  });
}
