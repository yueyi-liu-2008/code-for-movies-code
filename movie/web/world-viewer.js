const root = document.getElementById('code-for-movies-world');
const stage = root.querySelector('[data-stage]');
const views = root.querySelector('[data-views]');
const notice = root.querySelector('[data-error]');
const state = root.querySelector('[data-status]');
const data = JSON.parse(document.getElementById('code-for-movies-world-data').textContent);

function startWorldViewer() {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.9;
  const canvas = renderer.domElement;
  canvas.className = 'cursor-interaction';
  canvas.setAttribute('aria-label', '可拖动查看的三维场景');
  canvas.setAttribute('aria-describedby', 'code-for-movies-world-shortcuts');
  canvas.setAttribute('role', 'img');
  if (document.body.hasAttribute('data-standalone-world-viewer')) canvas.tabIndex = 0;
  stage.append(canvas);

  const scene = new THREE.Scene();
  const propColors = new Map(Object.entries(data.prop_colors ?? {}));
  const identityColors = new Map(Object.entries(data.identity_colors ?? {}));
  const models = makeWhiteModels(THREE, data.world, propColors, identityColors);
  for (const model of models) scene.add(model.root);
  const lightAt = guideLighting(THREE, renderer, scene, models);

  const camera = new THREE.PerspectiveCamera(45, 1, 0.03, 250);
  const target = new THREE.Vector3();
  const buttons = [];
  const poseSource = crypto.getRandomValues(new Uint32Array(4)).join('-');
  let selection = 0;
  let untouched = true;
  let poseTime = 0;
  let saveTimer;

  function draw() {
    lightAt(target.x, target.y, target.z);
    renderer.render(scene, camera);
  }

  function fit(bounds, subject) {
    const sphere = bounds.getBoundingSphere(new THREE.Sphere());
    const vertical = THREE.MathUtils.degToRad(camera.fov / 2);
    const horizontal = Math.atan(Math.tan(vertical) * camera.aspect);
    const radius = Math.max(sphere.radius, subject ? 0.01 : 0.5);
    const distance = 1.03 * radius / Math.sin(Math.min(vertical, horizontal));
    target.copy(sphere.center);
    const direction = subject
      ? new THREE.Vector3(0.48, subject.kind === 'person' ? 0.14 : 0.46, 1)
          .applyAxisAngle(new THREE.Vector3(0, 1, 0), subject.yaw)
      : new THREE.Vector3(1.05, 1.15, 0.68);
    camera.position.copy(target).addScaledVector(direction.normalize(), distance);
  }

  function setView(index, announce = true, savedPose = null) {
    selection = index;
    untouched = !savedPose;
    const preset = data.presets[index];
    const visible = new Set(preset.visible_scenes);
    const bounds = new THREE.Box3();
    const subject = preset.entity_id ? models.find(m => m.entity.id === preset.entity_id)?.entity : null;
    for (const model of models) {
      model.root.visible = visible.has(model.entity.scene_id) && (!subject || model.entity === subject);
      if (model.root.visible) bounds.expandByObject(model.root);
    }
    camera.fov = preset.fov ?? 43;
    camera.far = Math.max(250, bounds.getSize(new THREE.Vector3()).length() * 12);
    const pose = savedPose || preset;
    if (pose.position) {
      camera.position.fromArray(pose.position);
      target.fromArray(pose.target);
    } else {
      fit(bounds, subject);
    }
    camera.lookAt(target);
    camera.updateProjectionMatrix();
    buttons.forEach((button, number) => button.setAttribute('aria-pressed', String(number === index)));
    if (announce) {
      state.textContent = preset.label;
      savePose();
    }
    draw();
  }

  function savePose() {
    poseTime = Math.max(Date.now(), poseTime + 1);
    if (!window.openai?.setWidgetState) return;
    clearTimeout(saveTimer);
    saveTimer = setTimeout(() => {
      window.openai.setWidgetState({ privateContent: {
        view: selection, position: camera.position.toArray(), target: target.toArray(),
        source: poseSource, updatedAt: poseTime,
      } }).catch(() => {});
    }, 250);
  }

  function restorePose(pose) {
    // The host can echo an older save while a newer edit is still being debounced.
    if (!pose || pose.source === poseSource || canvas.hasAttribute('data-dragging') ||
        !Number.isInteger(pose.view) || !data.presets[pose.view]) return;
    const dated = Number.isSafeInteger(pose.updatedAt) && pose.updatedAt > 0;
    if (dated ? pose.updatedAt <= poseTime : poseTime > 0) return;
    const valid = value => Array.isArray(value) && value.length === 3 && value.every(Number.isFinite);
    if (!valid(pose.position) || !valid(pose.target)) return;
    if (dated) poseTime = pose.updatedAt;
    clearTimeout(saveTimer);
    setView(pose.view, false, pose);
  }

  for (const [index, preset] of data.presets.entries()) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'btn';
    button.textContent = preset.label;
    button.addEventListener('click', () => setView(index));
    views.append(button);
    buttons.push(button);
  }

  let lastWidth, lastHeight, lastSamples;
  function resize() {
    const width = stage.clientWidth;
    const height = stage.clientHeight;
    if (!width || !height) return;
    // Thin geometry can cover a fraction of a display pixel during an orbit.
    // Supersample the interactive preview, with a bounded buffer on large screens.
    const nativeRatio = Math.min(2, window.devicePixelRatio || 1);
    const preferred = nativeRatio === 2 ? 4 : 3;
    const budgetRatio = Math.sqrt(8000000 / (width * height));
    const samples = preferred <= budgetRatio ? preferred : Math.max(nativeRatio, Math.min(2, Math.floor(budgetRatio)));
    if (width === lastWidth && height === lastHeight && samples === lastSamples) return;
    lastWidth = width;
    lastHeight = height;
    lastSamples = samples;
    renderer.setDrawingBufferSize(width, height, samples);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    if (untouched) setView(selection, false);
    else draw();
  }

  bindWorldOrbit(THREE, canvas, camera, target, () => {
    untouched = false;
    draw();
    savePose();
  }, root);
  setView(0, false);
  resize();
  restorePose(window.openai?.widgetState?.privateContent);
  window.addEventListener('openai:set_globals', event => restorePose(event.detail?.globals?.widgetState?.privateContent));
  window.addEventListener('resize', resize);
  new ResizeObserver(resize).observe(stage);
}

try {
  startWorldViewer();
} catch (error) {
  notice.textContent = '无法载入 3D 白模。请在支持 WebGL 的浏览器中打开。';
  notice.hidden = false;
  console.error(error);
}
