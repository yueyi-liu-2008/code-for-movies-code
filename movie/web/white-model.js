export function makeWhiteModels(THREE, world, propColors = new Map(), identityColors = new Map()) {
  const toMap = value => value instanceof Map ? value : new Map(Object.entries(value ?? {}));
  const propMap = toMap(propColors);
  const idMap = toMap(identityColors);
  const terrainTones = {ground: '#c1beb2', road: '#d2cfc6', rut: '#bebbb1', verge: '#bab6aa', bank: '#b9b7af',
    stone: '#9c9b95', grass: '#aaa89d', flag: '#94928d'};
  const terrainMaterials = new Map(Object.entries(terrainTones).map(([key, color]) =>
    [key, new THREE.MeshStandardMaterial({color, roughness: 1})]));
  if (world.entities.some(e => e.parts.some(p => p.id.startsWith('terrain_road_')))) {
    // Metric UVs below lock the same grains to the floor through every camera cut.
    const pixels = new Uint8Array(128 * 128 * 4);
    let seed = 736251;
    for (let i = 0; i < pixels.length; i += 4) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      const g = seed / 4294967296;
      const value = g < 0.11 ? 141 + 240 * g : 222 + 31 * g;
      pixels.set([value, value, value, 255], i);
    }
    const texture = new THREE.DataTexture(pixels, 128, 128);
    texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
    texture.generateMipmaps = true;
    texture.minFilter = THREE.LinearMipmapLinearFilter;
    texture.magFilter = THREE.LinearFilter;
    texture.anisotropy = 4;
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.needsUpdate = true;
    for (const name of ['ground', 'road', 'rut', 'verge', 'bank', 'stone']) terrainMaterials.get(name).map = texture;
  }
  function terrainGeometry(part, base, kind) {
    if (!['ground', 'road', 'rut', 'verge', 'bank', 'stone'].includes(kind)) return base;
    const strip = kind === 'rut' || kind === 'verge';
    const geom = strip ? new THREE.BoxGeometry(1, 1, 1, 1, 1, 18) : base.clone();
    const points = geom.attributes.position, uv = geom.attributes.uv;
    const yaw = part.rotation[1], c = Math.cos(yaw), s = Math.sin(yaw);
    const phase = part.position[0] * 0.44 + part.position[2] * 0.25;
    for (let i = 0; i < points.count; i++) {
      let x = points.getX(i), y = points.getY(i), z = points.getZ(i);
      const alongX = part.position[0] + s * z * part.size[2];
      const alongZ = part.position[2] + c * z * part.size[2];
      if (strip) {
        const a = 1.2 * alongZ + 0.9 * alongX, b = 4.9 * alongZ - 3.7 * alongX;
        x = x * (1 + 0.24 * Math.sin(a) + 0.17 * Math.cos(b)) + 0.16 * Math.sin(0.7 * a);
      } else if (kind === 'bank') {
        const height = Math.max(0, 2 * y + 0.5);
        const ridge = 0.83 + 0.18 * Math.sin(9 * z + phase) + 0.11 * Math.cos(14 * x + 8 * z);
        y = -0.25 + 0.5 * Math.pow(height, 2.7) * ridge;
        x += 0.09 * height * Math.sin(5 * z + phase);
      } else if (kind === 'stone') {
        const scale = 0.93 + 0.13 * Math.sin(8 * x + 5 * y - 6 * z + phase);
        x *= scale; y *= scale; z *= scale;
      }
      points.setXYZ(i, x, y, z);
      const dx = x * part.size[0], dz = z * part.size[2];
      uv.setXY(i, (part.position[0] + c * dx + s * dz) / 2.1,
        (part.position[2] - s * dx + c * dz) / 2.1);
    }
    geom.computeVertexNormals();
    return geom;
  }
  // A small, low-chroma set for scenery leaves the saturated hues available for identities.
  const finish = (color, roughness, metalness = 0) =>
    new THREE.MeshStandardMaterial({
      color, roughness, metalness,
      polygonOffset: true, polygonOffsetFactor: 1.5, polygonOffsetUnits: 2,
    });
  const neutral = finish('#dad8d1', .82);
  const structural = {
    floor: finish('#bebbb3', .90),
    plinth: finish('#c6c3bb', .86),
    roof: finish('#c8c6be', .85),
    ceiling: finish('#d5d3cc', .86),
    trim: finish('#e6e4de', .72),
  };
  const nettingMaterial = new THREE.MeshStandardMaterial({
    color: '#9aa0a6', transparent: true, opacity: 0.24, depthWrite: false, roughness: 0.85,
  });
  const foliageMaterial = new THREE.MeshStandardMaterial({
    color: '#c4c7be', transparent: true, opacity: 0.36, depthWrite: false, roughness: 0.90,
  });
  const scatterMaterial = new THREE.MeshStandardMaterial({
    color: '#c4c7be', transparent: true, opacity: 0.20, depthWrite: false, roughness: 0.95,
  });
  function isThinNetting(part, entity) {
    if (part.shape !== 'box') return false;
    const id = (part.id ?? '').toLowerCase();
    if (/frame|hem|seam|rail|post|pole|bar|stile|deck|plank|board/.test(id)) return false;
    const [width, height, depth] = part.size;
    if (Math.min(width, depth) > 0.14 || Math.max(width, depth) < 0.45 || height < 0.45) return false;
    if (/(?:^|_)(?:netting|safety_net|mesh_bay|lattice|net_panel|net_curtain)(?:_|\d|$)/.test(id)) return true;
    const entityNetting = entity?.structure_type === 'scaffolding'
      || /(?:^|_)(?:net|nets|netting|safety_net|mesh|screen)(?:_|\d|$)/i.test(entity?.id ?? '');
    return Boolean(entityNetting && /(?:^|_)(?:panel|curtain|veil|sheet|wrap|mesh|net|screen)(?:_|\d|$)/.test(id));
  }
  function isFoliageCanopy(part, entity) {
    const isTreeEntity = entity?.structure_type === 'tree'
      || /(?:^|_)(?:tree|foliage|canopy|hedge|shrub|bush)(?:_|\d|$)/i.test(entity?.id ?? '');
    if (!isTreeEntity) return false;
    const pid = (part.id ?? '').toLowerCase();
    if (/trunk|root|bough|branch|twig|pit|curb|carpet|scatter|drift|mound/.test(pid)) return false;
    if (!/(?:^|_)(?:canopy|crown|foliage|frond|fronds|leaf|leaves|tuft|hedge|shrub|bush)(?:_|\d|$)/.test(pid)) return false;
    return (part.size?.[1] ?? 0) >= 0.25;
  }
  function isGroundScatter(part, entity) {
    const pid = (part.id ?? '').toLowerCase();
    const height = part.size?.[1] ?? 0;
    if (height > 0.20) return false;
    return /(?:^|_)(?:carpet|scatter|drift|mound|litter|fallen|leaf_bed|snow_sheet|snow_drift)(?:_|\d|$)/.test(pid);
  }
  const shellMaterials = new WeakMap();
  function withShellOffset(material) {
    if (!shellMaterials.has(material)) {
      const cloned = material.clone();
      cloned.polygonOffset = true;
      cloned.polygonOffsetFactor = 4;
      cloned.polygonOffsetUnits = 4;
      shellMaterials.set(material, cloned);
    }
    return shellMaterials.get(material);
  }
  function sceneryMaterial(part, entity) {
    const pid = (part.id ?? '').toLowerCase();
    const eid = (entity?.id ?? '').toLowerCase();
    const st = (entity?.structure_type ?? '').toLowerCase();
    const isShell = eid.endsWith('_shell');
    let mat = neutral;
    if (/(?:^|_)(?:plinth|pedestal)(?:_|\d|$)/.test(eid)) {
      mat = structural.plinth;
    } else if (part.shape?.stairs || st === 'terrain' && /^(?:floor|ground)(?:_|$)/.test(pid)
        || /(?:^|_)(?:floor|deck|plinth|paving|ground|step|stair|tread|ramp|landing|threshold|sill)(?:_|\d|$)/.test(pid)) {
      mat = structural.floor;
    } else if (['gable', 'wedge', 'hip'].includes(part.shape)
        || /(?:^|_)(?:roof|eave|gable|hip|ridge|rafter|fascia|canopy|arch|voussoir|keystone|spandrel)(?:_|\d|$)/.test(pid)) {
      mat = structural.roof;
    } else if (/(?:^|_)(?:ceiling|soffit|beam|tie)(?:_|\d|$)/.test(pid)) {
      mat = structural.ceiling;
    } else if (/(?:^|_)(?:rail|balustrade|baluster|mullion|transom|jamb|lintel|pilaster|column|pillar|pier|post|bracket|hinge|handle|spindle|truss|chord)(?:_|\d|$)/.test(pid)) {
      mat = structural.trim;
    }
    return isShell ? withShellOffset(mat) : mat;
  }
  // Fixed-radius fillets in object space catch a highlight without changing the measured bounds.
  const roundedBoxes = new Map();
  function roundedBox(size, geometry, material) {
    const radius = Math.min(0.024, Math.min(...size) * 0.16);
    if (radius < 0.002 || material === structural.floor) return geometry;
    const key = size.join(',');
    if (roundedBoxes.has(key)) return roundedBoxes.get(key);
    const box = new THREE.BoxGeometry(1, 1, 1, 5, 5, 5);
    const pos = box.attributes.position, normals = box.attributes.normal;
    const point = new THREE.Vector3(), normal = new THREE.Vector3(), scale = new THREE.Vector3(...size);
    for (let i = 0; i < pos.count; i++) {
      point.fromBufferAttribute(pos, i);
      const signs = [Math.sign(point.x), Math.sign(point.y), Math.sign(point.z)];
      normal.fromArray(point.toArray().map(x => Math.sign(x) * Math.max(0, (Math.abs(x) - .1) / .4))).normalize();
      for (let a = 0; a < 3; a++) {
        const inset = radius / size[a];
        point.setComponent(a, signs[a] * (.5 - inset) + normal.getComponent(a) * inset);
      }
      pos.setXYZ(i, point.x, point.y, point.z);
      // Mesh.scale applies the inverse transpose to these normals during rendering.
      normal.multiply(scale).normalize();
      normals.setXYZ(i, normal.x, normal.y, normal.z);
    }
    roundedBoxes.set(key, box);
    return box;
  }
  const glazing = new THREE.MeshStandardMaterial({
    color: '#b7cbd0', transparent: true, opacity: 0.07, depthWrite: false, roughness: 0.23,
  });
  function isGlazing(part, framed) {
    if (part.shape !== 'box') return false;
    const id = part.id.toLowerCase();
    const [width, height, depth] = part.size;
    const thin = Math.min(width, depth) <= Math.min(0.12, 0.13 * Math.min(height, Math.max(width, depth)));
    if (!thin || /opaque|frosted|shutter|sash|jamb|frame|mullion|post|blind|curtain|board/.test(id)) return false;
    return /^(?:.*[_ -])?(?:glass[_ -]?pane|window[_ -]?(?:glass|pane)|clear[_ -]?glass|glazing)(?:[_ -]?\d+)?$/.test(id)
      || (framed && /^window(?:[_ -]?\d+)?$/.test(id));
  }
  // A closed upper hemisphere centered on its local bounds (unit extent 1 × 0.5 × 1).
  const domeProfile = [new THREE.Vector2(0, -0.25)];
  for (let ring = 0; ring <= 16; ring++) {
    const angle = (ring / 16) * Math.PI / 2;
    domeProfile.push(new THREE.Vector2(0.5 * Math.cos(angle), 0.5 * Math.sin(angle) - 0.25));
  }
  function nonIndexedTriangles(positions) {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geom.computeVertexNormals();
    return geom;
  }
  function pushTri(out, a, b, c) {
    out.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2]);
  }
  function pushQuad(out, a, b, c, d) {
    pushTri(out, a, b, c);
    pushTri(out, a, c, d);
  }
  function gableGeometry() {
    const FL = [-0.5, -0.5, 0.5], FR = [0.5, -0.5, 0.5], FT = [0, 0.5, 0.5];
    const BL = [-0.5, -0.5, -0.5], BR = [0.5, -0.5, -0.5], BT = [0, 0.5, -0.5];
    const p = [];
    pushTri(p, FL, FR, FT);
    pushTri(p, BR, BL, BT);
    pushQuad(p, BL, BR, FR, FL);
    pushQuad(p, FR, BR, BT, FT);
    pushQuad(p, BL, FL, FT, BT);
    return nonIndexedTriangles(p);
  }
  function wedgeGeometry() {
    const L_lo = [-0.5, -0.5, -0.5], R_lo = [0.5, -0.5, -0.5];
    const L_bk = [-0.5, -0.5, 0.5], R_bk = [0.5, -0.5, 0.5];
    const L_tp = [-0.5, 0.5, 0.5], R_tp = [0.5, 0.5, 0.5];
    const p = [];
    pushQuad(p, L_lo, R_lo, R_bk, L_bk);
    pushQuad(p, L_bk, R_bk, R_tp, L_tp);
    pushQuad(p, L_lo, L_tp, R_tp, R_lo);
    pushTri(p, R_lo, R_tp, R_bk);
    pushTri(p, L_lo, L_bk, L_tp);
    return nonIndexedTriangles(p);
  }
  function hipGeometry() {
    const FL = [-0.5, -0.5, 0.5], FR = [0.5, -0.5, 0.5];
    const BR = [0.5, -0.5, -0.5], BL = [-0.5, -0.5, -0.5];
    const RF = [0, 0.5, 0.2], RB = [0, 0.5, -0.2];
    const p = [];
    pushQuad(p, BL, BR, FR, FL);
    pushTri(p, FL, FR, RF);
    pushTri(p, BR, BL, RB);
    pushQuad(p, FR, BR, RB, RF);
    pushQuad(p, BL, FL, RF, RB);
    return nonIndexedTriangles(p);
  }
  function archGeometry() {
    const tc1 = Math.atan2(0.45, 0.5), tc2 = Math.PI - tc1;
    const raw = [tc1, tc2];
    for (let k = 0; k <= 16; k++) raw.push((k * Math.PI) / 16);
    raw.sort((a, b) => a - b);
    const angles = [];
    for (const a of raw) {
      if (!angles.length || a - angles[angles.length - 1] > 1e-5) angles.push(a);
    }
    const inner = [], outer = [];
    for (const theta of angles) {
      const c = Math.cos(theta), s = Math.sin(theta);
      inner.push([0.32 * c, 0.05 + 0.32 * s]);
      const t = Math.min(0.5 / Math.max(1e-9, Math.abs(c)), 0.45 / Math.max(1e-9, s));
      outer.push([t * c, 0.05 + t * s]);
    }
    const p = [];
    for (let k = 0; k < angles.length - 1; k++) {
      const [ix0, iy0] = inner[k], [ix1, iy1] = inner[k + 1];
      const [ox0, oy0] = outer[k], [ox1, oy1] = outer[k + 1];
      const i0f = [ix0, iy0, 0.5], i1f = [ix1, iy1, 0.5], o0f = [ox0, oy0, 0.5], o1f = [ox1, oy1, 0.5];
      const i0b = [ix0, iy0, -0.5], i1b = [ix1, iy1, -0.5], o0b = [ox0, oy0, -0.5], o1b = [ox1, oy1, -0.5];
      pushQuad(p, i0f, o0f, o1f, i1f);
      pushQuad(p, i0b, i1b, o1b, o0b);
      pushQuad(p, o0f, o0b, o1b, o1f);
      pushQuad(p, i0f, i1f, i1b, i0b);
    }
    for (const [x0, x1, outerDir] of [[-0.5, -0.32, -1], [0.32, 0.5, 1]]) {
      const Lbf = [x0, -0.5, 0.5], Rbf = [x1, -0.5, 0.5], Rtf = [x1, 0.05, 0.5], Ltf = [x0, 0.05, 0.5];
      const Lbb = [x0, -0.5, -0.5], Rbb = [x1, -0.5, -0.5], Rtb = [x1, 0.05, -0.5], Ltb = [x0, 0.05, -0.5];
      pushQuad(p, Lbf, Rbf, Rtf, Ltf);
      pushQuad(p, Rbb, Lbb, Ltb, Rtb);
      pushQuad(p, Lbb, Rbb, Rbf, Lbf);
      if (outerDir < 0) {
        pushQuad(p, Lbb, Lbf, Ltf, Ltb);
        pushQuad(p, Rbf, Rbb, Rtb, Rtf);
      } else {
        pushQuad(p, Rbf, Rbb, Rtb, Rtf);
        pushQuad(p, Lbb, Lbf, Ltf, Ltb);
      }
    }
    return nonIndexedTriangles(p);
  }
  function archSpanGeometry(spec) {
    const axis = spec?.axis === 'z' ? 'z' : 'x';
    const r = Math.min(1.0, Math.max(0.05, Number(spec?.rise ?? 0.45)));
    const t = Math.min(0.49, Math.max(0.02, Number(spec?.thickness ?? 0.18)));
    const N = Math.min(64, Math.max(3, Math.round(Number(spec?.segments ?? 12))));
    const tu = Math.min(0.45, t), tv = Math.min(r * 0.85, t);
    const uOut = [], vOut = [], uIn = [], vIn = [];
    let minV = Infinity, maxV = -Infinity;
    for (let k = 0; k <= N; k++) {
      const phi = (Math.PI * k) / N;
      const c = Math.cos(phi), s = Math.sin(phi);
      const uo = -0.5 * c, vo = r * s;
      const ui = -(0.5 - tu) * c, vi = Math.max(0, (r - tv) * s);
      uOut.push(uo); vOut.push(vo); uIn.push(ui); vIn.push(vi);
      minV = Math.min(minV, vo, vi);
      maxV = Math.max(maxV, vo, vi);
    }
    const spanV = Math.max(1e-9, maxV - minV);
    const mapPt = (u, v, d) => {
      const y = (v - minV) / spanV - 0.5;
      return axis === 'z' ? [d, y, -u] : [u, y, d];
    };
    const p = [];
    for (let k = 0; k < N; k++) {
      const i0f = mapPt(uIn[k], vIn[k], 0.5), i1f = mapPt(uIn[k + 1], vIn[k + 1], 0.5);
      const o0f = mapPt(uOut[k], vOut[k], 0.5), o1f = mapPt(uOut[k + 1], vOut[k + 1], 0.5);
      const i0b = mapPt(uIn[k], vIn[k], -0.5), i1b = mapPt(uIn[k + 1], vIn[k + 1], -0.5);
      const o0b = mapPt(uOut[k], vOut[k], -0.5), o1b = mapPt(uOut[k + 1], vOut[k + 1], -0.5);
      pushQuad(p, i0f, i1f, o1f, o0f);
      pushQuad(p, i0b, o0b, o1b, i1b);
      pushQuad(p, o0f, o1f, o1b, o0b);
      pushQuad(p, i0f, i0b, i1b, i1f);
    }
    // Left and right springing bottom end-caps (at k = 0 and k = N)
    const lof = mapPt(uOut[0], vOut[0], 0.5), lif = mapPt(uIn[0], vIn[0], 0.5);
    const lob = mapPt(uOut[0], vOut[0], -0.5), lib = mapPt(uIn[0], vIn[0], -0.5);
    pushQuad(p, lof, lob, lib, lif);
    const rof = mapPt(uOut[N], vOut[N], 0.5), rif = mapPt(uIn[N], vIn[N], 0.5);
    const rob = mapPt(uOut[N], vOut[N], -0.5), rib = mapPt(uIn[N], vIn[N], -0.5);
    pushQuad(p, rif, rib, rob, rof);
    return nonIndexedTriangles(p);
  }
  function stairsGeometry(spec) {
    const axis = ['z+', 'z-', 'x+', 'x-'].includes(spec?.axis) ? spec.axis : 'z+';
    const N = Math.min(64, Math.max(2, Math.round(Number(spec?.steps ?? 6))));
    const rot = ([x, y, z]) => {
      if (axis === 'z-') return [-x, y, -z];
      if (axis === 'x+') return [z, y, -x];
      if (axis === 'x-') return [-z, y, x];
      return [x, y, z];
    };
    const p = [];
    const quad = (a, b, c, d) => pushQuad(p, rot(a), rot(b), rot(c), rot(d));
    quad([-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, -0.5, 0.5]);
    quad([-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]);
    for (let i = 0; i < N; i++) {
      const yPrev = -0.5 + i / N, yTop = -0.5 + (i + 1) / N;
      const z0 = -0.5 + i / N, z1 = -0.5 + (i + 1) / N;
      quad([-0.5, yPrev, z0], [-0.5, yTop, z0], [0.5, yTop, z0], [0.5, yPrev, z0]);
      quad([-0.5, yTop, z0], [-0.5, yTop, z1], [0.5, yTop, z1], [0.5, yTop, z0]);
      quad([-0.5, -0.5, z0], [-0.5, -0.5, z1], [-0.5, yTop, z1], [-0.5, yTop, z0]);
      quad([0.5, -0.5, z0], [0.5, yTop, z0], [0.5, yTop, z1], [0.5, -0.5, z1]);
    }
    return nonIndexedTriangles(p);
  }
  const shapes = {
    box: [new THREE.BoxGeometry(1, 1, 1), [1, 1, 1]],
    sphere: [new THREE.SphereGeometry(0.5, 24, 16), [1, 1, 1]],
    cylinder: [new THREE.CylinderGeometry(0.5, 0.5, 1, 24), [1, 1, 1]],
    capsule: [new THREE.CapsuleGeometry(0.25, 0.5, 8, 16), [0.5, 1, 0.5]],
    cone: [new THREE.ConeGeometry(0.5, 1, 24), [1, 1, 1]],
    dome: [new THREE.LatheGeometry(domeProfile, 32), [1, 0.5, 1]],
    torus: [new THREE.TorusGeometry(0.36, 0.14, 12, 32), [1, 1, 0.28]],
    gable: [gableGeometry(), [1, 1, 1]],
    wedge: [wedgeGeometry(), [1, 1, 1]],
    hip: [hipGeometry(), [1, 1, 1]],
    arch: [archGeometry(), [1, 1, 1]],
  };

  // [normalized height, x radius, z radius, z center]. Shared presets keep movie worlds compact.
  // A part can instead store {profile: [[y, rx, rz, z], ...]} for independently editable contours.
  const profiles = {
    head_form: [[-.50,.18,.25,.05],[-.42,.29,.34,.07],[-.27,.42,.40,.04],[-.07,.48,.47,.015],[.18,.50,.49,-.01],[.33,.45,.44,-.025],[.45,.29,.30,-.02],[.50,.10,.12,-.02]],
    face_form: [[-.50,.17,.18,-.12],[-.33,.30,.23,-.10],[-.13,.37,.27,-.08],[.08,.40,.24,-.09],[.31,.37,.19,-.1],[.50,.23,.12,-.1]],
    nose_form: [[-.50,.20,.26,.04],[-.33,.46,.42,.12],[-.18,.50,.46,.13],[.05,.37,.34,.01],[.27,.26,.28,-.10],[.50,.24,.20,-.15]],
    jaw_form: [[-.50,.12,.14,.03],[-.35,.28,.29,.07],[-.12,.43,.39,.03],[.10,.48,.44,0],[.35,.43,.42,-.05],[.50,.28,.27,-.05]],
    pelvis_form: [[-.50,.27,.30,0],[-.35,.42,.42,0],[-.12,.50,.49,-.01],[.14,.49,.50,0],[.37,.41,.43,.01],[.50,.35,.35,.02]],
    torso_form: [[-.50,.33,.34,.01],[-.35,.38,.43,.025],[-.12,.43,.48,.045],[.08,.48,.48,.04],[.24,.50,.44,0],[.36,.46,.38,-.025],[.50,.22,.29,-.01]],
    shirt_form: [[-.50,.44,.43,.02],[-.42,.45,.46,.01],[-.15,.41,.45,.02],[.03,.45,.48,.02],[.22,.50,.46,0],[.34,.48,.42,-.02],[.45,.36,.35,-.02],[.50,.23,.27,0]],
    coat_hem_form: [[-.50,.48,.46,.01],[-.47,.50,.49,.01],[-.24,.48,.47,0],[.03,.44,.44,-.01],[.29,.40,.41,-.01],[.50,.40,.40,0]],
    fabric_bag_form: [[-.50,.38,.34,0],[-.43,.47,.47,0],[-.26,.50,.50,0],[.17,.48,.46,.02],[.43,.45,.37,.02],[.50,.43,.34,.02]],
    fabric_cuff_form: [[-.50,.44,.42,0],[-.41,.49,.49,0],[.30,.50,.49,0],[.44,.48,.46,0],[.50,.44,.42,0]],
    tied_hair_form: [[-.50,.10,.13,0],[-.38,.28,.28,0],[.0,.48,.43,-.02],[.32,.50,.46,0],[.50,.25,.30,.04]],
    apron_bib_form: [[-.50,.43,.12,0],[-.36,.45,.22,0],[-.10,.46,.30,0],[.18,.41,.38,0],[.39,.36,.43,0],[.50,.35,.43,0]],
    apron_skirt_form: [[-.50,.46,.23,.05],[-.45,.49,.32,.02],[-.2,.48,.36,0],[.14,.46,.38,0],[.37,.43,.41,0],[.50,.41,.42,0]],
    crown_form: [[-.5,.36,.36,-.06],[-.2,.48,.45,-.03],[.08,.5,.50,0],[.29,.44,.45,0],[.46,.26,.27,-.01],[.50,.08,.09,0]],
    hair_side_form: [[-.5,.18,.19,0],[-.39,.43,.39,0],[-.20,.5,.48,.01],[.10,.48,.50,.01],[.35,.39,.42,0],[.50,.17,.25,0]],
    arm_form: [[-.5,.33,.32,0],[-.25,.40,.40,-.025],[.02,.47,.49,0],[.26,.5,.47,0],[.45,.39,.36,-.02],[.5,.25,.23,0]],
    forearm_form: [[-.5,.26,.26,.01],[-.32,.30,.30,.01],[-.10,.38,.40,.02],[.10,.46,.48,.025],[.27,.50,.50,.01],[.45,.38,.43,-.01],[.5,.31,.34,-.02]],
    palm_form: [[-.5,.34,.19,.02],[-.39,.46,.27,.01],[-.08,.5,.37,.02],[.18,.46,.41,0],[.41,.34,.33,-.04],[.5,.27,.24,-.02]],
    thigh_form: [[-.5,.32,.31,0],[-.25,.35,.40,.03],[0,.43,.48,.03],[.26,.50,.5,0],[.43,.46,.43,-.02],[.5,.36,.34,0]],
    calf_form: [[-.5,.24,.25,-.01],[-.30,.26,.29,0],[-.08,.36,.43,-.03],[.13,.47,.50,-.05],[.32,.50,.45,-.025],[.47,.36,.36,.02],[.5,.31,.31,.025]],
    shoe_form: [[-.50,.40,.45,.02],[-.40,.49,.48,.02],[-.22,.49,.48,.015],[.05,.43,.41,-.02],[.30,.31,.29,-.10],[.50,.27,.21,-.14]],
  };
  function profileGeometry(rings, name) {
    const points = [];
    const indices = [];
    const slices = 24;
    // Rounded rectangular sections give cloth structure at the hem and bag corners.
    const power = name === 'fabric_bag_form' ? 0.48 : name === 'coat_hem_form' ? 0.72 : 1;
    for (const [y, rx, rz, z] of rings) {
      for (let i = 0; i < slices; i++) {
        const a = i * 2 * Math.PI / slices;
        const hairline = name === 'crown_form'
          ? Math.max(0, -2 * y) * (0.15 * Math.sin(a) + 0.035 * Math.cos(a)) : 0;
        const cosine = Math.cos(a), sine = Math.sin(a);
        points.push(rx * Math.sign(cosine) * Math.abs(cosine) ** power, y + hairline,
          z + rz * Math.sign(sine) * Math.abs(sine) ** power);
      }
    }
    for (let j = 0; j < rings.length - 1; j++) {
      for (let i = 0; i < slices; i++) {
        const a = j * slices + i, b = j * slices + (i + 1) % slices;
        indices.push(a, a + slices, b, b, a + slices, b + slices);
      }
    }
    for (const j of [0, rings.length - 1]) {
      const center = points.length / 3;
      points.push(0, rings[j][0], rings[j][3]);
      for (let i = 0; i < slices; i++) {
        const a = j * slices + i, b = j * slices + (i + 1) % slices;
        if (j === 0) indices.push(center, a, b);
        else indices.push(center, b, a);
      }
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(points, 3));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    return geometry;
  }
  for (const [name, rings] of Object.entries(profiles)) {
    shapes[name] = [profileGeometry(rings, name), [1, 1, 1]];
  }

  // A single soft silhouette for the finger group of a measured, flattened glove.
  // Its cuff and thumb remain separate editable parts, with the original orientation.
  const fingers = new THREE.Shape();
  fingers.moveTo(-0.34, -0.50);
  fingers.quadraticCurveTo(-0.49, -0.36, -0.49, -0.06);
  for (const [left, right, tip] of [[-.49, -.27, .28], [-.27, -.03, .44], [-.03, .21, .50], [.21, .46, .42]]) {
    fingers.lineTo(left + .006, tip - .08);
    fingers.quadraticCurveTo((left + right) / 2, tip + .07, right - .015, tip - .055);
    fingers.lineTo(right, .10);
  }
  fingers.quadraticCurveTo(.52, -.19, .36, -.50);
  fingers.closePath();
  const fingerMesh = new THREE.ExtrudeGeometry(fingers, {
    depth: .16, bevelEnabled: true, bevelSegments: 3, bevelSize: .02, bevelThickness: .025, curveSegments: 5,
  });
  fingerMesh.rotateX(Math.PI / 2);
  fingerMesh.center();
  fingerMesh.computeBoundingBox();
  const fingerBounds = fingerMesh.boundingBox.getSize(new THREE.Vector3());
  fingerMesh.scale(1 / fingerBounds.x, 1 / fingerBounds.y, 1 / fingerBounds.z);
  for (const [direction, angle] of [['zp', 0], ['zn', Math.PI], ['xp', Math.PI / 2], ['xn', -Math.PI / 2]]) {
    shapes['finger_group_' + direction] = [fingerMesh.clone().rotateY(angle), [1, 1, 1]];
  }

  // Sections are ordered from rear to front. Separate surfaces preserve the beltline and
  // deck creases, while normals along each surface describe wheel openings and gentle tapers.
  function loftGeometry(shape) {
    const sections = shape.loft.map(([z, low, shoulder, top, wl, ws, wt]) =>
      [[-wl, low, z], [wl, low, z], [ws, shoulder, z], [wt, top, z],
       [-wt, top, z], [-ws, shoulder, z]].map(([x, y, forward]) => {
        if (shape.axis === 'x+') return [forward, y, -x];
        if (shape.axis === 'x-') return [-forward, y, x];
        if (shape.axis === 'z-') return [-x, y, -forward];
        return [x, y, forward];
      }));
    const positions = [], indices = [];
    for (let side = 0; side < 6; side++) {
      const offset = positions.length / 3;
      for (let i = 0; i < sections.length; i++) {
        positions.push(...sections[i][side], ...sections[i][(side + 1) % 6]);
        if (i + 1 < sections.length) {
          const a = offset + i * 2;
          indices.push(a, a + 1, a + 2, a + 1, a + 3, a + 2);
        }
      }
    }
    for (const end of [0, sections.length - 1]) {
      const offset = positions.length / 3;
      for (const vertex of sections[end]) positions.push(...vertex);
      for (let i = 1; i < 5; i++) {
        if (end === 0) indices.push(offset, offset + i + 1, offset + i);
        else indices.push(offset, offset + i, offset + i + 1);
      }
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    return geometry;
  }

  const carSurfaces = {};
  for (const [name, color, roughness, metalness] of [
    ['glass', '#263f4a', .19, .37], ['rubber', '#23262b', .97, .0],
    ['dark', '#30343a', .64, .2], ['alloy', '#d3d4d6', .38, .50],
    ['well', '#454b52', .81, .10], ['lamp', '#fff4d4', .22, .1],
    ['tail', '#e13a2c', .25, .17], ['amber', '#ed9e2b', .30, .10], ['mount', '#545b60', .55, .17], ['lit', '#fff5dd', .22, .12], ['livery', '#f4e5e5', .44, .14],
  ]) {
    carSurfaces[name] = new THREE.MeshStandardMaterial({color, roughness, metalness});
  }
  for (const [name, strength] of [['lit', .85], ['tail', .24], ['amber', .2]]) {
    const material = carSurfaces[name];
    material.emissive.copy(material.color).multiplyScalar(strength);
    material.toneMapped = false;
  }
  function carMaterial(part, fallback) {
    const key = part.id.toLowerCase();
    if (/(spoke_|rim_lip|_hub$|grille_slat)/.test(key)) return carSurfaces.alloy;
    if (key.includes('rim_barrel')) return carSurfaces.well;
    if (key.includes('lit_front_lens')) return carSurfaces.lit;
    if (/lamp_lens|front_lens/.test(key)) return carSurfaces.lamp;
    if (key.includes('tail_lens')) return carSurfaces.tail;
    if (key.includes('amber_corner')) return carSurfaces.amber;
    if (/mount_wing|wing_(stay|upright|post)/.test(key)) return carSurfaces.mount;
    if (/front_pocket|rear_pocket|tail_panel/.test(key)) return carSurfaces.dark;
    if (/taillight|tail_light|尾灯/.test(key)) return carSurfaces.tail;
    if (/^coach_arch|pillar_|coach_sill|coach_roof$/.test(key)) return fallback;
    if (/wheel|tyre|tire|车轮|轮胎|前轮|后轮/.test(key)) return carSurfaces.rubber;
    if (/cabin|glasshouse|cockpit|greenhouse|^cab$/.test(key)) return carSurfaces.glass;
    if (/wing|spoiler|intake|mouth|grille|headlight|head_light|wiper|undertray/.test(key)) return carSurfaces.dark;
    if (key.includes('stripe')) return carSurfaces.livery;
    return fallback;
  }

  const edgeMaterial = new THREE.LineBasicMaterial({
    color: '#32373e', transparent: true, opacity: 0.15, depthWrite: false,
  });
  const foliageEdgeMaterial = new THREE.LineBasicMaterial({
    color: '#32373e', transparent: true, opacity: 0.16, depthWrite: false,
  });
  const identityEdgeMaterial = new THREE.LineBasicMaterial({
    color: '#1b1e24', transparent: true, opacity: 0.50, depthWrite: false,
  });
  const edgeCache = new Map();
  function edgeGeometryFor(shapeKey, sourceGeometry) {
    if (!edgeCache.has(shapeKey)) {
      edgeCache.set(shapeKey, new THREE.EdgesGeometry(sourceGeometry, 28));
    }
    return edgeCache.get(shapeKey);
  }

  return world.entities.map(entity => {
    const car = entity.parts.some(part => part.id === 'coach_undertray');
    const framed = entity.parts.some(p => /(?:jamb|mullion|window[_ -]?frame)/i.test(p.id));
    const root = new THREE.Group();
    root.position.fromArray(entity.position);
    root.rotation.y = entity.yaw;
    const nodes = new Map();
    const rawColor = idMap.get(entity.id)
      ?? propMap.get(entity.id)
      ?? (entity.kind === 'person' ? entity.color : undefined);
    const color = typeof rawColor === 'string' && rawColor.trim() ? rawColor : undefined;
    // Retain each identity's hue in shadow while letting the light describe its surface.
    const tint = color === undefined ? null : new THREE.Color(color);
    function identityMaterial(value, roughness) {
      return new THREE.MeshStandardMaterial({
        color: tint.clone().multiplyScalar(value), roughness, metalness: 0,
        emissive: tint.clone().multiplyScalar(0.018 * value), toneMapped: false,
        polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
      });
    }
    const material = tint ? identityMaterial(.80, .88) : neutral;
    const trim = tint ? identityMaterial(.41, .70) : neutral;
    const skin = tint && entity.kind === 'person' ? identityMaterial(1.03, .78) : material;
    const hair = tint && entity.kind === 'person' ? identityMaterial(.22, .55) : material;

    const roadFloor = entity.parts.find(p => p.id.startsWith('terrain_road_'))?.parent_id;
    const personZCompress = (
      entity.kind === 'person' && entity.size?.[1] > 0.8 && entity.size?.[2] > Math.max(0.36, 0.24 * entity.size[1])
    ) ? (Math.min(0.34, 0.19 * entity.size[1]) / entity.size[2]) : 1;
    for (const part of entity.parts) {
      const group = new THREE.Group();
      group.position.set(part.position[0], part.position[1], part.position[2] * personZCompress);
      group.rotation.set(...part.rotation);
      const partSize = personZCompress < 1
        ? [part.size[0], part.size[1], part.size[2] * personZCompress]
        : part.size;
      let geometry, bounds;
      if (typeof part.shape === 'object' && part.shape !== null) {
        if (part.shape.loft) geometry = loftGeometry(part.shape);
        else if (part.shape.profile) geometry = profileGeometry(part.shape.profile);
        else if (part.shape.arch_span) geometry = archSpanGeometry(part.shape.arch_span);
        else if (part.shape.stairs) geometry = stairsGeometry(part.shape.stairs);
        else throw new Error(`Unsupported object shape on ${entity.id}.${part.id}`);
        bounds = [1, 1, 1];
      } else {
        if (!shapes[part.shape]) throw new Error(`Unsupported shape ${part.shape} on ${entity.id}.${part.id}`);
        [geometry, bounds] = shapes[part.shape];
      }
      // Vary lightness on structural roles without inspecting appearance prose or labels.
      let surface = tint ? material : sceneryMaterial(part, entity);
      const terrain = entity.kind === 'architecture' &&
        (part.id === roadFloor ? 'ground' : part.id.startsWith('terrain_') && part.id.split('_')[1]);
      if (terrain) surface = terrainMaterials.get(terrain) ?? surface;
      if (entity.kind === 'person' && (/hair|ponytail|brow/.test(part.id) || part.shape === 'tied_hair_form')) surface = hair;
      else if (entity.kind === 'person' && /^(head|face|nose|jaw|chin|ear|neck(?:$|_)|hand|thumb|palm|finger)/.test(part.id)) surface = skin;
      else if (tint && /apron_|collar|cuff|hinge_|lid_binding_|key_|inner_|bag|satchel|strap|shoe|foot_|neckerchief/.test(part.id)) surface = trim;
      if (car) surface = carMaterial(part, surface);
      if (isFoliageCanopy(part, entity)) surface = foliageMaterial;
      if (isGroundScatter(part, entity)) surface = scatterMaterial;
      if (isThinNetting(part, entity)) surface = nettingMaterial;
      if (isGlazing(part, framed)) surface = glazing;
      let meshGeometry = geometry;
      if (terrain) meshGeometry = terrainGeometry(part, geometry, terrain);
      else if (part.shape === 'box' && surface !== glazing && surface !== scatterMaterial && !car &&
               !/^(floor|wall|ceiling|ground)(?:_|$)/.test(part.id)) {
        meshGeometry = roundedBox(partSize, geometry, surface);
      }
      const mesh = new THREE.Mesh(meshGeometry, surface);
      if (surface === glazing) mesh.userData.clearPane = true;
      mesh.scale.fromArray(partSize.map((value, index) => value / bounds[index]));
      const eidLower = (entity?.id ?? '').toLowerCase();
      const pidLower = (part.id ?? '').toLowerCase();
      const skipStepEdges = /(?:^|_)(?:plinth|pedestal)(?:_|\d|$)/.test(eidLower)
        || /(?:^|_)(?:floor|deck|plinth|paving|ground|step|stair|tread|ramp|landing|threshold|sill|molding|cornice|recess|base|abacus|collar)(?:_|\d|$)/.test(pidLower);
      if (surface !== glazing && surface !== scatterMaterial && !terrain && !car && !skipStepEdges) {
        const shapeKey = typeof part.shape === 'object' ? JSON.stringify(part.shape) : part.shape;
        const edgeSource = part.shape === 'box' ? shapes.box[0] : meshGeometry;
        const edgeGeom = edgeGeometryFor(shapeKey, edgeSource);
        if (edgeGeom.attributes.position && edgeGeom.attributes.position.count > 0) {
          const lineMat = surface === foliageMaterial
            ? foliageEdgeMaterial
            : ((tint || entity.kind === 'person') ? identityEdgeMaterial : edgeMaterial);
          const edges = new THREE.LineSegments(edgeGeom, lineMat);
          edges.userData.nonRay = true;
          mesh.add(edges);
        }
      }
      group.add(mesh);
      nodes.set(part.id, group);
    }

    for (const part of entity.parts) {
      const parent = part.parent_id === null ? root : nodes.get(part.parent_id);
      if (!parent) throw new Error(`Unknown parent ${part.parent_id} of ${entity.id}.${part.id}`);
      parent.add(nodes.get(part.id));
    }
    return { entity, root, nodes };
  });
}
