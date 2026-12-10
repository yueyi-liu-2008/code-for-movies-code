const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const { spawn } = require('node:child_process');

const origin = 'http://code-for-movies.test';

function playwright() {
  if (process.env.CODE_MOVIES_PLAYWRIGHT) return require(process.env.CODE_MOVIES_PLAYWRIGHT);
  try {
    return require('playwright');
  } catch (error) {
    if (error.code !== 'MODULE_NOT_FOUND') throw error;
    const bundled = path.join(os.homedir(), '.cache', 'codex-runtimes', 'codex-primary-runtime',
      'dependencies', 'node', 'node_modules', 'playwright');
    if (fs.existsSync(bundled)) return require(bundled);
    throw new Error('Playwright is missing. Run npm install in movie/web.');
  }
}

function threeDirectory() {
  const vendor = process.env.CODE_MOVIES_THREE_DIR || path.join(__dirname, 'vendor');
  if (fs.existsSync(path.join(vendor, 'three.module.js'))) return fs.realpathSync(vendor);
  try {
    return path.dirname(require.resolve('three'));
  } catch {
    throw new Error('Three.js is missing. Run npm install in movie/web or set CODE_MOVIES_THREE_DIR.');
  }
}

function chromiumPath(chromium) {
  if (process.env.CODE_MOVIES_CHROMIUM) return process.env.CODE_MOVIES_CHROMIUM;
  if (fs.existsSync(chromium.executablePath())) return undefined;
  const chrome = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
  if (fs.existsSync(chrome)) return chrome;
  const downloads = path.join(os.homedir(), 'Downloads');
  if (!fs.existsSync(downloads) || !fs.globSync) return undefined;
  const installed = fs.globSync('*/build/preview-tools/browsers/chromium_headless_shell-*/chrome-headless-shell-*/chrome-headless-shell',
    { cwd: downloads }).sort().at(-1);
  return installed && path.join(downloads, installed);
}

function encodeVideo(config, output, samples) {
  const child = spawn('ffmpeg', [
    '-hide_banner', '-loglevel', 'error', '-y', '-f', 'image2pipe', '-vcodec', 'png',
    '-framerate', String(config.fps), '-i', 'pipe:0',
    ...(samples === 2 ? ['-vf', `scale=${config.width}:${config.height}:flags=area`] : []),
    '-an', '-c:v', 'libx264',
    '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-threads', '2', output,
  ], { stdio: ['pipe', 'ignore', 'pipe'] });
  let diagnostics = '';
  child.stderr.on('data', chunk => { diagnostics += chunk.toString(); });
  child.stdin.on('error', () => {});
  const done = new Promise((resolve, reject) => {
    child.on('error', reject);
    child.on('close', (code, signal) => {
      if (code === 0) resolve();
      else reject(new Error(`FFmpeg stopped (${code ?? signal}): ${diagnostics.trim()}`));
    });
  });
  // Keep early encoder failures available to both the frame writer and the final wait.
  done.catch(() => {});
  return { child, done };
}

async function main() {
  const [dataPath, output, cameraOutput, scale = '1', calibration] = process.argv.slice(2);
  const samples = Number(scale);
  if (![1, 2].includes(samples)) throw new Error('Unsupported render sampling factor.');
  const config = JSON.parse(fs.readFileSync(dataPath, 'utf8'));
  const vendor = threeDirectory();
  const { chromium } = playwright();
  // A single in-process GPU works with headless Chromium on macOS without a Mach child rendezvous.
  const gpuArgs = process.platform === 'darwin'
    ? ['--single-process', '--no-zygote', '--in-process-gpu']
    : ['--use-gl=angle', '--use-angle=swiftshader'];
  const browser = await chromium.launch({
    executablePath: chromiumPath(chromium),
    args: ['--disable-dev-shm-usage', '--enable-unsafe-swiftshader', ...gpuArgs],
  });
  let encoder;
  try {
    const page = await browser.newPage({ viewport: { width: config.width, height: config.height }, deviceScaleFactor: 1 });
    const assets = new Map([
      ['/case/index.html', [path.join(__dirname, 'index.html'), 'text/html']],
      ['/case/scene.js', [path.join(__dirname, 'scene.js'), 'text/javascript']],
      ['/case/lighting.js', [path.join(__dirname, 'lighting.js'), 'text/javascript']],
      ['/case/hand-contact.js', [path.join(__dirname, 'hand-contact.js'), 'text/javascript']],
      ['/case/walk-cycle.js', [path.join(__dirname, 'walk-cycle.js'), 'text/javascript']],
      ['/case/white-model.js', [path.join(__dirname, 'white-model.js'), 'text/javascript']],
      ['/case/scene.json', [dataPath, 'application/json']],
    ]);
    await page.route('**/*', async route => {
      const url = new URL(route.request().url());
      if (url.origin !== origin) return route.abort();
      const name = url.pathname;
      let asset = assets.get(name);
      if (!asset && /^\/vendor\/[\w.-]+\.js$/.test(name)) {
        const candidate = path.join(vendor, path.basename(name));
        if (fs.existsSync(candidate)) asset = [candidate, 'text/javascript'];
      }
      if (!asset) return route.fulfill({ status: 404, body: 'Missing local scene asset' });
      await route.fulfill({ path: asset[0], contentType: asset[1] });
    });
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(`${origin}/case/index.html?samples=${samples}`, { waitUntil: 'load' });
    if (errors.length) throw new Error(errors.join('\n'));
    await page.waitForFunction(() => typeof window.reconstruction?.seek === 'function', undefined, { timeout: 10000 });

    // Still and video frames use the identical seek, draw and camera readout.
    const captureFrame = time => {
      window.reconstruction.seek(time);
      return {
        png: document.querySelector('canvas').toDataURL('image/png').split(',')[1],
        camera: window.reconstruction.getCameraState(),
      };
    };
    if (calibration === '--frame-zero') {
      const capture = await page.evaluate(captureFrame, 0);
      if (errors.length) throw new Error(errors.join('\n'));
      if (capture.camera.frame !== 0) throw new Error('Renderer did not seek to frame zero.');
      fs.writeFileSync(output, Buffer.from(capture.png, 'base64'));
      fs.writeFileSync(cameraOutput, JSON.stringify(capture.camera, null, 2) + '\n');
      return;
    }
    if (calibration) {
      const requests = JSON.parse(fs.readFileSync(calibration, 'utf8'));
      const hits = [];
      for (const [i, spec] of requests.entries()) {
        const result = await page.evaluate(arg => window.reconstruction.calibrate(arg), spec);
        if (result.png) fs.writeFileSync(path.join(output, `view-${i}.png`), Buffer.from(result.png, 'base64'));
        hits.push(result.hits);
      }
      if (errors.length) throw new Error(errors.join('\n'));
      fs.writeFileSync(cameraOutput, JSON.stringify(hits));
      return;
    }
    encoder = encodeVideo(config, output, samples);
    const trajectory = [];
    for (let frame = 0; frame < config.frames; frame += 1) {
      const capture = await page.evaluate(captureFrame, frame / config.fps);
      if (errors.length) throw new Error(errors.join('\n'));
      if (capture.camera.frame !== frame) throw new Error(`Renderer read the wrong frame at ${frame}`);
      trajectory.push(capture.camera);
      await Promise.race([
        new Promise((resolve, reject) => {
          encoder.child.stdin.write(Buffer.from(capture.png, 'base64'), error => error ? reject(error) : resolve());
        }),
        encoder.done,
      ]);
    }
    encoder.child.stdin.end();
    await encoder.done;
    fs.writeFileSync(cameraOutput, JSON.stringify({
      width: config.width,
      height: config.height,
      fps: config.fps,
      frames: config.frames,
      trajectory,
    }, null, 2) + '\n');
  } finally {
    if (encoder && encoder.child.exitCode === null) encoder.child.kill();
    await browser.close();
  }
}

main().catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
