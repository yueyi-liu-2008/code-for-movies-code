import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from movie.node_runtime import resolve_node_binary
from movie.viewer import export_world_viewer


class ViewerPoseTest(unittest.TestCase):
    """Real WebGL canvas with delayed, simulated host state delivery."""

    def test_saved_orbit_survives_resize_and_delayed_echo(self):
        node = resolve_node_binary()
        if not node:
            self.skipTest("Node is required for the interactive viewer")
        repo = Path(__file__).resolve().parents[1]
        candidates = [repo / "movie/web/node_modules/playwright", Path.home() /
                      ".cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright"]
        playwright = os.getenv("CODE_MOVIES_PLAYWRIGHT") or next((str(p) for p in candidates if p.exists()), None)
        if not playwright:
            self.skipTest("Install the viewer's Playwright dependency to run its WebGL check")
        fallback = next((Path.home() / "Downloads").glob(
            "*/build/preview-tools/browsers/chromium_headless_shell-*/chrome-headless-shell-*/chrome-headless-shell"), "")
        browser_path = os.getenv("CODE_MOVIES_CHROMIUM") or str(fallback)
        part = dict(id="base", shape="box", parent_id=None, rotation=[0, 0, 0], position=[0, 0, 0], size=[1, 1, 1])
        entity = dict(id="object", kind="architecture", scene_id="room", position=[0, 0, 0],
                      yaw=0, size=[1, 1, 1], parts=[part])
        with TemporaryDirectory() as folder:
            path = Path(folder)
            plan = path / "segment-01/plan.json"
            plan.parent.mkdir()
            camera = dict(position=[2, 1, 3], target=[0, 0, 0], fov=55)
            plan.write_text(json.dumps({"shots": [{"scene_id": "room", "camera": [camera]}]}))
            viewer = export_world_viewer(path, path / "viewer.html", world={
                "scenes": [{"id": "room"}], "entities": [entity]})
            result = subprocess.run([node, "-e", r"""
const assert = require('node:assert/strict');
const [driver, binary, url] = process.argv.slice(1);
(async () => {
  const { chromium } = require(driver);
  const browser = await chromium.launch({executablePath: binary || undefined,
    args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader']});
  try {
    const page = await browser.newPage();
    const initial = {view: 1, position: [4, 2, 1], target: [.2, 0, .2]};
    await page.addInitScript(() => {
      window.sent = [];
      window.openai = {setWidgetState: async (state) => { window.sent.push(state.privateContent); }};
    });
    const hydrate = pose => page.evaluate(value => window.dispatchEvent(new CustomEvent(
      'openai:set_globals', {detail: {globals: {widgetState: {privateContent: value}}}})), pose);
    await page.goto(url);
    await hydrate(initial);
    assert.equal(await page.locator('[aria-pressed="true"]').textContent(), 'room');
    const canvas = page.locator('canvas');
    await canvas.focus();
    await page.keyboard.press('ArrowRight');
    await page.waitForFunction(() => window.sent.length === 1);
    await page.setViewportSize({width: 840, height: 650});
    await hydrate(initial);
    await page.keyboard.press('ArrowLeft');
    await page.waitForFunction(() => window.sent.length === 2);
    const actual = await page.evaluate(() => window.sent[1]);
    assert.equal(actual.view, initial.view);
    assert.deepEqual(actual.target, initial.target);
    assert.ok(Math.hypot(...actual.position.map((x, i) => x-initial.position[i])) < 1e-8,
      JSON.stringify(actual));
    const external = {view: 0, position: [1,3,4], target: [0,.1,0], source: 'other-viewer',
      updatedAt: actual.updatedAt + 1};
    await hydrate(external);
    const selected = () => page.locator('[aria-pressed="true"]').textContent();
    assert.equal(await selected(), '全景');
    await hydrate({...external, view: 1, updatedAt: external.updatedAt-1});
    await hydrate(actual);
    assert.equal(await selected(), '全景');
  } finally { await browser.close(); }
})().catch(e => {console.error(e); process.exitCode = 1;});
""", playwright, browser_path, viewer.as_uri()], capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
