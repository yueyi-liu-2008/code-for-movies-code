# Code for Movies

A multi-agent, physics-simulated 3D white-box-guided multi-shot video generation pipeline. Given a long-form story prompt, **Code for Movies** decomposes the narrative into timed segments and cuts, builds and updates an editable pure-geometry 3D scene (`world.json`) alongside a decoupled character/prop appearance library, runs full **MuJoCo rigid-body & articulated-character physics simulation** with a closed-loop LLM Physics Interaction Director and visual audit to render verified 24 FPS white-box proxy videos, synthesizes aligned keyframes and video clips across multiple video backends, and enforces multimodal continuity review before assembling the final `film.mp4`.

## Pipeline Architecture

![Pipeline Flowchart](assets/pipeline_flowchart.png)

1. **Global Story Planning** (`movie/story_agent.py`, `movie/stage_contracts.py`): Breaks an input story into timed segments, intra-segment hard cuts, camera intent, and visible subjects/props under strict JSON schema contracts.
2. **Photo-First Segment 1 & 3D World Reconstruction** (`movie/bootstrap_agent.py`, `movie/structure_geometry.py`, `movie/shape_feedback.py`): Generates Segment 1 and reconstructs a pure-geometry 3D white model (`world.json`), separating visual identity traits and reference crops into the Appearance Library (`movie/appearance_db.py`, `movie/people.py`).
3. **Physics-Guided Blocking & MuJoCo White-Model Rendering** (`movie/extend_agent.py`, `movie/block_agent.py`, `movie/geometry.py`, `movie/proxy_physics.py`, `movie/mujoco_engine.py`, `movie/mujoco_agent.py`, `movie/proxy_visual_review.py`):
   - Compiles the 3D scene and articulated actors into MuJoCo (`mj_step` contact physics, ground reaction, walking biomechanics, damped-least-squares Jacobian arm IK, auto-giver handoff IK, real-physics anti-telekinesis contact gating, and bag/neck/foot rig sanitizers).
   - Runs a closed-loop **LLM MuJoCo Physics Director** (`movie/instructions/mujoco-director.md`) that inspects physical diagnostics (`penetrations`, `blocked_actors`, `flying_props`, `walking_issues`, `grasp_gaps`) and audits the actual rendered 24 FPS proxy video (`movie/instructions/proxy-visual-review.md`) before accepting the white model.
   - Aligns the segment opening frame (`movie/opening_alignment.py`, `movie/opening_seed.py`) and refines the video prompt against rendered frames (`movie/prompt_refine.py`) under a two-tier adherence contract (strict camera/layout/blocking vs. naturalistic fine physical contact).
4. **Multi-Provider Video Synthesis with Full Identity Library** (`movie/ark_video.py`, `movie/h3.py`, `movie/metaso_video.py`, `movie/atlas_video.py`, `movie/shuyan_video.py`): Conditioned on both the verified 3D white-box proxy video and curated cross-segment character/prop appearance references (supporting Volcengine Ark Seedance 2.5, MiniMax H3, Metaso MiniMax H3, Atlas Cloud, and Shuyan backends).
5. **Continuity Review & Cross-Segment Sync** (`movie/visual_verdict.py`, `movie/spatial_review.py`, `movie/review_delta.py`, `movie/handoff.py`): Runs multimodal continuity checks with targeted retry/rollback paths and synchronizes accepted scene and identity states before stitching `film.mp4`.

## Repository Structure

- `movie/` — Core Python pipeline, MuJoCo physics engine & director agent (`mujoco_engine.py`, `mujoco_agent.py`, `proxy_physics.py`, `proxy_visual_review.py`), multi-agent stage orchestration, geometry/camera modules, and video/image provider clients.
- `movie/instructions/` — Role-specific system prompts for story planning, world building, retrieval, camera/blocking, MuJoCo physics direction, proxy visual audit, prompt refinement, and review.
- `movie/schemas/` — JSON Schemas enforcing structured outputs and pure-geometry contracts.
- `movie/web/` — Three.js + Playwright headless renderer fallback and interactive 3D world viewer.
- `examples/` — Sample story prompts (e.g., `examples/rain.txt`, `examples/returning-kite.txt`).
- `scripts/` — Utility configurations (e.g., `scripts/genericity-canaries.json`).
- `tests/` — Unit test suite (`unittest`).

## Requirements

- **Python 3.9+** with `Pillow>=9.1`, `numpy`, and `mujoco`:
  ```sh
  python3 -m pip install 'Pillow>=9.1' numpy mujoco
  ```
- **FFmpeg** (with `libx264` support) available on `PATH`.
- **Node.js & Playwright Chromium** (optional, for the Three.js renderer fallback and interactive world viewer):
  ```sh
  cd movie/web
  npm install
  npx playwright install chromium
  cd ../..
  ```
- **API Credentials** depending on your chosen providers:
  - `ARK_API_KEY` for Volcengine Ark Seedance / Seedream (default `--video-provider ark`)
  - `MINIMAX_API_KEY` for MiniMax H3 (`--video-provider minimax`)
  - `METASO_API_KEY` for Metaso MiniMax H3 (`--video-provider metaso`)
  - `SHUYAN_API_KEY` for Shuyan (`--video-provider shuyan`)
  - Atlas Cloud credentials / local agent harness configuration when using `--provider atlas` or local CLI agents.

## Quick Start

Generate a film from a story file or prompt:
```sh
python3 -m movie run --story-file examples/rain.txt
python3 -m movie run --provider atlas --video-provider ark --story-file examples/rain.txt
```

Resume an interrupted run, or restart from a specific segment while keeping earlier accepted segments:
```sh
python3 -m movie resume RUN_DIR
python3 -m movie restart-from RUN_DIR --segment 2 --output NEW_RUN_DIR
```

Render or interactively inspect the saved 3D white model:
```sh
python3 -m movie render-world RUN_DIR --segment 1 --output /tmp/movie-white-model
python3 -m movie view-world RUN_DIR
```

Run the unit test suite:
```sh
python3 -m unittest discover -s tests
```
