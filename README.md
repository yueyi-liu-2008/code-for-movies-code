# Code for Movies

A multi-agent, 3D white-box-guided multi-shot video generation pipeline. Given a long-form story prompt, **Code for Movies** decomposes the narrative into timed segments and cuts, builds and updates an editable pure-geometry Three.js 3D scene (`world.json`) alongside a decoupled character/prop appearance library, renders verified camera-guided proxy videos, synthesizes aligned keyframes and video clips across multiple video backends, and enforces multimodal continuity review before assembling the final `film.mp4`.

## Pipeline Architecture

![Pipeline Flowchart](assets/pipeline_flowchart.png)

1. **Global Story Planning** (`movie/story_agent.py`, `movie/stage_contracts.py`): Breaks an input story into timed segments, intra-segment hard cuts, camera intent, and visible subjects/props under strict JSON schema contracts.
2. **Photo-First Segment 1 & 3D World Reconstruction** (`movie/bootstrap_agent.py`, `movie/structure_geometry.py`, `movie/shape_feedback.py`): Generates Segment 1 and reconstructs a pure-geometry Three.js white model (`world.json`), separating visual identity traits and reference crops into the Appearance Library (`movie/appearance_db.py`, `movie/people.py`).
3. **Dual-Guided Subsequent Segments** (`movie/extend_agent.py`, `movie/block_agent.py`, `movie/geometry.py`, `movie/guide_repair.py`, `movie/proxy_quality.py`, `movie/opening_alignment.py`): Expands the 3D world as needed, plans camera trajectories and character/prop blocking, renders a 24 FPS Three.js white-box proxy MP4 with automated occlusion/flicker quality gates, synthesizes an aligned opening frame, and refines the video prompt against rendered frames (`movie/prompt_refine.py`).
4. **Multi-Provider Video Synthesis** (`movie/ark_video.py`, `movie/h3.py`, `movie/atlas_video.py`, `movie/shuyan_video.py`): Conditioned on both the verified 3D white-box proxy video and curated appearance references (supporting Volcengine Ark Seedance, MiniMax H3, Atlas Cloud, and Shuyan backends).
5. **Continuity Review & Cross-Segment Sync** (`movie/visual_verdict.py`, `movie/spatial_review.py`, `movie/review_delta.py`, `movie/handoff.py`): Runs multimodal continuity checks with targeted retry/rollback paths and synchronizes accepted scene and identity states before stitching `film.mp4`.

## Repository Structure

- `movie/` — Core Python pipeline, multi-agent stage orchestration, geometry/camera modules, and video/image provider clients.
- `movie/instructions/` — Role-specific system prompts for story planning, world building, retrieval, camera/blocking, prompt refinement, and review.
- `movie/schemas/` — JSON Schemas enforcing structured outputs and pure-geometry contracts.
- `movie/web/` — Three.js + Playwright headless renderer and interactive 3D world viewer.
- `examples/` — Sample story prompts (e.g., `examples/rain.txt`, `examples/returning-kite.txt`).
- `scripts/` — Utility configurations (e.g., `scripts/genericity-canaries.json`).
- `tests/` — Unit test suite (`unittest`).

## Requirements

- **Python 3.9+** with `Pillow>=9.1` and `numpy`:
  ```sh
  python3 -m pip install 'Pillow>=9.1' numpy
  ```
- **FFmpeg** (with `libx264` support) available on `PATH`.
- **Node.js & Playwright Chromium** for Three.js white-box proxy rendering:
  ```sh
  cd movie/web
  npm install
  npx playwright install chromium
  cd ../..
  ```
- **API Credentials** depending on your chosen providers:
  - `ARK_API_KEY` for Volcengine Ark Seedance / Seedream (default `--video-provider ark`)
  - `MINIMAX_API_KEY` for MiniMax H3 (`--video-provider minimax`)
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
