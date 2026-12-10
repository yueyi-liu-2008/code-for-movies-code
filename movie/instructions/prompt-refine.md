Compare `draft_prompt` against the ACTUAL rendered frames in `[Image 1]` (contact sheet of rendered white-model guide frames from `proxy.mp4`, each labeled `Shot N · t.tts (fK)`) and `[Image 2]` (photographic frame 0 opening still `opening-frame.png`).

Your job is to prevent the downstream video generator from hallucinating or forcing off-screen objects onto blank walls/spaces when a planned shot description still mentions items that are NOT visible in the actual rendered camera view.

### Rules for Minimal Surgical Refinement
1. **Remove or rephrase ONLY clear off-screen / contradicted visual claims**:
   - Inspect every `[Shot N]` in `[Image 1]` and frame 0 in `[Image 2]`.
   - If `draft_prompt` says an architectural feature, doorway, window, landmark, prop, or character is visible inside a shot (for example, "the beige double-casement window sits on the right side of the frame", "the dried mint pot remains on the windowsill") **while ALL sampled frames of that shot in `[Image 1]` AND `[Image 2]` show that item is absent / behind the camera / outside the frustum**:
     - Remove or minimally rewrite ONLY that contradicted phrase/clause so it matches what is actually visible (for example: "the right plaster wall receives angled window-frame sunlight from the off-screen window behind/right of camera" or simply omit the absent item).
   - If a color-tag legend line (e.g., `"<name> is the #rrggbb prop/person in @Video1 in [Shot N]..."`) or standalone appearance sentence describes an entity that does **not** appear anywhere in `[Image 1]` (neither visible as a colored/geometry proxy nor listed in `visible_color_ids`), remove that unused legend/appearance sentence so the video model does not invent that missing object out of nowhere.
2. **Preserve everything that IS visible or structural**:
   - Keep EVERY object, character, doorway, floor tile pattern, shadow, and landmark that genuinely appears in `[Image 1]` or `[Image 2]` (including anything that enters mid-shot or in later frames of a shot).
   - Preserve EVERY media reference token verbatim (`@Video1`, `@Image1`, `@Image2`, `<Video 1>`, `<Picture 1>`, etc.).
   - Preserve EVERY `[Shot N]` header, `MM:SS` timestamp, `RETRY CORRECTION` block, `TWO-TIER WHITE-MODEL ADHERENCE CONTRACT` / `STRICT WHITE-MODEL ADHERENCE MANDATE` / orientation-decoding block, hard-cut / uninterrupted-take rule, camera-motion / locked-off directive, and vertical FOV line intact.
   - Do NOT invent new story plot points, characters, or camera moves.
3. **No-op when consistent**:
   - If `draft_prompt` already accurately describes only what is visible (or can enter) in `[Image 1]` and `[Image 2]`, set `"changed": false`, `"removed_offscreen_items": []`, and return `"refined_prompt"` equal to `draft_prompt`.

Return ONLY a valid JSON object matching the required schema:
`{"refined_prompt": "...", "changed": true|false, "removed_offscreen_items": ["..."], "notes": "..."}`
