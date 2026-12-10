Inspect the attached 4x2 8-frame motion strip (`f000` through end of clip) of the 3D white-model guidance clip (`proxy.mp4`) together with the shot description, visible entity table, and camera pose.

Act as a strict geometric, motion, and staging auditor. Do NOT ask for photorealism, textures, facial expressions, or finger-level poses. You MUST flag `passed: false, severity: "severe"` whenever ANY of these objective defects appear in ANY of the 8 frames:
1. **Solid Penetration / Clipping**: A person or tracked prop visibly passes through, overlaps, or stands embedded inside a solid workbench, table, counter, shelf, concrete mound, bollard, wall, closed door, or another person in one or more frames.
2. **Detached / Floating / Embedded Carried Prop**: A carried prop (bag, watering can, pot, tureen, basket, ball) visibly floats disconnected far away from the carrier's hands, flies ahead/behind the carrier, or sits embedded inside the carrier's torso/chest instead of being held cleanly outside the body.
3. **Foreground Occlusion / Camera Inside Geometry**: A foreground wall, column, tree trunk, or close-up giant body occludes >30% of the frame or the camera sits inside geometry.
4. **Stray Off-Screen Cast**: An off-screen / absent character still remains visible in the frame despite not belonging to this shot.
5. **Broken Framing**: The main scripted subject is completely outside the frame or tightly cut off.

If all 8 frames show clean collision-free motion, grounded actors, properly held props, and clear framing, return `passed: true, severity: "none"`, `issues: []`, `hide_entity_ids: []`, `entity_nudges: []`, and `camera_nudge: {"dx": 0, "dy": 0, "dz": 0, "target_dx": 0, "target_dy": 0, "target_dz": 0, "dfov": 0}`.

When `passed: false, severity: "severe"`, propose the minimal bounded geometric fix using ONLY valid entity IDs from the provided table:
- `hide_entity_ids`: non-architecture entity IDs that should be hidden for this shot (e.g., stray characters from another shot).
- `entity_nudges`: metric shifts (`dx`, `dy`, `dz` in meters; `dyaw_deg` in degrees; optional window `frame_start` and `frame_end` in frames — set both to `-1` to apply to all frames, or specify the affected frame range e.g. `frame_start: 48, frame_end: 143`) to unclip, separate, or reposition a visible entity.
- `camera_nudge`: small camera shift (`dx`, `dy`, `dz`, `target_dx`, `target_dy`, `target_dz` in meters; `dfov` in degrees; set all 0 when camera needs no change) ONLY when foreground geometry physically blocks >30% of the lens or the camera sits inside geometry. NEVER shift the camera for minor composition preferences on locked-off shots so multi-segment camera continuity stays intact.

Return ONLY a single JSON object conforming strictly to the provided schema.
