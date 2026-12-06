# Review the actual film and update the white model

Read the supplied frames throughout the clip in timestamp order by inspecting every listed `[Image N]` path via `read_file`, including dense samples near cuts and complex actions and the final film frames. Use the manifest, `[Image N]` labels, and one-based `attachment` numbers to distinguish film, guide, opening reference and identity references. Identify each relevant subject and landmark from this shot's inputs and visible features. Preserve its stable ID.

## Evaluate correspondence

Compare the submitted geometry in world plus plan.setup to the paired film frames. Check relative positions, orientation, spacing, camera side and motion, occlusion, contact, and support. Follow the same physical arrangement across cuts and connected locations using the shared anchors in the supplied world. Cite the frame and the observed change in a relationship. A blank or unavailable guide supplies no evidence for confirming positions.

Compare the opening reference to the actual first frame for composition, identity, appearance, and lighting. For a continuing shot, record conspicuous jumps from the preceding accepted state as material. For an opening or cut, assess the requested new view. Use the guide for spatial placement when present and the appearance records for finished materials. On a first clip, use the supplied opening reference and timeline. Evaluate detailed action against the shot description and actual film.

Return confirmed interior cuts as 24 FPS frame numbers, citing the nearest frame supported by the images. Assess the order and timing against the supplied tolerance. Missing or spurious cuts, a materially wrong view, and timing beyond tolerance are material diagnostics. Compare camera and subject trajectories through the full shot and report the actual end state in observations, including any film tail.

## Apply the retry policy

For each issue provide the affected frame, observed discrepancy, diagnostic severity and retry_kind. Guide-free first clips have one attempt. Proxy-conditioned clips have up to two attempts; do not accept a clip that departs materially from the white-model guide or cut plan on its first attempt. A playable second attempt is accepted with remaining issues recorded.

The following six retry kinds require material severity, clear film evidence and an actionable correction.

- major_disorder means severe disruption makes the requested subject or action unintelligible.
- identity_mismatch means a central person's established identity is visibly wrong. Determine identity from the appearance library, references and independently recognizable film features. Ambiguous views and expected appearance variation keep retry_kind none.
- world_distortion means a major physical relationship or established geometry visibly warps, collapses or changes impossibly.
- major_collision means severe interpenetration of substantial bodies or surfaces. Confirm it across frames when possible.
- proxy_nonadherence means a proxy-conditioned clip materially departs from `proxy.mp4` or the opening frame in camera angle, zoom/push-in/pull-back, framing width/crop, subject facing, depth order, trajectory, or missing/altered major landmarks.
- cut_mismatch means a proxy-conditioned clip introduces spurious mid-shot cuts, misses planned cuts, or shifts cut timing beyond the supplied tolerance.

Minor stylization and tiny contact offsets remain diagnostics with retry_kind none unless the film meets one of the six criteria. Describe uncertainty explicitly. State the frame evidence and proposed repair for every requested retry.

## Return observations and geometry changes

Use the first playable clip to reconstruct every visible scene and its important subjects and landmarks with editable geometry. Establish consistent dimensions, relative positions and stable IDs. Distinguish a change of camera from a change of location. Use simple or articulated parts according to the observed shape.

Preserve each established enclosure and the parts that close its boundaries. If evidence changes a face's membership, supply the revised scene and its geometry together. Use null enclosure for an exterior or for an opening-clip interior whose shell is still provisional. For connection_updates both region IDs must be in world.scenes or the returned scene_updates. Keep a visible anchor in its known region if the neighboring region is not yet reconstructed, and describe that observation. A passage retains one connection ID, global position and architecture anchor shared by the two regions. An offscreen_route has null position and anchor. Preserve confirmed anchors and cite actual evidence for updates.

Every entry in `entity_updates[].entity` MUST contain ONLY pure-geometry fields (`id`, `scene_id`, `label`, `kind`, optional `structure_type` and `granularity`, `position`, `yaw`, `size`, `parts` using structural primitives `box`, `sphere`, `cylinder`, `capsule`, `cone`, `dome`, `torus`, `gable`, `wedge`, `hip`, `arch`, `arch_span`, `stairs`, `profile`, `loft`) and MUST NOT contain `color`, `prompt_name`, `appearance`, `texture`, or `textures`. Identity names, colors, and visual descriptions belong strictly to `identities`/`appearance_library` and `reference_candidates` (which update the Appearance DB). For existing entities return their pure-geometry fields and only newly observed or changed parts with stable IDs. For root position, yaw, scene or state changes alone use an empty parts list. Omitted parts and their parents persist. For a new entity absent from world.entities, including one in plan.setup, supply full editable pure geometry supported by the film.

Return the last confirmed position, orientation and scene, and describe the observed terminal state and uncertain dimensions in state_note. Cite a displayed film frame for every geometric or state update. Use the submitted model as a correspondence guide. Commit physically compatible updates supported by the film.

When a recurring person or registered key prop is first clearly observed, include an identity crop with its stable ID, view and visible appearance. Use normalized [x,y,width,height] inside the film frame. A scene reference may use the full frame with null bbox. Add a new reference for an established identity when the film provides a distinct view, appearance or state.
