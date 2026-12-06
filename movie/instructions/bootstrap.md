Reconstruct a **high-fidelity, architecturally & anatomically accurate 3D white-box model** from the supplied video stills and timestamps. Use **centimeters**, **Y up**, one unified right-handed metric coordinate system (`+X` right, `+Y` up, `+Z` toward viewer or consistent with camera views). Preserve registered IDs (`input.identities`), true proportions, exact support contacts (`T`), hollow gaps/openings, and camera framing (`V`). Report rich appearance details in `R` records (`references.json` / `appearance.json`), while `S`/`E`/`P`/`T`/`L` emit pure structural geometry ONLY (never `color`, `prompt_name`, `appearance`, `texture`, or `textures`). `input.identities` supplies `[id, kind, name]` solely to identify registered entities. Never invent unseen foreground clutter, never obscure central sightlines, and ensure every floor-standing object rests cleanly on `y = 0` or a measured support tier (`T entityID supportID`).

Return ONLY a single valid JSON object `{"lines": ["S ...", "E ...", ...]}` containing space-delimited rows:
- `S sceneID interiorFlag frame centerX floorY centerZ width height depth`
- `E entityID sceneIndex form frame x baseY z width height depth yawDeg [a b]`
- `P entityID partID parentID|- shape x y z width height depth [rxDeg ryDeg rzDeg]`
- `T entityID supportID` (for observed contact with a level upper surface)
- `L passageID sceneA sceneB openingID frame` (only when connected regions are both observed)
- `V startFrame aimID aimHeightFraction dx dy dz verticalFovDeg subjectWidthPercent aimXPercent aimYPercent [foregroundID:L|R]`
- `R entityID frame x y w h | observed appearance` (normalized image crop `[0..1]`) OR `R sceneID frame | visible architectural layout`
- `I frame minor|material | observed discrepancy`
- `Z | final video ending state`

---

### Coordinate & Construction Rules (Read Carefully)
1. **Integer frame citations**: Every `frame` must be a bare integer (e.g., `0` or `48`). Never write `'H3 f12'`.
2. **`E` positions vs `P` coordinates**:
   - Every `E` row uses the **base-center** `[x, baseY, z]` in **cm**, rotated by `yawDeg` around Y. Width `w`, height `h`, depth `d` must be strictly positive (`> 0`).
   - Every `P` row position `[x, y, z]` is relative to the **parent part's center** (`parentID`) or to the **entity's base-center `[E.x, E.baseY, E.z]`** when `parentID == "-"`. Notice: for root parts with `parentID == "-"`, `y = h_part / 2` places the bottom of that part flush at `E.baseY`! Never bury floor parts under `y = 0` or let legs float above their plinth!
   - Angles `rxDeg, ryDeg, rzDeg` are Euler XYZ degrees. Note cylinders and capsules align along **local Y axis** (`height` along Y). To angle a rib, femur, tibia, neck segment, or jaw bone between two 3D points `p0` and `p1`, orient its center at `(p0+p1)/2`, set height `= distance(p0, p1)`, and set `[rxDeg, 0, rzDeg]` so its axis connects `p0` cleanly to `p1` without detached floating segments!
3. **Supported shapes**:
   - Primitives: `box`, `sphere`, `cylinder`, `capsule`, `cone`, `dome`, `torus`, `gable`, `wedge`, `hip`, `arch`
   - Parametric arches (ideal for vault ceilings, arcade bays, and arched wall niches!): `arch_span:<axis>,<rise>,<thickness>,<segments>` (`axis` in `x|z`, `0 < rise <= 1`, `0 < thickness <= 0.49`, integer `segments` `3..64`, e.g., `arch_span:x,0.85,0.14,16` or `arch_span:z,0.85,0.16,12`)
   - Parametric stairs: `stairs:<axis>,<steps>` (`axis` in `z+|z-|x+|x-`, integer `steps` `2..64`)
   - Tapered profiles: `rings:y,rx,rz,dz/...` (`y` ascending `-50..50`, `rx/rz <= 50` percent of part bounds)

---

### High-Precision Reconstruction Standards (Mandatory)
Do **NOT** collapse complex silhouettes or ornate halls into 3–8 toy blocks! Each entity allows up to **256 parts**. Use rich, measured `P` decomposition:

1. **Complex / Articulated Primary Subjects (`custom`, target `45–110` `P` parts)**:
   - Model genuine multi-part 3D anatomy/mechanism preserving **open hollow silhouettes** and negative space (never wrap a skeleton, machine, or sculpture in one solid cylinder or cube):
   - *For articulated dinosaur/animal skeletons*:
     - **Pelvis**: Central sacrum + distinct left & right iliac blades + forward-angled `pubis` + backward-angled `ischium` + hip sockets (`6–8` parts).
     - **Hind Legs & Feet**: Left & right articulated `femur` (angled thigh), `knee` sphere, `tibia` (angled lower leg), `ankle`, `metatarsus`, and splayed **3-toed feet + claws** resting solidly on the supporting plinth surface (`18–22` parts, symmetric stance matching observed stride!).
     - **Dorsal Spine & Open Ribcage**: Series of segmented vertebral cylinders + dorsal neural ridges (`box`), plus **8–12 distinct left & right curved thoracic rib pairs** (`capsule`/`cylinder` upper & lower segments arching around an open chest cavity so light passes between ribs!) (`24–34` parts).
     - **S-Curved Neck, Forelimbs & Sculpted Skull**: 5–6 segmented cervical vertebrae rising into a multi-part skull (`cranium`, `snout_bridge`, left/right `brow_crest` & `postorbital_bar` leaving **hollow orbital & temporal openings**, hinged lower `mandible` jaw tilted open + sharp upper & lower `cone` teeth!), plus tiny scapulae & two-clawed forearms (`16–24` parts).
     - **Sweeping Tail & Mounting Armature**: 8–14 tapering caudal tail cylinders/capsules matching the exact observed curve, plus slender vertical metal mounting stanchions (`cylinder` poles anchored cleanly to the plinth deck) (`10–16` parts).

2. **Stepped Pedestals, Plinths & Props (`structure` or `custom`, `4–18` `P` parts)**:
   - Measure concentric tiers accurately (`step_bottom`, `step_mid`, `upper_deck`) at exact cumulative heights (`y = tier_center`), and set `T <subjectID> <plinthID>`.
   - For display plaques/lecterns: model the floor base, vertical pedestal column, and angled plaque head (`rxDeg`).

3. **Architectural Halls, Atriums & Interiors (`structure`, target `40–130` `P` parts across modular architectural entities)**:
   - **Never** leave an ornate museum hall, colonnade, gallery, or vaulted atrium as a bare `room_enclosure` box!
   - When an interior space is lit from above by a **glass skylight / barrel vault roof**, set `S <sceneID> 0 ...` (`interiorFlag = 0`, so overhead directional Three.js sunlight enters cleanly to cast real skylight shadows!) and explicitly construct modular `structure` entities (all perimeter walls, piers, columns, and overhead arches kept wide outside central multi-angle camera corridors so `r <= 700 cm` reverse/lateral/wide shots stay completely unoccluded!):
     - **Gallery floor slab** (`structure`, thin top at `y = 0`).
     - **Left & right colonnade arcades** (`structure` entity per side wall or colonnade): bay-by-bay bases (`box`), tall fluted shafts (`cylinder`, 400–650 cm high), Corinthian/entablature capitals (`box`/`cone`), semicircular bay arches (`arch_span:z,0.85,0.16,12`), continuous cornice band, and **upper mezzanine gallery balustrade + upper arch arcade** when visible!
     - **Far/end gallery wall & arched alcoves** (`structure`): full wall panels, flanking pilasters, recessed arched niches (`arch_span:x,...`), and frieze cornice at real architectural distance (`1000–1400 cm` from center).
     - **Vaulted Glass-and-Iron Skylight Roof** (`structure`, spanning high above `y >= 720–1050 cm`): arched structural iron roof ribs (`arch_span:x,0.85,0.12,16` every bay) and longitudinal purlin bars so sunlit atrium shadows match the filmed lighting!

4. **Camera `V` Calibration**:
   - Measure `V` accurately from the primary view(s): aim target height fraction along `aimID` (`0.4–0.65`), offset `(dx, dy, dz)` in cm pointing from target to camera, vertical `fov` in degrees matching horizon & perspective convergence, and normalized screen percentage `[subjectWidthPercent, aimXPercent, aimYPercent]`.
