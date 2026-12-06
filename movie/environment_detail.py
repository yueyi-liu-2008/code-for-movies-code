"""Estimated joinery and profiles for observed furniture and structural templates.

Use the existing named parts as anchors. This adds construction geometry, never another
object, aperture or unsupported fixture. Numerical offsets are estimates in local metres.
"""


def _canonical_shade(parts):
    # An arbitrary custom cone is a finished design, not evidence for an enamel dome.
    # These are the dimension ratios of the simple lamp template, independent of size.
    foot, shade = parts["foot"]["size"], parts["shade"]["size"]
    return all(
        abs(actual / base - ratio) < 0.025
        for actual, base, ratio in zip(shade, foot, (0.85 / 0.88, 0.30 / 0.09, 0.65 / 0.85))
    )


def refine_environment(entity, *, granularity=None):
    """Return an upgraded entity, retaining object identity, authored parts and edits."""
    if granularity is not None:
        from .structure_geometry import normalize_granularity
        gran = normalize_granularity(granularity, default="medium")
        if gran == "low":
            return entity
    original = entity["parts"]
    by_id = {part["id"]: part for part in original}
    additions = []

    def add(name, parent, shape, position, size, rotation=(0, 0, 0)):
        if name in by_id:
            return
        part = {
            "id": name,
            "parent_id": parent,
            "shape": shape,
            "position": list(position),
            "size": list(size),
            "rotation": list(rotation),
        }
        additions.append(part)
        by_id[name] = part

    def trim(name, parent, box, scale):
        # Offsets and extent are fractions of the *authored* parent, including later edits.
        dims = by_id[parent]["size"]
        add(
            name,
            parent,
            "box",
            [v * n for v, n in zip(box, dims)],
            [v * n for v, n in zip(scale, dims)],
        )

    def matches(name, shape, parent=None):
        part = by_id.get(name)
        return bool(part and part["shape"] == shape and part["parent_id"] == parent)

    def straight_box(name):
        return matches(name, "box") and all(abs(angle) < 0.001 for angle in by_id[name]["rotation"])

    if (
        matches("foot", "cylinder")
        and matches("stem", "cylinder")
        and matches("arm", "capsule")
        and matches("shade", "cone")
        and _canonical_shade(by_id)
    ):
        # The rolled mouth and curved shoulder give the existing shade a formed silhouette.
        w, h, d = by_id["shade"]["size"]
        # Enclose the legacy cone; base and rim are offset to avoid coincident faces.
        add("shade_profile", "shade", "dome", (0, 0.008 * h, 0), (1.025 * w, 1.04 * h, 1.025 * d))
        add("shade_rim", "shade", "cylinder", (0, -0.47 * h, 0), (1.055 * w, 0.075 * h, 1.055 * d))
        add("shade_socket", "shade", "cylinder", (0, 0.42 * h, 0), (0.20 * w, 0.22 * h, 0.20 * d))
        w, h, d = by_id["foot"]["size"]
        add("foot_step", "foot", "cylinder", (0, 0.47 * h, 0), (0.69 * w, 0.54 * h, 0.69 * d))
        w, h, d = by_id["stem"]["size"]
        add("stem_collar", "stem", "cylinder", (0, -0.42 * h, 0), (2.2 * w, 0.13 * h, 2.2 * d))
        add("arm_joint", "stem", "sphere", (0, 0.45 * h, 0), (1.75 * w, 1.75 * w, 1.75 * d))

    elif all(
        straight_box(name)
        for name in ("top", "leg_-1_-1", "leg_1_-1", "leg_-1_1", "leg_1_1", "apron_-1", "apron_1")
    ):
        # Close the unfinished end frame at apron level without adding a shelf/drawer.
        top_x, top_y, top_z = by_id["top"]["position"]
        apron = by_id["apron_1"]
        for side in (-1, 1):
            a, b = (by_id[f"leg_{side}_{end}"] for end in (-1, 1))
            x = (a["position"][0] + b["position"][0]) / 2 - top_x
            z = (a["position"][2] + b["position"][2]) / 2 - top_z
            length = abs(a["position"][2] - b["position"][2])
            if length > 0:
                add(
                    f"end_apron_{side}",
                    "top",
                    "box",
                    (x, apron["position"][1] - top_y, z),
                    (0.76 * min(a["size"][0], b["size"][0]), apron["size"][1], length),
                )
            trim(f"top_underlip_{side}", "top", (0, -0.51, side * 0.463), (0.97, 0.27, 0.062))

    elif (
        matches("carcass", "box")
        and matches("drawer_0_0", "box")
        and matches("pull_drawer_0_0", "box", "drawer_0_0")
    ):
        # Frame the confirmed array on the stationary cabinet. Pulls remain children
        # of their separate drawer fronts and may still be translated individually.
        trim("cabinet_top_nosing", "carcass", (0, 0.475, 0.035), (1.006, 0.051, 1.10))
        trim("cabinet_bottom_rail", "carcass", (0, -0.481, 0.480), (0.99, 0.038, 0.14))
        for side in (-1, 1):
            trim(
                f"cabinet_face_stile_{side}", "carcass", (side * 0.491, 0, 0.492), (0.018, 0.94, 0.086)
            )
        for part in original:
            name = part["id"]
            drawer = part["parent_id"]
            if not (
                drawer
                and name == f"pull_{drawer}"
                and drawer.startswith("drawer_")
                and matches(drawer, "box")
                and matches(name, "box", drawer)
            ):
                continue
            # A single oval mounting plate sits at the surface of its moving drawer.
            # Keep the user's grip width, pull position and articulation unchanged.
            width, height, depth = part["size"]
            drawer_front = by_id[drawer]["size"][2] / 2
            z = drawer_front - part["position"][2]
            add(f"{name}_plate", name, "sphere", (0, 0, z), (1.28 * width, 1.60 * height, 0.32 * depth))

    elif all(straight_box(name) for name in ("jamb_-1", "jamb_1", "lintel", "sill")):
        # A stepped cross-section on the original aperture, seen from either side.
        # No pane, new opening, or opaque surface crosses the recorded clear width.
        for side in (-1, 1):
            parent = f"jamb_{side}"
            trim(f"jamb_rebate_{side}", parent, (side * 0.11, 0, 0.28), (1.20, 1.0, 0.60))
            trim(f"jamb_backstop_{side}", parent, (side * 0.08, 0, -0.43), (1.10, 1.0, 0.29))
        trim("head_rebate", "lintel", (0, 0.05, 0.30), (1, 0.90, 0.55))
        trim("sill_nosing", "sill", (0, -0.04, 0.19), (1.01, 0.83, 1.17))
        if matches("leaf", "box") and matches("handle", "sphere", "leaf"):
            handle = by_id["handle"]
            x, y, _ = handle["position"]
            w, h, d = handle["size"]
            leaf = by_id["leaf"]
            add(
                "handle_backplate",
                "leaf",
                "box",
                (x, y, leaf["size"][2] / 2),
                (1.27 * w, 1.45 * h, max(0.002, 0.15 * d)),
            )
            # Hinge knuckles belong to the authored swinging leaf, including its yaw.
            w, h, d = leaf["size"]
            for j, y in enumerate((-0.32 * h, 0.32 * h)):
                add(
                    f"hinge_knuckle_{j}",
                    "leaf",
                    "cylinder",
                    (-0.485 * w, y, 0),
                    (0.72 * d, 0.055 * h, 0.72 * d),
                )

    elif straight_box("eaves") and straight_box("outer_pillar_1"):
        posts = [
            p
            for p in original
            if p["id"].startswith("outer_pillar_") and p["id"][len("outer_pillar_") :].isdigit()
        ]
        if len(posts) > 1 and all(straight_box(post["id"]) for post in posts):
            roof = by_id["eaves"]
            span = [
                max(p["position"][i] for p in posts) - min(p["position"][i] for p in posts)
                for i in (0, 2)
            ]
            along = 0 if span[0] >= span[1] else 2
            across = 2 - along
            post = posts[0]
            t = min(post["size"][0], post["size"][2])
            # A curved or staggered row has no single axial fascia at these dimensions.
            if min(span) > 0.45 * t:
                return entity
            center = [
                sum(p["position"][i] for p in posts) / len(posts) - roof["position"][i]
                for i in range(3)
            ]
            center[1] = -0.5 * roof["size"][1] - 0.35 * t
            dims = [1.15 * t, 0.77 * t, 1.15 * t]
            dims[along] = max(span) + t
            add("eave_fascia", "eaves", "box", center, dims)
            for post in posts:
                name = post["id"]
                trim(f"{name}_base", name, (0, -0.468, 0), (1.33, 0.064, 1.33))
                trim(f"{name}_cap", name, (0, 0.459, 0), (1.24, 0.048, 1.24))
                center = [0, -0.54 * roof["size"][1], 0]
                center[along] = post["position"][along] - roof["position"][along]
                beam = [0.63 * t, 0.63 * t, 0.63 * t]
                beam[across] = 0.98 * roof["size"][across]
                add(f"roof_tie_{name}", "eaves", "box", center, beam)
    return {**entity, "parts": [*original, *additions]} if additions else entity


def refine_environments(world, references=(), shots=(), *, granularity=None):
    """Apply observed construction and terrain details in the shared world coordinates."""
    from .outdoor_detail import refine_outdoor
    entities = [
        refine_environment(e, granularity=granularity if granularity is not None else e.get("granularity"))
        for e in world["entities"]
    ]
    if any(old is not new for old, new in zip(world["entities"], entities)):
        world = {**world, "entities": entities}
    return refine_outdoor(world, references, shots, granularity=granularity)
