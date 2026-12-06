"""Pure-geometry structural white-box synthesis and tunable granularity scaling."""

from __future__ import annotations

import copy
import math
import re
from typing import Iterable, Literal

GRANULARITIES = ("low", "medium", "high")
MIN_PARTS_PER_ENTITY = 1
MAX_PARTS_PER_ENTITY = 256
PART_BUDGETS = {"low": 16, "medium": 48, "high": 160}

_NUM_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)")

_BUILDING_TYPES = frozenset({
    "building",
    "timber_building",
    "house",
    "shop_building",
    "workshop",
    "pavilion",
    "tower",
    "arcade",
})
_BRIDGE_TYPES = frozenset({
    "bridge",
    "arch_bridge",
    "stone_bridge",
    "beam_bridge",
    "truss_bridge",
    "footbridge",
    "slab_bridge",
    "railing_free_bridge",
    "open_bridge",
})
_VEHICLE_TYPES = frozenset({
    "car",
    "coupe",
    "sedan",
    "saloon",
    "hatchback",
    "suv",
    "crossover",
    "automobile",
    "sports_car",
    "rally_car",
    "truck",
    "van",
    "boat",
    "ferry",
    "train",
    "tram",
    "cart",
    "wagon",
})
_TERRAIN_TYPES = frozenset({
    "terrain",
    "courtyard_terrain",
    "canal_bank",
    "hillside",
    "road_terrain",
})
_FURNITURE_TYPES = frozenset({
    "table",
    "cabinet",
    "shelf",
    "lamp",
    "door",
    "window",
    "case",
    "board",
    "dial",
})
_PROP_PRESETS = frozenset({
    "lantern",
    "crate",
    "barrel",
    "bench",
    "signpost",
    "railing",
})
_PROP_ACCESSORY_HEAD_NOUNS = frozenset({
    "tool", "tools", "key", "keys", "lid", "lids", "cap", "caps",
    "hook", "hooks", "handle", "handles", "blade", "blades",
    "bracket", "brackets", "hinge", "hinges", "latch", "latches",
    "lock", "locks", "nail", "nails", "screw", "screws",
    "bolt", "bolts", "strap", "straps", "chain", "chains",
    "wheel", "wheels", "rim", "rims", "knob", "knobs",
    "cover", "covers", "mat", "mats", "cloth", "cloths",
    "tag", "tags", "label", "labels", "sign", "signs",
    "plaque", "plaques", "mount", "mounts", "stand", "stands",
    "holder", "holders", "rack", "racks", "bag", "bags",
    "pouch", "pouches",
})
_PROP_MODIFIER_SUFFIXES = frozenset({
    "left", "right", "front", "back", "rear", "top", "bottom",
    "north", "south", "east", "west", "n", "s", "e", "w", "l", "r",
    "a", "b", "c", "d", "old", "new", "small", "large", "big",
    "tall", "short", "long", "wide", "wood", "wooden", "iron",
    "metal", "stone", "oak", "pine", "brass", "steel",
})
_PROP_MIN_SCALE = {
    "bench": (0.60, 0.25, 0.20),
    "crate": (0.22, 0.15, 0.15),
    "barrel": (0.20, 0.25, 0.20),
    "lantern": (0.10, 0.14, 0.10),
    "signpost": (0.15, 0.60, 0.08),
    "railing": (0.50, 0.30, 0.04),
}
_NON_BUILDING_HEAD_NOUNS = frozenset({
    "plaque", "sign", "signpost", "key", "lamp", "lantern", "post", "pole", "pot",
    "tree", "bush", "bench", "door", "window", "gate", "wall", "fence", "curb",
    "threshold", "step", "steps", "scaffold", "scaffolding", "net", "netting",
    "curtain", "awning", "rack", "table", "chair", "stool", "crate", "barrel",
})
_VEHICLE_ACCESSORY_NOUNS = frozenset({
    "key", "wheel", "tire", "tyre", "mirror", "lamp", "seat", "door", "sign", "model", "toy", "plaque",
})
_TREE_TOKENS = frozenset({
    "tree", "sycamore", "willow", "oak", "pine", "maple", "birch", "elm", "mulberry",
    "ginkgo", "bamboo", "shrub", "bush", "hedge", "foliage", "sapling",
    "cypress", "poplar", "cedar",
})
_NON_TREE_TOKENS = frozenset({
    "door", "window", "gate", "umbrella", "parasol", "sunshade", "stall", "tent",
    "awning", "marquee", "hat", "cap", "helmet", "luggage", "suitcase", "chest",
    "car", "truck", "van",
})
_SCAFFOLD_TOKENS = frozenset({
    "scaffold", "scaffolding", "netting", "mesh", "staging", "trellis", "lattice",
})
_WALL_BARRIER_TOKENS = frozenset({
    "wall", "fence", "parapet", "balustrade", "barrier", "curb", "threshold",
})
_POLE_TOKENS = frozenset({
    "pole", "post", "pillar", "column", "mast", "bollard", "stanchion",
})


def normalize_granularity(value, default: str = "medium") -> Literal["low", "medium", "high"]:
    """Normalize a string or numeric granularity into 'low', 'medium', or 'high'."""
    if default not in GRANULARITIES:
        raise ValueError(f"Invalid default granularity: {default!r}")
    if value is None:
        return default  # type: ignore[return-value]
    if isinstance(value, bool):
        raise ValueError(f"Invalid granularity boolean: {value!r}")
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite granularity: {value!r}")
        if value <= 1.5:
            return "low"
        if value < 2.5:
            return "medium"
        return "high"
    if isinstance(value, str):
        token = value.strip().casefold()
        if token in GRANULARITIES:
            return token  # type: ignore[return-value]
        if _NUM_RE.fullmatch(token):
            parsed = float(token)
            if not math.isfinite(parsed):
                raise ValueError(f"Non-finite granularity: {value!r}")
            return normalize_granularity(parsed, default=default)
        raise ValueError(f"Invalid granularity: {value!r}")
    raise ValueError(f"Unsupported granularity type: {type(value).__name__}")


def structural_part_budget(granularity) -> int:
    """Return the per-entity part budget for the given granularity level."""
    return PART_BUDGETS[normalize_granularity(granularity)]


def _normalize_structure_token(raw: str) -> str:
    token = re.sub(r"[\s-]+", "_", raw.strip().casefold()).strip("_")
    aliases = {
        "staircase": "stairs",
        "stairway": "stairs",
        "stair": "stairs",
        "courtyard": "courtyard_terrain",
        "canal": "canal_bank",
        "road": "road_terrain",
        "wagon": "cart",
        "tram": "train",
        "lorry": "truck",
        "cottage": "house",
    }
    return aliases.get(token, token)


def _enclosure_owns(scene: dict | None, entity_id: str) -> bool:
    if not scene or not scene.get("enclosure"):
        return False
    enc = scene["enclosure"]
    refs = [*enc.get("floor", ()), *enc.get("ceiling", ()), *(r for wall in enc.get("walls", ()) for r in wall)]
    return any(r.get("entity_id") == entity_id for r in refs)


def classify_structure(entity: dict, *, scene: dict | None = None) -> str:
    """Classify an entity purely from structural fields and part topology (zero appearance prose)."""
    raw_type = entity.get("structure_type")
    if isinstance(raw_type, str) and raw_type.strip():
        return _normalize_structure_token(raw_type)

    kind = entity.get("kind", "prop")
    if kind == "person":
        return "humanoid"

    pids = {p["id"] for p in entity.get("parts", ())}
    raw_id = str(entity.get("id", ""))
    norm_id = re.sub(
        r"([A-Z]+)([A-Z][a-z])",
        r"\1_\2",
        re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", raw_id),
    ).casefold()
    token_list = re.findall(r"[a-z]+|[0-9]+", norm_id)
    tokens = set(token_list)
    alpha_tokens = [t for t in token_list if not t.isdigit()]
    head_token = alpha_tokens[-1] if alpha_tokens else ""
    joined_tokens = f"_{'_'.join(token_list)}_" if token_list else ""

    # Topology signatures
    wheel_count = sum(
        1
        for pid in pids
        if re.search(r"wheel|tyre|tire", pid, re.I)
        and not re.search(r"rim|hub|spoke|steering|well|arch|trim|spare|wheelbase", pid, re.I)
    )
    if "car_body" in pids or ({"body", "cabin"} <= pids and wheel_count >= 4):
        return "car"
    if "hull" in pids or "gunwale_l" in pids or "gunwale_r" in pids:
        return "boat"
    if "cab" in pids and ("cargo_box" in pids or "bed" in pids or "bed_floor" in pids):
        return "truck"
    if ("deck" in pids or "sg_deck" in pids) and any(
        k == "arch" or k.startswith(("pier_", "railing_", "ramp_", "truss_", "sg_arch", "sg_pier_", "sg_railing_", "sg_ramp_", "sg_truss_"))
        for k in pids
    ):
        if any("arch" in k for k in pids) or "arch" in tokens:
            return "arch_bridge"
        if any("truss" in k for k in pids) or "truss" in tokens:
            return "truss_bridge"
        return "bridge"

    # Explicit furniture part signatures
    if {"foot", "stem", "arm", "shade"} <= pids:
        return "lamp"
    if {"top", "leg_-1_-1", "leg_1_-1", "apron_-1"} <= pids:
        return "table"
    if {"carcass", "drawer_0_0", "pull_drawer_0_0"} <= pids:
        return "cabinet"
    if {"jamb_-1", "jamb_1", "lintel", "sill"} <= pids:
        return "leaf" in pids and "door" or "window"
    if "eaves" in pids and "outer_pillar_1" in pids:
        return "arcade"

    if _enclosure_owns(scene, entity.get("id", "")):
        return "room_enclosure"

    size = entity.get("size") or [1.0, 1.0, 1.0]
    w, h, d = (float(size[0]), float(size[1]), float(size[2]))

    # ID-token structural fallback (never appearance prose), guarded by kind & physical scale
    is_arch_or_unparted_large = kind == "architecture" or (not pids and max(w, d) >= 2.5)
    for prefix, mapped in (
        ("arch_bridge", "arch_bridge"),
        ("stone_bridge", "stone_bridge"),
        ("beam_bridge", "beam_bridge"),
        ("truss_bridge", "truss_bridge"),
        ("footbridge", "footbridge"),
        ("slab_bridge", "slab_bridge"),
        ("railing_free_bridge", "railing_free_bridge"),
        ("open_bridge", "open_bridge"),
        ("bridge", "bridge"),
        ("timber_building", "timber_building"),
        ("shop_building", "shop_building"),
        ("building", "building"),
        ("house", "house"),
        ("workshop", "workshop"),
        ("pavilion", "pavilion"),
        ("tower", "tower"),
        ("ferry", "ferry"),
        ("boat", "boat"),
        ("truck", "truck"),
        ("van", "van"),
        ("train", "train"),
        ("tram", "train"),
        ("cart", "cart"),
        ("wagon", "cart"),
        ("rally_car", "car"),
        ("sports_car", "car"),
        ("courtyard_terrain", "courtyard_terrain"),
        ("courtyard", "courtyard_terrain"),
        ("canal_bank", "canal_bank"),
        ("canal", "canal_bank"),
        ("hillside", "hillside"),
        ("road_terrain", "road_terrain"),
        ("terrain", "terrain"),
        ("stairs", "stairs"),
        ("staircase", "stairs"),
        ("lantern", "lantern"),
        ("crate", "crate"),
        ("barrel", "barrel"),
        ("bench", "bench"),
        ("signpost", "signpost"),
        ("railing", "railing"),
    ):
        if not (f"_{prefix}_" in joined_tokens or prefix in tokens):
            continue
        if mapped in _BUILDING_TYPES:
            if (kind == "architecture" and max(w, d) >= 1.5 and h >= 1.5 and min(w, d) >= 0.35
                    and not (tokens & _NON_BUILDING_HEAD_NOUNS)):
                return mapped
            continue
        if mapped in _BRIDGE_TYPES or mapped in _TERRAIN_TYPES or mapped == "stairs":
            if (is_arch_or_unparted_large and max(w, d) >= 1.5
                    and not (tokens & _NON_BUILDING_HEAD_NOUNS)):
                return mapped
            continue
        if mapped in _VEHICLE_TYPES:
            if max(w, h, d) >= 0.8 and not (tokens & _VEHICLE_ACCESSORY_NOUNS):
                return mapped
            continue
        if mapped in _PROP_PRESETS:
            if (tokens & _PROP_ACCESSORY_HEAD_NOUNS) and head_token != prefix:
                continue
            min_maj, min_h, min_min = _PROP_MIN_SCALE[mapped]
            if not (max(w, d) >= min_maj and h >= min_h and min(w, d) >= min_min):
                continue
            if len(pids) >= 2 and head_token and head_token != prefix and head_token not in _PROP_MODIFIER_SUFFIXES:
                continue
            return mapped
        return mapped
    if "car" in tokens and max(w, h, d) >= 0.8 and not (tokens & _VEHICLE_ACCESSORY_NOUNS):
        return "car"

    # Organic, scaffolding, barrier & pole guards BEFORE architecture->building fallback
    if not (tokens & {"door", "window", "gate"}):
        has_trunk = any(re.search(r"(?:^|_)trunk(?:_|\d|$)", pid, re.I) for pid in pids)
        has_carpet = any(re.search(r"(?:^|_)(?:carpet|scatter|drift|mound|litter|fallen)(?:_|\d|$)", pid, re.I) for pid in pids)
        if not (tokens & _NON_TREE_TOKENS) and (has_trunk or not has_carpet):
            if any(re.search(r"(?:^|_)(?:bough|foliage|frond|shrub)(?:_|\d|$)", pid, re.I) for pid in pids):
                return "tree"
            if has_trunk and (
                kind == "architecture"
                or any(re.search(r"(?:^|_)(?:bough|branch|canopy|foliage|crown)(?:_|\d|$)", pid, re.I) for pid in pids)
            ):
                return "tree"
            if kind == "architecture" and (tokens & _TREE_TOKENS):
                return "tree"
        if any(re.search(r"scaffold|netting|trellis|lattice|mesh_bay|net_bay|net_panel", pid, re.I) for pid in pids):
            return "scaffolding"
        if kind == "architecture" and (
            (tokens & _SCAFFOLD_TOKENS)
            or (("net" in tokens or "nets" in tokens) and min(w, d) <= 0.35 and h >= 1.0)
        ):
            return "scaffolding"
        if kind == "architecture" and (tokens & _WALL_BARRIER_TOKENS) and min(w, d) < 0.75 * max(w, d):
            return "wall_barrier"
        if (kind == "architecture" or len(pids) <= 1) and (tokens & _POLE_TOKENS) and h >= 2.0 * max(w, d):
            return "utility_pole"

    # Size & kind fallback
    if kind == "architecture":
        if any(k.startswith("wall_") for k in pids) or "ceiling" in pids:
            return "room_enclosure"
        if "floor" in pids and len(pids) == 1:
            return "terrain"
        if (
            pids
            and "floor" not in pids
            and not any(pid.startswith("terrain_") for pid in pids)
            and re.search(
                r"(?:^|_)(?:carpet|scatter|drift|mound|litter|fallen|foliage|leaf|leaves|snow|puddle|facade|pane)(?:_|\d|$)",
                f"{norm_id} {' '.join(pids)}",
                re.I,
            )
        ):
            return "custom_structure"
        if "floor" in pids or (min(w, d) >= 2.5 and h <= 1.2):
            return "terrain"
        if len(pids) >= 2 or raw_type == "custom_structure":
            return "custom_structure"
        if max(w, h, d) >= 2.5 and min(w, d) >= 0.4 and h >= 1.5:
            return "building"
        return "building" if max(w, d) >= 1.5 and h >= 1.5 else "custom_structure"

    return "custom_structure"


def _clamp_vec3(values, lo: float, hi: float, ndigits: int = 5) -> list[float]:
    return [round(max(lo, min(hi, float(v))), ndigits) for v in values]


def _make_builder(entity: dict, budget: int):
    parts = copy.deepcopy(list(entity.get("parts", ())))
    by_id = {p["id"]: p for p in parts}
    cap = min(max(len(parts), budget), MAX_PARTS_PER_ENTITY)

    def add(pid: str, parent: str | None, shape, pos, size, rot=(0.0, 0.0, 0.0)) -> bool:
        if pid in by_id or len(parts) >= cap:
            return False
        if parent is not None and parent not in by_id:
            return False
        sx, sy, sz = _clamp_vec3(size, 0.004, 500.0)
        px, py, pz = _clamp_vec3(pos, -500.0, 500.0)
        rx, ry, rz = (round(float(v), 6) for v in rot)
        part = {
            "id": pid,
            "parent_id": parent,
            "shape": shape,
            "position": [px, py, pz],
            "rotation": [rx, ry, rz],
            "size": [sx, sy, sz],
        }
        parts.append(part)
        by_id[pid] = part
        return True

    return parts, by_id, add


def _near_entity_footprint(entity: dict, neighbor: dict, pad: float = 1.2) -> bool:
    ex, ey, ez = (float(v) for v in entity.get("position", (0.0, 0.0, 0.0)))
    ew, eh, ed = (float(v) for v in entity.get("size", (1.0, 1.0, 1.0)))
    nx, ny, nz = (float(v) for v in neighbor.get("position", (0.0, 0.0, 0.0)))
    nw, nh, nd = (float(v) for v in neighbor.get("size", (0.5, 0.5, 0.5)))
    if ny > ey + eh + 0.5 or ny + nh < ey - 0.5:
        return False
    yaw = float(entity.get("yaw", 0.0))
    cs, sn = math.cos(yaw), math.sin(yaw)
    dx, dz = nx - ex, nz - ez
    lx = cs * dx - sn * dz
    lz = sn * dx + cs * dz
    nr = max(nw, nd) * 0.5
    return abs(lx) <= ew * 0.5 + nr + pad and abs(lz) <= ed * 0.5 + nr + pad


def _doorway_clearances(entity: dict, connections: Iterable[dict], neighbors: Iterable[dict]):
    """Compute local XZ boxes of doorways/passages/openings touching this entity so additions stay clear."""
    ex, _, ez = entity.get("position", [0.0, 0.0, 0.0])
    yaw = float(entity.get("yaw", 0.0))
    cs, sn = math.cos(yaw), math.sin(yaw)
    zones = []
    neighbor_list = [n for n in neighbors if isinstance(n, dict) and "id" in n]
    by_id = {n["id"]: n for n in neighbor_list}
    for conn in connections:
        if conn.get("kind") != "passage":
            continue
        aid = conn.get("anchor_entity_id")
        anchor = by_id.get(aid) if aid else None
        pos = anchor["position"] if anchor else conn.get("position")
        if not pos:
            continue
        dx, dz = pos[0] - ex, pos[2] - ez
        lx = cs * dx - sn * dz
        lz = sn * dx + cs * dz
        aw, ah, ad = anchor["size"] if anchor else (1.1, 2.2, 0.6)
        zones.append((lx, lz, max(aw, ad) * 0.65 + 0.25, ah + 0.15))
    for n in neighbor_list:
        if n["id"] == entity.get("id"):
            continue
        if classify_structure(n) not in ("door", "window"):
            continue
        if not _near_entity_footprint(entity, n, pad=1.2):
            continue
        pos = n.get("position")
        if not pos:
            continue
        dx, dz = pos[0] - ex, pos[2] - ez
        lx = cs * dx - sn * dz
        lz = sn * dx + cs * dz
        aw, ah, ad = n.get("size") or (1.0, 2.0, 0.4)
        zones.append((lx, lz, max(aw, ad) * 0.65 + 0.25, ah + 0.15))
    return zones


def _in_clearance(lx: float, lz: float, clearances) -> bool:
    return any(abs(lx - cx) < r and abs(lz - cz) < r for cx, cz, r, _ in clearances)


def _build_building(entity: dict, stype: str, gran: str, *, scene=None, connections=(), neighbors=()):
    w, h, d = (max(0.8, float(v)) for v in entity.get("size", [4.0, 3.0, 4.0]))
    budget = structural_part_budget(gran)
    parts, by_id, add = _make_builder(entity, budget)
    clearances = _doorway_clearances(entity, connections, neighbors)
    has_porch = bool(entity.get("has_porch")) or any(
        re.search(r"porch|veranda|portico|stoop|balcony", k, re.I) for k in by_id
    )
    has_steps = has_porch or bool(entity.get("has_steps")) or any("step" in k.lower() for k in by_id)
    has_neighbor_openings = any(
        isinstance(n, dict)
        and n.get("id") != entity.get("id")
        and (
            classify_structure(n) in ("window", "door")
            or bool(re.search(r"(?:^|_)(?:window|door)(?:_|\d|$)", n.get("id", ""), re.I))
        )
        and _near_entity_footprint(entity, n, pad=1.2)
        for n in neighbors
    )

    has_shell = any(k == "floor" or k == "ceiling" or k.startswith(("wall_", "outer_pillar_")) for k in by_id) or stype == "arcade"
    along_x = w >= d
    ratio = min(w, d) / max(w, d)
    use_hip = stype in ("pavilion", "tower") or (0.85 <= ratio <= 1.0 and stype not in ("timber_building",))
    t_wall = min(0.14, 0.045 * min(w, h, d))

    if has_shell:
        top_part = by_id.get("eaves") or by_id.get("ceiling")
        if top_part:
            roof_base_y = top_part["position"][1] + top_part["size"][1] / 2
        else:
            roof_base_y = h + t_wall
        body_h = roof_base_y
        roof_h = max(0.45, min(2.4, 0.36 * min(w, d)))
    else:
        plinth_h = min(0.24, 0.08 * h)
        ey = float(entity.get("position", (0.0, 0.0, 0.0))[1])
        opening_tops = [
            float(n["position"][1]) - ey + float((n.get("size") or (0.0, 0.0, 0.0))[1])
            for n in neighbors
            if isinstance(n, dict)
            and n.get("id") != entity.get("id")
            and (
                classify_structure(n) in ("window", "door")
                or bool(re.search(r"(?:^|_)(?:window|door)(?:_|\d|$)", n.get("id", ""), re.I))
            )
            and _near_entity_footprint(entity, n, pad=1.2)
            and n.get("position")
        ]
        valid_tops = [t for t in opening_tops if 0.2 < t <= h - 0.30]
        min_wall_h = max(valid_tops) + 0.12 if valid_tops else 0.0
        body_h = max(0.6, min(h - 0.45, max(h * (0.68 if h < 4.5 else 0.76), min_wall_h)))
        roof_base_y = body_h
        roof_h = max(0.45, h - body_h)
        add("sg_plinth", None, "box", (0.0, plinth_h / 2, 0.0), (w * 1.04, plinth_h, d * 1.04))
        if "body" not in by_id:
            add("sg_mass", None, "box", (0.0, plinth_h + (body_h - plinth_h) / 2, 0.0), (w, body_h - plinth_h, d))

    # Eaves & pitched roof
    eave_t = max(0.06, min(0.14, 0.04 * min(w, d)))
    overhang = min(0.45, 0.10 * min(w, d))
    add("sg_eaves", None, "box", (0.0, roof_base_y + eave_t / 2, 0.0), (w + overhang, eave_t, d + overhang))
    roof_shape = "hip" if use_hip else "gable"
    roof_y = roof_base_y + eave_t + roof_h / 2
    if roof_shape == "gable" and along_x:
        add("sg_roof", None, "gable", (0.0, roof_y, 0.0), (d + overhang * 1.1, roof_h, w + overhang * 1.1), (0.0, math.pi / 2, 0.0))
    else:
        add("sg_roof", None, roof_shape, (0.0, roof_y, 0.0), (w + overhang * 1.1, roof_h, d + overhang * 1.1))

    # Ridge cap & gable fascia
    ridge_len = (w if along_x else d) * (0.42 if use_hip else 1.02)
    ridge_size = (ridge_len, 0.06, 0.14) if along_x else (0.14, 0.06, ridge_len)
    add("sg_ridge_cap", None, "box", (0.0, roof_base_y + eave_t + roof_h + 0.03, 0.0), ridge_size)

    # Entry steps on open front exterior (omit on open colonnade arcades)
    front_axis = 2 if along_x else 0
    front_offset = (d if front_axis == 2 else w) / 2
    step_d = min(0.95, 0.25 * min(w, d))
    step_w = min(1.6, 0.35 * max(w, d))
    step_h = min(0.38, 0.15 * body_h)
    step_pos = [0.0, step_h / 2, 0.0]
    step_pos[front_axis] = front_offset + step_d / 2 + 0.06
    stair_axis = "z-" if front_axis == 2 else "x-"
    if has_steps and stype != "arcade" and not _in_clearance(step_pos[0], step_pos[2], clearances):
        add(
            "sg_entry_steps",
            None,
            {"stairs": {"axis": stair_axis, "steps": 3 if gran == "low" else 5}},
            step_pos,
            (step_w, step_h, step_d) if front_axis == 2 else (step_d, step_h, step_w),
        )

    for tag, sign in (("f", 1.0), ("b", -1.0)):
        if along_x:
            add(f"sg_gable_fascia_{tag}", None, "box", (sign * (w / 2 + overhang * 0.45), roof_base_y, 0.0), (0.06, eave_t * 1.3, d + overhang))
        else:
            add(f"sg_gable_fascia_{tag}", None, "box", (0.0, roof_base_y, sign * (d / 2 + overhang * 0.45)), (w + overhang, eave_t * 1.3, 0.06))

    if gran == "low":
        return parts

    # Medium: pilasters, story bands, eave fascias, porch, window bays
    col_t = max(0.10, min(0.24, 0.055 * min(w, d)))
    for sx, tx in ((-1.0, "l"), (1.0, "r")):
        for sz, tz in ((-1.0, "b"), (1.0, "f")):
            px = sx * (w / 2 + col_t * 0.35)
            pz = sz * (d / 2 + col_t * 0.35)
            if not _in_clearance(px, pz, clearances):
                add(f"sg_pilaster_{tz}{tx}", None, "box", (px, body_h / 2, pz), (col_t, body_h, col_t))

    stories = max(1, min(4, round(body_h / 2.8)))
    if stories >= 2:
        for s in range(1, stories):
            sy = s * body_h / stories
            add(f"sg_story_band_{s}", None, "box", (0.0, sy, 0.0), (w + 0.10, 0.10, d + 0.10))

    for idx, (px, pz, sx, sz) in enumerate((
        (0.0, d / 2 + overhang * 0.48, w + overhang, 0.05),
        (0.0, -(d / 2 + overhang * 0.48), w + overhang, 0.05),
        (w / 2 + overhang * 0.48, 0.0, 0.05, d + overhang),
        (-(w / 2 + overhang * 0.48), 0.0, 0.05, d + overhang),
    )):
        add(f"sg_eave_fascia_{idx}", None, "box", (px, roof_base_y - 0.02, pz), (sx, 0.10, sz))

    # Porch canopy & columns (only when evidenced, omit on open colonnade arcades)
    porch_d = min(1.3, 0.32 * min(w, d))
    porch_w = min(w * 0.56, max(1.8, step_w * 1.45)) if along_x else min(d * 0.56, max(1.8, step_w * 1.45))
    porch_y = min(body_h - 0.15, 2.55 if stories >= 2 else body_h * 0.86)
    porch_c = [0.0, 0.0, 0.0]
    porch_c[front_axis] = front_offset + porch_d / 2 + 0.04
    if has_porch and stype != "arcade" and not _in_clearance(porch_c[0], porch_c[2], clearances):
        p_size = (porch_w, 0.09, porch_d) if front_axis == 2 else (porch_d, 0.09, porch_w)
        add("sg_porch_deck", None, "box", (porch_c[0], step_h * 0.5, porch_c[2]), p_size)
        wedge_rot = (0.0, math.pi, 0.0) if front_axis == 2 else (0.0, -math.pi / 2, 0.0)
        wedge_sz = (porch_w, 0.32, porch_d + 0.12) if front_axis == 2 else (porch_w, 0.32, porch_d + 0.12)
        add("sg_porch_roof", None, "wedge", (porch_c[0], porch_y + 0.16, porch_c[2]), wedge_sz, wedge_rot)
        add("sg_porch_beam", None, "box", (porch_c[0], porch_y - 0.04, porch_c[2]), p_size)
        for sign, tag in ((-1.0, "l"), (1.0, "r")):
            col_p = list(porch_c)
            col_p[2 - front_axis] = sign * (porch_w / 2 - col_t * 0.6)
            col_p[front_axis] = front_offset + porch_d - col_t * 0.6
            col_p[1] = porch_y / 2
            add(f"sg_porch_col_{tag}", None, "box", col_p, (col_t * 0.72, porch_y, col_t * 0.72))

    # Window bays on main facade (omit when explicit door/window neighbors exist or on open colonnade arcades)
    bays = max(2, min(4, int((w if along_x else d) / 1.8)))
    if stype != "arcade" and not has_neighbor_openings:
        for s in range(stories):
            win_y = (s + 0.52) * (body_h / stories)
            win_h = min(1.05, 0.42 * (body_h / stories))
            win_w = min(0.85, 0.48 * ((w if along_x else d) / bays))
            for b in range(bays):
                u = ((b + 0.5) / bays - 0.5) * ((w if along_x else d) * 0.74)
                wx, wz = (u, front_offset + 0.04) if along_x else (front_offset + 0.04, u)
                if _in_clearance(wx, wz, clearances):
                    continue
                prefix = f"sg_win_{s}_{b}"
                f_size = (win_w, win_h, 0.06) if along_x else (0.06, win_h, win_w)
                s_size = (win_w + 0.12, 0.06, 0.11) if along_x else (0.11, 0.06, win_w + 0.12)
                add(f"{prefix}_frame", None, "box", (wx, win_y, wz), f_size)
                add(f"{prefix}_sill", None, "box", (wx, win_y - win_h / 2 - 0.03, wz), s_size)
                add(f"{prefix}_lintel", None, "box", (wx, win_y + win_h / 2 + 0.03, wz), s_size)

    if gran == "medium":
        return parts

    # High: rafters, window mullions/transoms/shutters, porch balustrade, upper balcony, stair rails, chimney
    n_rafters = max(4, min(10, int((w if along_x else d) / 0.75)))
    span_len = w if along_x else d
    cross_len = d if along_x else w
    for i in range(n_rafters):
        u = ((i + 0.5) / n_rafters - 0.5) * span_len
        for sign, tag in ((-1.0, "l"), (1.0, "r")):
            rx = u if along_x else sign * (cross_len / 2 + overhang * 0.35)
            rz = sign * (cross_len / 2 + overhang * 0.35) if along_x else u
            r_sz = (0.06, 0.08, overhang * 0.9) if along_x else (overhang * 0.9, 0.08, 0.06)
            add(f"sg_rafter_{tag}_{i}", None, "box", (rx, roof_base_y - 0.04, rz), r_sz)

    for s in range(stories):
        win_y = (s + 0.52) * (body_h / stories)
        win_h = min(1.05, 0.42 * (body_h / stories))
        win_w = min(0.85, 0.48 * ((w if along_x else d) / bays))
        for b in range(bays):
            u = ((b + 0.5) / bays - 0.5) * ((w if along_x else d) * 0.74)
            wx, wz = (u, front_offset + 0.05) if along_x else (front_offset + 0.05, u)
            prefix = f"sg_win_{s}_{b}"
            if f"{prefix}_frame" not in by_id:
                continue
            add(f"{prefix}_mullion", None, "box", (wx, win_y, wz), (0.04, win_h, 0.08) if along_x else (0.08, win_h, 0.04))
            add(f"{prefix}_transom", None, "box", (wx, win_y, wz), (win_w, 0.04, 0.08) if along_x else (0.08, 0.04, win_w))
            for sh_s, sh_t in ((-1.0, "l"), (1.0, "r")):
                sw = win_w * 0.42
                sx = wx + (sh_s * (win_w / 2 + sw / 2 + 0.02) if along_x else 0.0)
                sz = wz + (0.0 if along_x else sh_s * (win_w / 2 + sw / 2 + 0.02))
                add(f"{prefix}_shutter_{sh_t}", None, "box", (sx, win_y, sz), (sw, win_h, 0.04) if along_x else (0.04, win_h, sw))

    if "sg_porch_deck" in by_id:
        rail_h = min(0.85, porch_y * 0.38)
        for sign, tag in ((-1.0, "l"), (1.0, "r")):
            rp = list(porch_c)
            rp[2 - front_axis] = sign * (porch_w / 2 - 0.06)
            rp[1] = step_h + rail_h
            r_sz = (0.06, 0.06, porch_d) if front_axis == 2 else (porch_d, 0.06, 0.06)
            add(f"sg_porch_rail_{tag}", None, "box", rp, r_sz)
            for k in range(3):
                bp = list(rp)
                bp[front_axis] = front_offset + 0.14 + k * (porch_d - 0.24) / 2
                bp[1] = step_h + rail_h / 2
                add(f"sg_porch_baluster_{tag}_{k}", None, "box", bp, (0.045, rail_h, 0.045))

    if has_porch and stories >= 2 and stype != "arcade" and not _in_clearance(porch_c[0], porch_c[2], clearances):
        bal_y = body_h / stories
        bal_w = min(porch_w, (w if along_x else d) * 0.5)
        bal_d = min(0.95, 0.24 * min(w, d))
        bx, bz = (0.0, front_offset + bal_d / 2) if along_x else (front_offset + bal_d / 2, 0.0)
        add("sg_balcony_slab", None, "box", (bx, bal_y, bz), (bal_w, 0.10, bal_d) if along_x else (bal_d, 0.10, bal_w))
        add("sg_balcony_rail", None, "box", (bx if along_x else front_offset + bal_d - 0.04, bal_y + 0.85, front_offset + bal_d - 0.04 if along_x else bz), (bal_w, 0.06, 0.06) if along_x else (0.06, 0.06, bal_w))
        for k in range(3):
            u = (k / 2 - 0.5) * (bal_w - 0.12)
            px = u if along_x else front_offset + bal_d - 0.04
            pz = front_offset + bal_d - 0.04 if along_x else u
            add(f"sg_balcony_post_{k}", None, "box", (px, bal_y + 0.45, pz), (0.05, 0.85, 0.05))

    if "sg_entry_steps" in by_id:
        for sign, tag in ((-1.0, "l"), (1.0, "r")):
            cp = list(step_pos)
            cp[2 - front_axis] = sign * (step_w / 2 + 0.05)
            c_sz = (0.07, step_h, step_d) if front_axis == 2 else (step_d, step_h, 0.07)
            add(f"sg_stair_cheek_{tag}", None, "box", cp, c_sz)
            add(f"sg_stair_rail_{tag}", None, "box", (cp[0], step_h + 0.45, cp[2]), (0.05, 0.05, step_d) if front_axis == 2 else (step_d, 0.05, 0.05))

    chim_x = (w * 0.26) if along_x else (w * 0.18)
    chim_z = -(d * 0.18) if along_x else (d * 0.26)
    chim_h = roof_h * 0.95 + 0.35
    add("sg_chimney_shaft", None, "box", (chim_x, roof_base_y + chim_h / 2, chim_z), (0.42, chim_h, 0.42))
    add("sg_chimney_cap", None, "box", (chim_x, roof_base_y + chim_h + 0.05, chim_z), (0.52, 0.10, 0.52))
    return parts


def _bridge_omits_railings(entity: dict, stype: str, gran: str, scene: dict | None, shots: Iterable[dict]) -> bool:
    if stype in ("slab_bridge", "railing_free_bridge", "open_bridge") or entity.get("railings") is False:
        return True
    if entity.get("railings") is True:
        return False
    by_id = {p["id"].casefold() for p in entity.get("parts", ())}
    if any(k.startswith(("railing_", "sg_railing_", "sg_rail_", "sg_baluster_")) for k in by_id):
        return False
    sid = entity.get("scene_id")
    shot_texts = [
        s.get("description", "")
        for s in shots
        if isinstance(s, dict) and (not sid or s.get("scene_id") == sid)
    ]
    text = " ".join(
        str(v)
        for v in (
            entity.get("id", ""),
            entity.get("label", ""),
            (scene or {}).get("description", ""),
            *shot_texts,
        )
        if v
    )
    if re.search(
        r"\b(?:no|without|railing[- ]?free|unrailed|parapet[- ]?free|open[- ]?edge)\s+(?:side\s+)?(?:railings?|rails|parapets?|balustrades?)\b"
        r"|\brailing[- ]?free\b|\bunrailed\b|\bparapet[- ]?free\b|无护栏|没有护栏|无栏杆|没有栏杆|无扶手",
        text,
        re.I,
    ):
        return True
    if re.search(r"\b(?:railing|balustrade|parapet|handrail)s?\b|栏杆|护栏|扶手", text, re.I):
        return False
    w, h, d = (max(0.8, float(v)) for v in entity.get("size", [8.0, 2.0, 2.6]))
    if any("slab" in k for k in by_id):
        return True
    if re.search(r"\bslab\b|石板", text, re.I) and h <= 1.2:
        return True
    if h <= 0.90 and min(w, d) <= 1.8:
        return True
    return False


def _build_bridge(entity: dict, stype: str, gran: str, *, scene=None, shots=()):
    w, h, d = (max(0.8, float(v)) for v in entity.get("size", [8.0, 2.0, 2.6]))
    budget = structural_part_budget(gran)
    parts, by_id, add = _make_builder(entity, budget)
    omit_railings = _bridge_omits_railings(entity, stype, gran, scene, shots)

    along_x = w >= d
    span_len = max(w, d)
    deck_w = min(w, d)

    def vec_axis(along: float, y: float, across: float):
        return (along, y, across) if along_x else (across, y, along)

    def sz_axis(along: float, y: float, across: float):
        return (along, y, across) if along_x else (across, y, along)

    authored_deck = by_id.get("deck")
    if authored_deck:
        deck_y = authored_deck["position"][1]
        deck_t = authored_deck["size"][1]
        deck_len = authored_deck["size"][0 if along_x else 2]
        deck_breadth = authored_deck["size"][2 if along_x else 0]
    else:
        deck_t = max(0.14, min(0.32, 0.14 * h))
        deck_y = max(0.45, 0.58 * h)
        deck_len = span_len * 0.72
        deck_breadth = deck_w * 0.92
        add("sg_deck", None, "box", (0.0, deck_y, 0.0), sz_axis(deck_len, deck_t, deck_breadth))

    deck_bottom = deck_y - deck_t / 2
    deck_top = deck_y + deck_t / 2
    pier_span = deck_len * 0.32
    pier_t = max(0.28, min(0.75, 0.09 * span_len))
    pier_h = max(0.35, deck_bottom)

    has_piers = any(k.startswith("pier_") for k in by_id)
    if not has_piers:
        for sign, tag in ((-1.0, "l"), (1.0, "r")):
            add(f"sg_pier_{tag}", None, "box", vec_axis(sign * pier_span, pier_h / 2, 0.0), sz_axis(pier_t, pier_h, deck_breadth * 1.04))

    arch_h = max(0.35, deck_bottom - 0.04)
    arch_span = max(0.8, 2 * pier_span - pier_t * 0.6)
    arch_axis = "x" if along_x else "z"
    if stype in ("beam_bridge", "truss_bridge"):
        add("sg_girder", None, "box", (0.0, deck_bottom - 0.14, 0.0), sz_axis(deck_len * 0.96, 0.24, deck_breadth * 0.88))
    elif "arch" not in by_id:
        add("sg_arch", None, "arch", (0.0, arch_h / 2, 0.0), sz_axis(arch_span, arch_h, deck_breadth * 0.94))

    if not omit_railings and not any(k.startswith("railing_") for k in by_id):
        rail_h = max(0.55, min(1.05, 0.45 * h))
        for sign, tag in ((-1.0, "l"), (1.0, "r")):
            add(f"sg_railing_{tag}", None, "box", vec_axis(0.0, deck_top + rail_h / 2, sign * (deck_breadth / 2 - 0.06)), sz_axis(deck_len, rail_h, 0.08))

    if not any(k.startswith("ramp_") for k in by_id):
        ramp_len = max(0.6, (span_len - deck_len) / 2 + 0.2)
        for sign, tag in ((-1.0, "l"), (1.0, "r")):
            # Wedge rises along +Z from -0.5 to +0.5; rotate so high side (+Z) meets deck end
            if along_x:
                rot = (0.0, math.pi / 2 if sign < 0 else -math.pi / 2, 0.0)
                r_size = (deck_breadth * 0.92, deck_top, ramp_len)
            else:
                rot = (0.0, 0.0 if sign < 0 else math.pi, 0.0)
                r_size = (deck_breadth * 0.92, deck_top, ramp_len)
            cx = sign * (deck_len / 2 + ramp_len / 2)
            add(f"sg_ramp_{tag}", None, "wedge", vec_axis(cx, deck_top / 2, 0.0), r_size, rot)

    if gran == "low":
        return parts

    # Medium: pier footings/caps, abutments, arch rib, spandrels, curbs, rail posts & rails, truss chords
    for sign, tag in ((-1.0, "l"), (1.0, "r")):
        add(f"sg_pier_foot_{tag}", None, "box", vec_axis(sign * pier_span, 0.12, 0.0), sz_axis(pier_t * 1.45, 0.24, deck_breadth * 1.14))
        add(f"sg_pier_cap_{tag}", None, "box", vec_axis(sign * pier_span, max(0.24, deck_bottom - 0.08), 0.0), sz_axis(pier_t * 1.30, 0.16, deck_breadth * 1.10))
        add(f"sg_abutment_{tag}", None, "box", vec_axis(sign * (deck_len / 2 - pier_t * 0.4), pier_h / 2, 0.0), sz_axis(pier_t * 1.1, pier_h, deck_breadth * 1.08))
        if not omit_railings:
            add(f"sg_curb_{tag}", None, "box", vec_axis(0.0, deck_top + 0.07, sign * (deck_breadth / 2 - 0.11)), sz_axis(deck_len, 0.14, 0.16))

    if stype not in ("beam_bridge", "truss_bridge"):
        rib_spec = {"arch_span": {"axis": arch_axis, "rise": 0.45, "thickness": 0.16, "segments": 12 if gran == "medium" else 18}}
        add("sg_arch_rib", None, rib_spec, (0.0, arch_h * 0.48, 0.0), sz_axis(arch_span * 0.98, arch_h * 0.96, deck_breadth * 0.98))
        for sign, tag in ((-1.0, "l"), (1.0, "r")):
            add(f"sg_spandrel_{tag}", None, "box", vec_axis(sign * arch_span * 0.32, deck_bottom - 0.12, 0.0), sz_axis(arch_span * 0.26, 0.22, deck_breadth * 0.90))

    rail_h = max(0.65, min(1.05, 0.45 * h))
    if not omit_railings:
        for sign, tag in ((-1.0, "l"), (1.0, "r")):
            across_pos = sign * (deck_breadth / 2 - 0.06)
            add(f"sg_rail_top_{tag}", None, "box", vec_axis(0.0, deck_top + rail_h, across_pos), sz_axis(deck_len, 0.07, 0.10))
            add(f"sg_rail_mid_{tag}", None, "box", vec_axis(0.0, deck_top + rail_h * 0.5, across_pos), sz_axis(deck_len, 0.05, 0.07))
            for k in range(6):
                u = (k / 5 - 0.5) * (deck_len - 0.24)
                add(f"sg_rail_post_{tag}_{k}", None, "box", vec_axis(u, deck_top + rail_h / 2, across_pos), (0.09, rail_h, 0.09))

    ramp_len = max(0.6, (span_len - deck_len) / 2 + 0.2)
    if not omit_railings:
        for end_s, end_t in ((-1.0, "l"), (1.0, "r")):
            for side_s, side_t in ((-1.0, "0"), (1.0, "1")):
                cx = end_s * (deck_len / 2 + ramp_len / 2)
                cz = side_s * (deck_breadth / 2 - 0.08)
                if along_x:
                    rot = (0.0, math.pi / 2 if end_s < 0 else -math.pi / 2, 0.0)
                else:
                    rot = (0.0, 0.0 if end_s < 0 else math.pi, 0.0)
                add(f"sg_ramp_curb_{end_t}_{side_t}", None, "wedge", vec_axis(cx, (deck_top + 0.18) / 2, cz), (0.12, deck_top + 0.18, ramp_len), rot)

    if stype in ("truss_bridge", "footbridge"):
        truss_h = max(0.95, min(1.8, 0.7 * h))
        for sign, tag in ((-1.0, "l"), (1.0, "r")):
            across_pos = sign * (deck_breadth / 2 - 0.06)
            add(f"sg_truss_top_{tag}", None, "box", vec_axis(0.0, deck_top + truss_h, across_pos), sz_axis(deck_len * 0.92, 0.10, 0.10))
            bays = 4
            bay_len = (deck_len * 0.90) / bays
            diag_len = math.hypot(bay_len, truss_h)
            ang = math.atan2(bay_len, truss_h)
            for k in range(bays):
                u = ((k + 0.5) / bays - 0.5) * (deck_len * 0.90)
                s_dir = 1.0 if k % 2 == 0 else -1.0
                rot = (0.0, 0.0, s_dir * ang) if along_x else (s_dir * ang, 0.0, 0.0)
                add(f"sg_truss_diag_{tag}_{k}", None, "box", vec_axis(u, deck_top + truss_h / 2, across_pos), (0.07, diag_len, 0.07), rot)

    if gran == "medium":
        return parts

    # High: voussoirs + keystone, dense balusters, newels + caps, wingwalls, crossbeams
    if stype not in ("beam_bridge", "truss_bridge"):
        n_v = 11
        for k in range(n_v):
            phi = math.pi * (k + 0.5) / n_v
            u = -0.45 * arch_span * math.cos(phi)
            vy = arch_h * 0.85 * math.sin(phi) + 0.06
            tilt = (phi - math.pi / 2)
            rot = (0.0, 0.0, -tilt) if along_x else (tilt, 0.0, 0.0)
            name = "sg_keystone" if k == n_v // 2 else f"sg_voussoir_{k}"
            v_sz = sz_axis(arch_span * 0.09, 0.16 if k == n_v // 2 else 0.12, deck_breadth * 1.02)
            add(name, None, "box", vec_axis(u, vy, 0.0), v_sz, rot)

    if not omit_railings:
        for sign, tag in ((-1.0, "l"), (1.0, "r")):
            across_pos = sign * (deck_breadth / 2 - 0.06)
            for k in range(16):
                u = (k / 15 - 0.5) * (deck_len - 0.36)
                add(f"sg_baluster_{tag}_{k}", None, "box", vec_axis(u, deck_top + rail_h / 2, across_pos), (0.045, rail_h * 0.96, 0.045))
            for end_s, end_t in ((-1.0, "0"), (1.0, "1")):
                nu = end_s * (deck_len / 2 - 0.08)
                add(f"sg_newel_{tag}_{end_t}", None, "box", vec_axis(nu, deck_top + rail_h * 0.58, across_pos), (0.16, rail_h * 1.16, 0.16))
                add(f"sg_newel_cap_{tag}_{end_t}", None, "sphere", vec_axis(nu, deck_top + rail_h * 1.22, across_pos), (0.18, 0.14, 0.18))

    for end_s, end_t in ((-1.0, "l"), (1.0, "r")):
        for side_s, side_t in ((-1.0, "0"), (1.0, "1")):
            wx = end_s * (deck_len / 2 + ramp_len * 0.48)
            wz = side_s * (deck_breadth / 2 + 0.18)
            rot = (0.0, math.pi / 2 if end_s < 0 else -math.pi / 2, 0.0) if along_x else (0.0, 0.0 if end_s < 0 else math.pi, 0.0)
            add(f"sg_wingwall_{end_t}_{side_t}", None, "wedge", vec_axis(wx, deck_top * 0.45, wz), (0.16, deck_top * 0.9, ramp_len * 0.95), rot)

    for k in range(6):
        u = (k / 5 - 0.5) * (deck_len * 0.85)
        add(f"sg_crossbeam_{k}", None, "box", vec_axis(u, deck_bottom - 0.08, 0.0), sz_axis(0.14, 0.16, deck_breadth * 0.98))

    if stype in ("truss_bridge", "footbridge"):
        truss_h = max(0.95, min(1.8, 0.7 * h))
        for end_s, end_t in ((-1.0, "0"), (1.0, "1")):
            u = end_s * (deck_len * 0.44)
            add(f"sg_truss_portal_{end_t}", None, "box", vec_axis(u, deck_top + truss_h, 0.0), sz_axis(0.12, 0.12, deck_breadth * 0.96))
        for sign, tag in ((-1.0, "l"), (1.0, "r")):
            across_pos = sign * (deck_breadth / 2 - 0.06)
            for k in range(5):
                u = (k / 4 - 0.5) * (deck_len * 0.90)
                add(f"sg_truss_vert_{tag}_{k}", None, "box", vec_axis(u, deck_top + truss_h / 2, across_pos), (0.08, truss_h, 0.08))
    return parts


def _build_room_enclosure(entity: dict, gran: str, *, connections=(), neighbors=()):
    w, h, d = (max(0.8, float(v)) for v in entity.get("size", [4.0, 2.8, 4.0]))
    budget = structural_part_budget(gran)
    parts, by_id, add = _make_builder(entity, budget)
    clearances = _doorway_clearances(entity, connections, neighbors)
    has_porch = bool(entity.get("has_porch")) or any(
        re.search(r"porch|veranda|portico|stoop|balcony", k, re.I) for k in by_id
    )
    has_steps = has_porch or bool(entity.get("has_steps")) or any("step" in k.lower() for k in by_id)
    has_neighbor_openings = any(
        isinstance(n, dict)
        and n.get("id") != entity.get("id")
        and classify_structure(n) in ("window", "door")
        and _near_entity_footprint(entity, n, pad=1.2)
        for n in neighbors
    )
    t_wall = min(0.12, 0.04 * min(w, h, d))
    base_y = 0.0

    if gran == "low":
        if len(parts) < 4:
            for idx, (sx, sz) in enumerate(((-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0))):
                px, pz = sx * (w / 2 + 0.05), sz * (d / 2 + 0.05)
                if not _in_clearance(px, pz, clearances):
                    add(f"sg_ext_corner_{idx}", None, "box", (px, h / 2, pz), (0.10, h, 0.10))
        return parts

    # Corner pilasters placed slightly outside room interior corners
    for idx, (sx, sz) in enumerate(((-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0))):
        px, pz = sx * (w / 2 + t_wall * 0.45), sz * (d / 2 + t_wall * 0.45)
        if not _in_clearance(px, pz, clearances):
            add(f"sg_corner_pilaster_{idx}", None, "box", (px, h / 2, pz), (0.12, h, 0.12))

    # Ceiling beams (near ceiling top, never blocking doorways)
    n_beams = 3 if gran == "medium" else 5
    beam_h = min(0.14, 0.05 * h)
    for k in range(n_beams):
        u = ((k + 0.5) / n_beams - 0.5) * (d if w < d else w)
        if w >= d:
            add(f"sg_ceiling_beam_{k}", None, "box", (u, h - beam_h / 2, 0.0), (0.12, beam_h, d * 0.96))
        else:
            add(f"sg_ceiling_beam_{k}", None, "box", (0.0, h - beam_h / 2, u), (w * 0.96, beam_h, 0.12))

    # Exterior cornice & plinth bands on perimeter (safe from interior doorway rays)
    for idx, (px, pz, sx, sz) in enumerate((
        (0.0, d / 2 + t_wall + 0.03, w + t_wall * 2, 0.05),
        (0.0, -(d / 2 + t_wall + 0.03), w + t_wall * 2, 0.05),
        (w / 2 + t_wall + 0.03, 0.0, 0.05, d + t_wall * 2),
        (-(w / 2 + t_wall + 0.03), 0.0, 0.05, d + t_wall * 2),
    )):
        if not _in_clearance(px, pz, clearances):
            add(f"sg_baseboard_{idx}", None, "box", (px, base_y + 0.06, pz), (sx, 0.12, sz))
            add(f"sg_cornice_{idx}", None, "box", (px, h - 0.06, pz), (sx, 0.12, sz))

    if gran == "medium":
        return parts

    # High: wall pilasters on clear exterior spans & ceiling joists
    for idx, (px, pz, sx, sz) in enumerate((
        (0.0, d / 2 + t_wall + 0.03, w + t_wall * 2, 0.04),
        (0.0, -(d / 2 + t_wall + 0.03), w + t_wall * 2, 0.04),
        (w / 2 + t_wall + 0.03, 0.0, 0.04, d + t_wall * 2),
        (-(w / 2 + t_wall + 0.03), 0.0, 0.04, d + t_wall * 2),
    )):
        if not _in_clearance(px, pz, clearances):
            add(f"sg_chair_rail_{idx}", None, "box", (px, min(1.0, 0.36 * h), pz), (sx, 0.06, sz))

    for k in range(6):
        u = ((k + 0.5) / 6 - 0.5) * (d if w >= d else w)
        if w >= d:
            add(f"sg_ceiling_joist_{k}", None, "box", (0.0, h - 0.04, u), (w * 0.96, 0.07, 0.07))
        else:
            add(f"sg_ceiling_joist_{k}", None, "box", (u, h - 0.04, 0.0), (0.07, 0.07, d * 0.96))

    for idx, (sx, sz) in enumerate(((-0.25, -1.0), (0.25, -1.0), (-0.25, 1.0), (0.25, 1.0))):
        px, pz = sx * w, sz * (d / 2 + t_wall * 0.55)
        if not _in_clearance(px, pz, clearances):
            add(f"sg_wall_pilaster_{idx}", None, "box", (px, h / 2, pz), (0.09, h, 0.08))
    return parts


def _build_vehicle_noncar(entity: dict, stype: str, gran: str):
    w, h, d = (max(0.3, float(v)) for v in entity.get("size", [2.0, 2.2, 5.0]))
    budget = structural_part_budget(gran)
    parts, by_id, add = _make_builder(entity, budget)
    along_x = w > d
    breadth = min(w, d)
    length = max(w, d)

    def va(across: float, y: float, along: float):
        return (along, y, across) if along_x else (across, y, along)

    def sa(across: float, y: float, along: float):
        return (along, y, across) if along_x else (across, y, along)

    if stype in ("truck", "van"):
        wheel_r = min(0.22 * h, 0.09 * length)
        wheel_t = max(0.12, 0.12 * breadth)
        chassis_y = wheel_r * 1.15
        if stype == "truck":
            cab_len = length * 0.30
            cab_z = length * 0.34
            cargo_len = length * 0.64
            cargo_z = -length * 0.16
            add("cab_body", None, "box", va(0.0, chassis_y + 0.34 * h, cab_z), sa(breadth * 0.92, 0.64 * h, cab_len))
            wind_rot = (0.0, -math.pi / 2 if along_x else math.pi, 0.0)
            add("cab_windshield", None, "wedge", va(0.0, chassis_y + 0.58 * h, cab_z + cab_len * 0.36), (breadth * 0.86, 0.28 * h, cab_len * 0.28), wind_rot)
            add("cargo_box", None, "box", va(0.0, chassis_y + 0.44 * h, cargo_z), sa(breadth, 0.78 * h, cargo_len))
        else:
            add("cab_body", None, "box", va(0.0, chassis_y + 0.38 * h, 0.0), sa(breadth * 0.96, 0.76 * h, length * 0.94))
            wind_rot = (0.0, -math.pi / 2 if along_x else math.pi, 0.0)
            add("cab_windshield", None, "wedge", va(0.0, chassis_y + 0.58 * h, length * 0.40), (breadth * 0.90, 0.30 * h, length * 0.16), wind_rot)
        wheel_rot = (math.pi / 2, 0.0, 0.0) if along_x else (0.0, 0.0, math.pi / 2)
        for sx, st in ((-1.0, "left"), (1.0, "right")):
            for sz, et in ((-1.0, "rear"), (1.0, "front")):
                add(f"wheel_{st}_{et}", None, "cylinder", va(sx * breadth * 0.44, wheel_r, sz * length * 0.32), (wheel_r * 2, wheel_t, wheel_r * 2), wheel_rot)
        if gran == "low":
            return parts
        for sx, st in ((-1.0, "l"), (1.0, "r")):
            add(f"chassis_rail_{st}", None, "box", va(sx * breadth * 0.32, chassis_y, 0.0), sa(0.10 * breadth, 0.10 * h, length * 0.92))
        add("cab_bumper", None, "box", va(0.0, chassis_y + 0.05 * h, length * 0.49), sa(breadth * 0.94, 0.12 * h, 0.10))
        add("cab_grille", None, "box", va(0.0, chassis_y + 0.24 * h, length * 0.49), sa(breadth * 0.66, 0.22 * h, 0.06))
        for sx, st in ((-1.0, "left"), (1.0, "right")):
            for sz, et in ((-1.0, "rear"), (1.0, "front")):
                hub_y = (sx if along_x else -sx) * wheel_t * 0.52
                add(f"wheel_{st}_{et}_hub", f"wheel_{st}_{et}", "cylinder", (0.0, hub_y, 0.0), (wheel_r * 0.65, wheel_t * 0.2, wheel_r * 0.65))
        if gran == "medium":
            return parts
        for sx, st in ((-1.0, "l"), (1.0, "r")):
            add(f"cab_mirror_{st}", None, "box", va(sx * breadth * 0.54, chassis_y + 0.55 * h, length * 0.34), sa(0.08, 0.16, 0.10))
            add(f"cab_step_{st}", None, "box", va(sx * breadth * 0.48, chassis_y * 0.85, length * 0.30), sa(0.12, 0.06, 0.34))
            add(f"side_rail_{st}", None, "box", va(sx * breadth * 0.50, chassis_y + 0.12 * h, -length * 0.16), sa(0.05, 0.08, length * 0.58))
        for k in range(3):
            add(f"grille_slat_{k}", None, "box", va(0.0, chassis_y + (0.18 + k * 0.06) * h, length * 0.505), sa(breadth * 0.60, 0.025, 0.03))
        return parts

    if stype in ("boat", "ferry"):
        axis = "x+" if along_x else "z+"
        hull_loft = {
            "axis": axis,
            "loft": [
                [-0.50, -0.35, 0.05, 0.35, 0.26, 0.36, 0.34],
                [-0.25, -0.48, 0.02, 0.42, 0.38, 0.49, 0.47],
                [0.15, -0.50, 0.02, 0.44, 0.39, 0.50, 0.48],
                [0.42, -0.40, 0.10, 0.48, 0.22, 0.34, 0.30],
                [0.50, -0.10, 0.22, 0.50, 0.04, 0.08, 0.06],
            ],
        }
        hull_h = h * 0.48
        add("hull", None, hull_loft, (0.0, hull_h / 2, 0.0), sa(breadth, hull_h, length))
        add("keel", None, "box", va(0.0, 0.04 * h, 0.0), sa(0.08 * breadth, 0.08 * h, length * 0.88))
        add("deck_main", None, "box", va(0.0, hull_h * 0.94, -length * 0.02), sa(breadth * 0.84, 0.06 * h, length * 0.82))
        add("wheelhouse_body", None, "box", va(0.0, hull_h + 0.22 * h, -length * 0.06), sa(breadth * 0.56, 0.40 * h, length * 0.32))
        add("wheelhouse_roof", None, "box", va(0.0, hull_h + 0.44 * h, -length * 0.06), sa(breadth * 0.62, 0.06 * h, length * 0.38))
        if gran == "low":
            return parts
        for sign, tag in ((-1.0, "l"), (1.0, "r")):
            add(f"gunwale_{tag}", None, "box", va(sign * breadth * 0.44, hull_h * 1.02, -length * 0.02), sa(0.08 * breadth, 0.10 * h, length * 0.78))
            add(f"rail_top_{tag}", None, "box", va(sign * breadth * 0.42, hull_h + 0.20 * h, -length * 0.02), sa(0.04, 0.04, length * 0.72))
            for k in range(5):
                u = (k / 4 - 0.5) * length * 0.70
                add(f"rail_post_{tag}_{k}", None, "box", va(sign * breadth * 0.42, hull_h + 0.10 * h, u), (0.04, 0.20 * h, 0.04))
        if gran == "medium":
            return parts
        for sign, tag in ((-1.0, "l"), (1.0, "r")):
            for k in range(3):
                add(f"wheelhouse_mullion_{tag}_{k}", None, "box", va(sign * breadth * 0.29, hull_h + 0.24 * h, -length * 0.16 + k * length * 0.10), (0.04, 0.30 * h, 0.04))
            add(f"bollard_{tag}_f", None, "cylinder", va(sign * breadth * 0.36, hull_h + 0.08 * h, length * 0.34), (0.09, 0.16, 0.09))
            add(f"bollard_{tag}_b", None, "cylinder", va(sign * breadth * 0.36, hull_h + 0.08 * h, -length * 0.36), (0.09, 0.16, 0.09))
        add("canopy_roof", None, "box", va(0.0, hull_h + 0.56 * h, -length * 0.06), sa(breadth * 0.44, 0.05 * h, length * 0.24))
        return parts

    if stype == "train":
        bogie_h = 0.18 * h
        body_h = 0.68 * h
        add("carriage_body", None, "box", va(0.0, bogie_h + body_h / 2, 0.0), sa(breadth * 0.96, body_h, length * 0.96))
        roof_rot = (0.0, math.pi / 2 if along_x else 0.0, 0.0)
        add("carriage_roof", None, "gable", va(0.0, bogie_h + body_h + 0.07 * h, 0.0), (breadth * 0.92, 0.14 * h, length * 0.96), roof_rot)
        for tag, zpos in (("f", length * 0.34), ("r", -length * 0.34)):
            add(f"bogie_{tag}", None, "box", va(0.0, bogie_h * 0.55, zpos), sa(breadth * 0.80, bogie_h * 0.7, length * 0.20))
        wheel_rot = (math.pi / 2, 0.0, 0.0) if along_x else (0.0, 0.0, math.pi / 2)
        wr = min(0.14 * h, 0.06 * length)
        for idx, zpos in enumerate((-length * 0.40, -length * 0.28, length * 0.28, length * 0.40)):
            for sx, st in ((-1.0, "l"), (1.0, "r")):
                add(f"wheel_{st}_{idx}", None, "cylinder", va(sx * breadth * 0.42, wr, zpos), (wr * 2, 0.10, wr * 2), wheel_rot)
        if gran == "low":
            return parts
        add("clerestory", None, "box", va(0.0, bogie_h + body_h + 0.16 * h, 0.0), sa(breadth * 0.48, 0.09 * h, length * 0.78))
        for k in range(5):
            u = (k / 4 - 0.5) * length * 0.76
            for sx, st in ((-1.0, "l"), (1.0, "r")):
                add(f"window_frame_{st}_{k}", None, "box", va(sx * breadth * 0.49, bogie_h + body_h * 0.56, u), sa(0.04, body_h * 0.32, length * 0.10))
        if gran == "medium":
            return parts
        for tag, zpos in (("f", length * 0.51), ("r", -length * 0.51)):
            add(f"coupler_{tag}", None, "box", va(0.0, bogie_h * 0.7, zpos), sa(0.18, 0.14, 0.18))
        add("underframe_tank", None, "cylinder", va(0.0, bogie_h * 0.5, 0.0), (0.35 * breadth, length * 0.28, 0.35 * breadth), (0.0, 0.0, math.pi / 2) if along_x else (math.pi / 2, 0.0, 0.0))
        return parts

    # Cart / wagon
    wr = min(0.42 * h, 0.18 * length)
    bed_y = wr * 1.05
    add("bed", None, "box", va(0.0, bed_y, 0.0), sa(breadth * 0.86, 0.12 * h, length * 0.74))
    add("axle_0", None, "cylinder", va(0.0, wr, 0.0), (0.07, breadth * 0.96, 0.07), (0.0, 0.0, math.pi / 2) if not along_x else (math.pi / 2, 0.0, 0.0))
    wheel_rot = (math.pi / 2, 0.0, 0.0) if along_x else (0.0, 0.0, math.pi / 2)
    for sx, st in ((-1.0, "l"), (1.0, "r")):
        add(f"wheel_{st}", None, "cylinder", va(sx * breadth * 0.48, wr, 0.0), (wr * 2, 0.08, wr * 2), wheel_rot)
    if gran == "low":
        return parts
    for sx, st in ((-1.0, "l"), (1.0, "r")):
        add(f"side_rail_{st}", None, "box", va(sx * breadth * 0.41, bed_y + 0.18 * h, 0.0), sa(0.06, 0.28 * h, length * 0.72))
        add(f"shaft_{st}", None, "box", va(sx * breadth * 0.30, bed_y, length * 0.54), sa(0.06, 0.06, length * 0.38))
    if gran == "medium":
        return parts
    for k in range(5):
        u = (k / 4 - 0.5) * breadth * 0.76
        add(f"bed_plank_{k}", None, "box", va(u, bed_y + 0.07 * h, 0.0), sa(breadth * 0.14, 0.03, length * 0.72))
    for sx, st in ((-1.0, "l"), (1.0, "r")):
        for i in range(6):
            theta = i * math.pi / 3
            add(f"wheel_{st}_spoke_{i}", f"wheel_{st}", "box", (0.24 * wr * math.sin(theta), 0.0, 0.24 * wr * math.cos(theta)), (0.03, 0.06, wr * 0.85), (0.0, theta, 0.0))
    return parts


def _build_terrain(entity: dict, stype: str, gran: str, *, shots=()):
    w, h, d = (max(1.0, float(v)) for v in entity.get("size", [10.0, 1.0, 10.0]))
    budget = structural_part_budget(gran)
    parts, by_id, add = _make_builder(entity, budget)
    t_floor = min(0.14, max(0.06, 0.05 * h))
    if "floor" not in by_id:
        add("floor", None, "box", (0.0, -t_floor / 2, 0.0), (w, t_floor, d))
    floor_top = by_id["floor"]["position"][1] + by_id["floor"]["size"][1] / 2
    floor_parent = "floor"

    if stype == "canal_bank":
        water_w = w * 0.36
        bank_w = (w - water_w) / 2
        add("terrain_water", floor_parent, "box", (0.0, floor_top + 0.02, 0.0), (water_w, 0.04, d * 0.98))
        for sign, tag in ((-1.0, "l"), (1.0, "r")):
            rot = (0.0, -math.pi / 2 if sign > 0 else math.pi / 2, 0.0)
            add(f"terrain_bank_{tag}", floor_parent, "wedge", (sign * (water_w / 2 + bank_w / 2), floor_top + 0.35, 0.0), (d * 0.96, 0.70, bank_w), rot)
            add(f"terrain_coping_{tag}", floor_parent, "box", (sign * (water_w / 2 + 0.16), floor_top + 0.16, 0.0), (0.32, 0.28, d * 0.96))
        if gran == "low":
            return parts
        for sign, tag in ((-1.0, "l"), (1.0, "r")):
            for k in range(3):
                z = (k / 2 - 0.5) * d * 0.72
                add(f"terrain_bollard_{tag}_{k}", floor_parent, "cylinder", (sign * (water_w / 2 + 0.35), floor_top + 0.42, z), (0.16, 0.48, 0.16))
                add(f"terrain_stone_{tag}_{k}", floor_parent, "sphere", (sign * (water_w / 2 + bank_w * 0.65), floor_top + 0.38, z + 0.4), (0.6, 0.35, 0.5))
        if gran == "medium":
            return parts
        for sign, tag in ((-1.0, "l"), (1.0, "r")):
            for k in range(6):
                z = (k / 5 - 0.5) * d * 0.82
                add(f"terrain_post_{tag}_{k}", floor_parent, "cylinder", (sign * (water_w / 2 + 0.55), floor_top + 0.55, z), (0.08, 0.75, 0.08))
                add(f"terrain_grass_{tag}_{k}", floor_parent, "cone", (sign * (water_w / 2 + bank_w * 0.8), floor_top + 0.52, z), (0.25, 0.35, 0.25))
        return parts

    if stype == "hillside":
        add("terrain_slope_0", floor_parent, "wedge", (0.0, floor_top + 0.45, -d * 0.22), (w * 0.92, 0.90, d * 0.48))
        add("terrain_slope_1", floor_parent, "wedge", (-w * 0.20, floor_top + 0.35, d * 0.15), (w * 0.48, 0.70, d * 0.50), (0.0, math.pi / 2, 0.0))
        add("terrain_knoll_0", floor_parent, "dome", (w * 0.22, floor_top + 0.30, -d * 0.18), (w * 0.36, 0.65, d * 0.34))
        if gran == "low":
            return parts
        for k in range(4):
            ang = k * math.pi / 2
            add(f"terrain_terrace_{k}", floor_parent, "wedge", (0.28 * w * math.cos(ang), floor_top + 0.32, 0.28 * d * math.sin(ang)), (w * 0.30, 0.55, d * 0.26), (0.0, ang, 0.0))
            add(f"terrain_stone_{k}", floor_parent, "sphere", (-0.30 * w + k * 0.18 * w, floor_top + 0.24, 0.24 * d), (0.75, 0.48, 0.65))
        if gran == "medium":
            return parts
        for k in range(12):
            u = ((k % 4) / 3 - 0.5) * w * 0.80
            v = ((k // 4) / 2 - 0.5) * d * 0.72
            add(f"terrain_grass_{k}", floor_parent, "cone", (u, floor_top + 0.28, v), (0.26, 0.38, 0.24))
            add(f"terrain_stone_{k + 4}", floor_parent, "sphere", (u + 0.25, floor_top + 0.18, v - 0.2), (0.55, 0.34, 0.48))
        return parts

    if stype == "road_terrain":
        along_x = w >= d
        length, breadth = (w, d) if along_x else (d, w)
        road_w = min(breadth * 0.52, max(2.8, breadth * 0.34))
        n_spans = 3 if gran == "low" else (8 if gran == "medium" else 14)
        span_len = (length - 0.2) / n_spans
        for j in range(n_spans):
            u = -length / 2 + 0.1 + (j + 0.5) * span_len
            px, pz = (u, 0.0) if along_x else (0.0, u)
            yaw = math.pi / 2 if along_x else 0.0
            add(f"terrain_road_{j:02d}", floor_parent, "box", (px, floor_top + 0.008, pz), (road_w, 0.016, span_len + 0.06), (0.0, yaw, 0.0))
            if gran in ("medium", "high"):
                for sign, tag in ((-1.0, "l"), (1.0, "r")):
                    vx, vz = (u, sign * (road_w / 2 + 0.26)) if along_x else (sign * (road_w / 2 + 0.26), u)
                    add(f"terrain_verge_{j:02d}_{tag}", floor_parent, "box", (vx, floor_top + 0.005, vz), (0.50, 0.010, span_len + 0.08), (0.0, yaw, 0.0))
                    if gran == "high":
                        rx, rz = (u, sign * road_w * 0.26) if along_x else (sign * road_w * 0.26, u)
                        add(f"terrain_rut_{j:02d}_{tag}", floor_parent, "box", (rx, floor_top + 0.012, rz), (0.24, 0.006, span_len + 0.05), (0.0, yaw, 0.0))
            if gran == "high" and j % 3 == 0:
                sx, sz = (u, road_w / 2 + 0.9) if along_x else (road_w / 2 + 0.9, u)
                add(f"terrain_stone_{j:02d}_0", floor_parent, "sphere", (sx, floor_top + 0.16, sz), (0.65, 0.34, 0.55))
                add(f"terrain_bank_{j:02d}", floor_parent, "dome", (sx, floor_top + 0.25, -sz if along_x else sz), (min(3.5, breadth * 0.24), 0.7, span_len * 1.4))
        return parts

    # General terrain / courtyard_terrain (never contains "wall" in part IDs!)
    if any(not k.startswith(("terrain_", "floor")) for k in by_id):
        return parts
    curb_h = min(0.22, 0.12 * h + 0.08)
    for tag, px, pz, sx, sz in (
        ("n", 0.0, -d / 2 + 0.12, w, 0.24),
        ("s", 0.0, d / 2 - 0.12, w, 0.24),
        ("w", -w / 2 + 0.12, 0.0, 0.24, max(0.2, d - 0.48)),
        ("e", w / 2 - 0.12, 0.0, 0.24, max(0.2, d - 0.48)),
    ):
        add(f"terrain_curb_{tag}", floor_parent, "box", (px, floor_top + curb_h / 2, pz), (sx, curb_h, sz))

    if gran == "low":
        return parts

    # Medium: flagstone paths, step plinths, outer stones
    n_paths = 5
    for k in range(n_paths):
        u = (k / (n_paths - 1) - 0.5) * (d * 0.72 if d >= w else w * 0.72)
        if d >= w:
            add(f"terrain_path_{k}", floor_parent, "box", (0.0, floor_top + 0.015, u), (min(2.2, w * 0.45), 0.03, d * 0.11))
        else:
            add(f"terrain_path_{k}", floor_parent, "box", (u, floor_top + 0.015, 0.0), (w * 0.11, 0.03, min(2.2, d * 0.45)))
    for k in range(2):
        add(f"terrain_step_{k}", floor_parent, "box", ((k * 2 - 1) * w * 0.34, floor_top + 0.06, -d * 0.36), (min(1.6, w * 0.22), 0.12, min(0.9, d * 0.16)))
    for k in range(4):
        sx = -w * 0.40 if k < 2 else w * 0.40
        sz = -d * 0.34 if k % 2 == 0 else d * 0.34
        add(f"terrain_stone_{k}", floor_parent, "sphere", (sx, floor_top + 0.16, sz), (0.58, 0.32, 0.50))

    if gran == "medium":
        return parts

    # High: segmented paver grid, bollards, peripheral banks
    for r in range(4):
        for c in range(4):
            px = (c / 3 - 0.5) * w * 0.64
            pz = (r / 3 - 0.5) * d * 0.64
            add(f"terrain_flag_{r}_{c}", floor_parent, "box", (px, floor_top + 0.018, pz), (w * 0.14, 0.024, d * 0.14))
    for k in range(4):
        ang = k * math.pi / 2 + math.pi / 4
        bx, bz = 0.42 * w * math.cos(ang), 0.42 * d * math.sin(ang)
        add(f"terrain_bollard_{k}", floor_parent, "cylinder", (bx, floor_top + 0.35, bz), (0.14, 0.70, 0.14))
        add(f"terrain_bank_{k}", floor_parent, "dome", (bx * 0.96, floor_top + 0.22, bz * 0.96), (min(2.4, w * 0.22), 0.55, min(2.4, d * 0.22)))
    return parts


def _build_prop_preset(entity: dict, stype: str, gran: str):
    w, h, d = (max(0.05, float(v)) for v in entity.get("size", [0.3, 0.4, 0.3]))
    budget = structural_part_budget(gran)
    parts, by_id, add = _make_builder(entity, budget)

    if stype == "lantern":
        if "body" not in by_id:
            add("body", None, "box", (0.0, 0.45 * h, 0.0), (0.72 * w, 0.55 * h, 0.72 * d))
        add("sg_base", None, "cylinder", (0.0, 0.08 * h, 0.0), (0.92 * w, 0.16 * h, 0.92 * d))
        add("sg_cap", None, "cone", (0.0, 0.80 * h, 0.0), (0.96 * w, 0.20 * h, 0.96 * d))
        add("sg_handle", None, "torus", (0.0, 0.94 * h, 0.0), (0.42 * w, 0.22 * h, 0.12 * d))
        if gran in ("medium", "high"):
            for sx, tx in ((-1.0, "l"), (1.0, "r")):
                for sz, tz in ((-1.0, "b"), (1.0, "f")):
                    add(f"sg_frame_post_{tz}{tx}", None, "box", (sx * 0.34 * w, 0.45 * h, sz * 0.34 * d), (0.08 * w, 0.56 * h, 0.08 * d))
            add("sg_hood", None, "dome", (0.0, 0.73 * h, 0.0), (0.82 * w, 0.14 * h, 0.82 * d))
        if gran == "high":
            for idx, (px, pz, sx, sz) in enumerate((
                (0.0, 0.35 * d, 0.72 * w, 0.05 * d),
                (0.0, -0.35 * d, 0.72 * w, 0.05 * d),
                (0.35 * w, 0.0, 0.05 * w, 0.72 * d),
                (-0.35 * w, 0.0, 0.05 * w, 0.72 * d),
            )):
                add(f"sg_rib_{idx}", None, "box", (px, 0.45 * h, pz), (sx, 0.05 * h, sz))
            add("sg_finial", None, "sphere", (0.0, 0.92 * h, 0.0), (0.18 * w, 0.12 * h, 0.18 * d))
        return parts

    if stype == "crate":
        if "body" not in by_id:
            add("body", None, "box", (0.0, 0.45 * h, 0.0), (w, 0.90 * h, d))
        if "lid" not in by_id:
            add("lid", "body", "box", (0.0, 0.50 * h, 0.0), (w * 1.02, 0.10 * h, d * 1.02))
        add("sg_base_skid", None, "box", (0.0, 0.04 * h, 0.0), (w * 0.96, 0.08 * h, d * 0.96))
        if gran in ("medium", "high"):
            for sx, tx in ((-1.0, "l"), (1.0, "r")):
                for sz, tz in ((-1.0, "b"), (1.0, "f")):
                    add(f"sg_batten_{tz}{tx}", None, "box", (sx * 0.46 * w, 0.48 * h, sz * 0.46 * d), (0.10 * w, 0.90 * h, 0.10 * d))
            add("sg_cleat_f", None, "box", (0.0, 0.48 * h, 0.51 * d), (0.94 * w, 0.10 * h, 0.04 * d))
            add("sg_cleat_b", None, "box", (0.0, 0.48 * h, -0.51 * d), (0.94 * w, 0.10 * h, 0.04 * d))
        if gran == "high":
            for k in range(4):
                y = (0.18 + 0.22 * k) * h
                add(f"sg_slat_f_{k}", None, "box", (0.0, y, 0.505 * d), (0.90 * w, 0.14 * h, 0.03 * d))
                add(f"sg_slat_b_{k}", None, "box", (0.0, y, -0.505 * d), (0.90 * w, 0.14 * h, 0.03 * d))
            for sx, tx in ((-1.0, "l"), (1.0, "r")):
                add(f"sg_bracket_{tx}", None, "box", (sx * 0.505 * w, 0.85 * h, 0.0), (0.03 * w, 0.12 * h, 0.26 * d))
        return parts

    if stype == "barrel":
        add("body", None, "cylinder", (0.0, 0.50 * h, 0.0), (w, h, d))
        add("sg_hoop_top", None, "torus", (0.0, 0.82 * h, 0.0), (w * 1.02, d * 1.02, 0.06 * h), (math.pi / 2, 0.0, 0.0))
        add("sg_hoop_bot", None, "torus", (0.0, 0.18 * h, 0.0), (w * 1.02, d * 1.02, 0.06 * h), (math.pi / 2, 0.0, 0.0))
        if gran in ("medium", "high"):
            add("sg_hoop_mid_t", None, "torus", (0.0, 0.62 * h, 0.0), (w * 1.05, d * 1.05, 0.05 * h), (math.pi / 2, 0.0, 0.0))
            add("sg_hoop_mid_b", None, "torus", (0.0, 0.38 * h, 0.0), (w * 1.05, d * 1.05, 0.05 * h), (math.pi / 2, 0.0, 0.0))
            add("sg_bung", None, "cylinder", (0.0, 0.50 * h, 0.50 * d), (0.08 * w, 0.06 * d, 0.08 * w), (math.pi / 2, 0.0, 0.0))
        if gran == "high":
            for k in range(10):
                ang = k * 2 * math.pi / 10
                add(f"sg_stave_{k}", None, "box", (0.47 * w * math.cos(ang), 0.50 * h, 0.47 * d * math.sin(ang)), (0.06 * w, 0.94 * h, 0.06 * d), (0.0, -ang, 0.0))
        return parts

    if stype == "bench":
        add("seat", None, "box", (0.0, 0.50 * h, 0.0), (w, 0.10 * h, d * 0.85))
        for sx, tx in ((-1.0, "l"), (1.0, "r")):
            add(f"leg_{tx}", None, "box", (sx * 0.42 * w, 0.25 * h, 0.0), (0.08 * w, 0.50 * h, d * 0.78))
        add("stretcher", None, "box", (0.0, 0.18 * h, 0.0), (0.82 * w, 0.07 * h, 0.12 * d))
        if gran in ("medium", "high"):
            add("backrest", None, "box", (0.0, 0.80 * h, -0.38 * d), (w, 0.38 * h, 0.08 * d))
            for sx, tx in ((-1.0, "l"), (1.0, "r")):
                add(f"arm_{tx}", None, "box", (sx * 0.46 * w, 0.66 * h, 0.0), (0.07 * w, 0.07 * h, 0.78 * d))
                add(f"stanchion_{tx}", None, "box", (sx * 0.44 * w, 0.72 * h, -0.38 * d), (0.07 * w, 0.52 * h, 0.08 * d))
        if gran == "high":
            for k in range(4):
                add(f"seat_slat_{k}", None, "box", (0.0, 0.56 * h, (k / 3 - 0.5) * 0.72 * d), (0.98 * w, 0.03 * h, 0.14 * d))
                add(f"back_slat_{k}", None, "box", (0.0, (0.64 + k * 0.10) * h, -0.34 * d), (0.96 * w, 0.06 * h, 0.04 * d))
        return parts

    if stype == "signpost":
        add("post", None, "cylinder", (0.0, 0.50 * h, 0.0), (0.14 * w, h, 0.14 * w))
        add("board", None, "box", (0.0, 0.82 * h, 0.04 * d), (w, 0.30 * h, 0.12 * d))
        add("base", None, "box", (0.0, 0.04 * h, 0.0), (0.38 * w, 0.08 * h, 0.38 * w))
        if gran in ("medium", "high"):
            add("cap", None, "cone", (0.0, 0.99 * h, 0.0), (0.20 * w, 0.08 * h, 0.20 * w))
            add("frame_top", None, "box", (0.0, 0.96 * h, 0.04 * d), (w * 1.04, 0.04 * h, 0.15 * d))
            add("frame_bot", None, "box", (0.0, 0.68 * h, 0.04 * d), (w * 1.04, 0.04 * h, 0.15 * d))
        if gran == "high":
            for sx, tx in ((-1.0, "l"), (1.0, "r")):
                add(f"brace_{tx}", None, "box", (sx * 0.26 * w, 0.60 * h, 0.0), (0.06 * w, 0.24 * h, 0.06 * d), (0.0, 0.0, sx * 0.5))
                add(f"frame_side_{tx}", None, "box", (sx * 0.50 * w, 0.82 * h, 0.04 * d), (0.05 * w, 0.30 * h, 0.15 * d))
            add("finial", None, "sphere", (0.0, 1.03 * h, 0.0), (0.12 * w, 0.08 * h, 0.12 * w))
        return parts

    # railing
    add("rail_top", None, "box", (0.0, h * 0.95, 0.0), (w, 0.08 * h, 0.12 * d))
    for sx, tx in ((-1.0, "0"), (1.0, "1")):
        add(f"post_{tx}", None, "box", (sx * 0.46 * w, 0.50 * h, 0.0), (0.08 * w, h, 0.14 * d))
    if gran in ("medium", "high"):
        add("rail_mid", None, "box", (0.0, h * 0.50, 0.0), (w, 0.05 * h, 0.09 * d))
        for k in range(3):
            add(f"post_{k + 2}", None, "box", ((k - 1) * 0.23 * w, 0.50 * h, 0.0), (0.06 * w, h, 0.10 * d))
    if gran == "high":
        for k in range(10):
            add(f"baluster_{k}", None, "box", ((k / 9 - 0.5) * 0.88 * w, 0.48 * h, 0.0), (0.03 * w, 0.88 * h, 0.05 * d))
    return parts


def _decompose_foliage_curtains(raw_parts: Iterable[dict]) -> list[dict]:
    """Split oversized hanging foliage cylinders into slender multi-strand cylinders."""
    parts_list = copy.deepcopy(list(raw_parts))
    parented_ids = {p.get("parent_id") for p in parts_list if p.get("parent_id") is not None}
    out: list[dict] = []
    for p in parts_list:
        pid = p.get("id", "")
        pid_l = pid.lower()
        sx, sy, sz = (float(v) for v in p.get("size", (0.0, 0.0, 0.0)))
        if (
            p.get("shape") == "cylinder"
            and pid not in parented_ids
            and re.search(r"(?:^|_)(?:frond|fronds|drape|curtain|vine|weeping|hang)(?:_|\d|$)", pid_l)
            and min(sx, sz) >= 0.45
            and sy >= 1.2
        ):
            px, py, pz = (float(v) for v in p.get("position", (0.0, 0.0, 0.0)))
            rot = [float(v) for v in p.get("rotation", (0.0, 0.0, 0.0))]
            parent = p.get("parent_id")
            strand_d = min(0.09, round(0.08 * min(sx, sz), 5))
            r = 0.34 * min(sx, sz)
            for k in range(4):
                ang = k * math.pi / 2 + math.pi / 4
                ox = round(px + r * math.cos(ang), 5)
                oz = round(pz + r * math.sin(ang), 5)
                out.append({
                    "id": f"{pid}_strand_{k}",
                    "parent_id": parent,
                    "shape": "cylinder",
                    "position": [ox, round(py, 5), oz],
                    "rotation": list(rot),
                    "size": [strand_d, round(sy, 5), strand_d],
                })
        else:
            out.append(p)
    return out


def _build_tree(entity: dict, gran: str):
    w, h, d = (max(0.35, float(v)) for v in entity.get("size", [2.6, 4.8, 2.6]))
    raw_count = len(entity.get("parts", ()))
    base_entity = {**entity, "parts": _decompose_foliage_curtains(entity.get("parts", ()))}
    decomposed_extra = max(0, len(base_entity["parts"]) - raw_count)
    budget = structural_part_budget(gran)
    if gran != "low" and decomposed_extra:
        budget = min(MAX_PARTS_PER_ENTITY, budget + decomposed_extra)
    parts, by_id, add = _make_builder(base_entity, budget)
    has_authored_canopy = any(
        not k.startswith("sg_") and re.search(r"canopy|crown|foliage|frond|drape|leaf|leaves", k, re.I)
        for k in by_id
    )
    has_trunk_part = any("trunk" in k.lower() for k in by_id)
    r_trunk = max(0.08, min(0.32, 0.085 * min(w, d)))
    trunk_h = max(0.4, h * 0.46)

    if not has_trunk_part and not has_authored_canopy:
        add("sg_trunk_base", None, "cylinder", (0.0, trunk_h * 0.28, 0.0), (r_trunk * 2.3, trunk_h * 0.56, r_trunk * 2.3))
        add("sg_trunk_upper", None, "cylinder", (0.0, trunk_h * 0.76, 0.0), (r_trunk * 1.65, trunk_h * 0.52, r_trunk * 1.65))
    if has_trunk_part or not has_authored_canopy:
        for k in range(3):
            ang = k * 2 * math.pi / 3 + 0.3
            add(
                f"sg_root_{k}",
                None,
                "wedge",
                (r_trunk * 1.2 * math.cos(ang), r_trunk * 0.65, r_trunk * 1.2 * math.sin(ang)),
                (r_trunk * 0.9, r_trunk * 1.3, r_trunk * 1.8),
                (0.0, -ang + math.pi / 2, 0.0),
            )
    # Multi-lobe primary canopy (sparser clusters leave sightlines open; skip core blobs if authored canopy exists)
    if not has_authored_canopy:
        canopy_y = h * 0.68
        add("sg_canopy_core", None, "dome", (0.0, canopy_y, 0.0), (w * 0.32, h * 0.18, d * 0.32))
        for idx, (ox, oy, oz, sx, sy, sz) in enumerate((
            (-0.26 * w, 0.63 * h, 0.16 * d, 0.24 * w, 0.16 * h, 0.24 * d),
            (0.26 * w, 0.66 * h, -0.15 * d, 0.24 * w, 0.16 * h, 0.24 * d),
        )):
            add(f"sg_canopy_lobe_{idx}", None, "sphere", (ox, oy, oz), (sx, sy, sz))

    if gran == "low":
        return parts

    # Medium: primary angled boughs & compact asymmetrical crown clusters
    bough_len = max(0.35, min(w, d) * 0.38)
    for k in range(4):
        ang = k * math.pi / 2 + 0.45
        bx = 0.5 * bough_len * math.cos(ang)
        bz = 0.5 * bough_len * math.sin(ang)
        add(
            f"sg_bough_{k}",
            None,
            "cylinder",
            (bx, trunk_h * 0.92 + bough_len * 0.22, bz),
            (r_trunk * 0.72, bough_len, r_trunk * 0.72),
            (-0.68 * math.sin(ang), 0.0, 0.68 * math.cos(ang)),
        )
    if not has_authored_canopy:
        for k in range(6):
            ang = k * math.pi / 3 + 0.2
            rad = 0.30 + 0.08 * (k % 2)
            cx = rad * w * math.cos(ang)
            cz = rad * d * math.sin(ang)
            cy = (0.58 + 0.10 * (k % 3)) * h
            cw = (0.17 + 0.04 * (k % 2)) * w
            ch = (0.12 + 0.02 * ((k + 1) % 2)) * h
            add(f"sg_canopy_cluster_{k}", None, "sphere", (cx, cy, cz), (cw, ch, cw))

    if gran == "medium":
        return parts

    # High: secondary limbs & compact outer crown tufts
    for k in range(6):
        ang = k * math.pi / 3 + 0.55
        lx = 0.32 * w * math.cos(ang)
        lz = 0.32 * d * math.sin(ang)
        add(
            f"sg_branch_{k}",
            None,
            "cylinder",
            (lx, trunk_h + 0.16 * h, lz),
            (r_trunk * 0.42, bough_len * 0.75, r_trunk * 0.42),
            (-0.85 * math.sin(ang), 0.0, 0.85 * math.cos(ang)),
        )
    if not has_authored_canopy:
        for k in range(8):
            ang = k * math.pi / 4 + 0.15
            rx = (0.36 + 0.07 * (k % 2)) * w * math.cos(ang)
            rz = (0.36 + 0.07 * (k % 2)) * d * math.sin(ang)
            ry = (0.64 + 0.09 * (k % 3)) * h
            tuft_w = 0.14 * w
            tuft_h = 0.10 * h
            tuft_d = 0.14 * d
            add(f"sg_crown_tuft_{k}", None, "dome", (rx, ry, rz), (tuft_w, tuft_h, tuft_d))
    return parts


def _sg_basis(rot):
    cx, cy, cz = (math.cos(float(v)) for v in rot)
    sx, sy, sz = (math.sin(float(v)) for v in rot)
    return (
        (cy * cz, -cy * sz, sy),
        (sx * sy * cz + cx * sz, -sx * sy * sz + cx * cz, -sx * cy),
        (-cx * sy * cz + sx * sz, cx * sy * sz + sx * cz, cx * cy),
    )


def _sg_rotate(basis, vec):
    return [
        basis[0][0] * vec[0] + basis[0][1] * vec[1] + basis[0][2] * vec[2],
        basis[1][0] * vec[0] + basis[1][1] * vec[1] + basis[1][2] * vec[2],
        basis[2][0] * vec[0] + basis[2][1] * vec[1] + basis[2][2] * vec[2],
    ]


def _sg_mat_mul(a, b):
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )


def _sg_basis_to_euler(m):
    pitch = math.asin(min(1.0, max(-1.0, m[0][2])))
    if abs(m[0][2]) < 0.9999999:
        return [
            round(math.atan2(-m[1][2], m[2][2]), 6),
            round(pitch, 6),
            round(math.atan2(-m[0][1], m[0][0]), 6),
        ]
    return [round(math.atan2(m[2][1], m[1][1]), 6), round(pitch, 6), 0.0]


def _decompose_netting_slabs(raw_parts: Iterable[dict], *, entity_is_netting: bool = False) -> list[dict]:
    parts_list = copy.deepcopy(list(raw_parts))
    parented_ids = {p.get("parent_id") for p in parts_list if p.get("parent_id") is not None}
    out: list[dict] = []
    for p in parts_list:
        pid = p.get("id", "")
        pid_l = pid.lower()
        sx, sy, sz = (float(v) for v in p.get("size", (0.0, 0.0, 0.0)))
        matches_net_pid = bool(re.search(r"(?:^|_)(?:mesh|net|netting|screen)(?:_|\d|$)", pid_l))
        matches_ent_panel = entity_is_netting and bool(
            re.search(r"(?:^|_)(?:panel|curtain|veil|sheet|wrap|wall|bay)(?:_|\d|$)", pid_l)
        )
        if (
            p.get("shape") == "box"
            and pid not in parented_ids
            and (matches_net_pid or matches_ent_panel)
            and not re.search(r"frame|hem|seam|rail|post|pole|bar|stile|diag|top|bot|deck|board|plank|toeboard", pid_l)
            and min(sx, sz) <= 0.14
            and max(sx, sz) >= 0.45
            and sy >= 0.45
        ):
            px, py, pz = (float(v) for v in p.get("position", (0.0, 0.0, 0.0)))
            rot = [float(v) for v in p.get("rotation", (0.0, 0.0, 0.0))]
            panel_basis = _sg_basis(rot)
            parent = p.get("parent_id")
            bar = 0.032
            flat_x = sx >= sz
            span_b = sx if flat_x else sz
            thk = min(max(0.025, sz if flat_x else sx), 0.05)

            def _bar_size(along_v: float, y_v: float) -> list[float]:
                return [along_v, y_v, thk] if flat_x else [thk, y_v, along_v]

            def _bar_pos(du: float, dy: float) -> list[float]:
                off = _sg_rotate(panel_basis, (du, dy, 0.0) if flat_x else (0.0, dy, du))
                return [round(px + off[0], 5), round(py + off[1], 5), round(pz + off[2], 5)]

            out.extend([
                {"id": f"{pid}_bar_top", "parent_id": parent, "shape": "box", "position": _bar_pos(0.0, sy / 2 - bar / 2), "rotation": list(rot), "size": _bar_size(span_b, bar)},
                {"id": f"{pid}_bar_bot", "parent_id": parent, "shape": "box", "position": _bar_pos(0.0, -sy / 2 + bar / 2), "rotation": list(rot), "size": _bar_size(span_b, bar)},
                {"id": f"{pid}_bar_l", "parent_id": parent, "shape": "box", "position": _bar_pos(-span_b / 2 + bar / 2, 0.0), "rotation": list(rot), "size": _bar_size(bar, sy)},
                {"id": f"{pid}_bar_r", "parent_id": parent, "shape": "box", "position": _bar_pos(span_b / 2 - bar / 2, 0.0), "rotation": list(rot), "size": _bar_size(bar, sy)},
            ])
            if span_b > 3.5:
                n_bays = max(2, min(6, round(span_b / 2.2)))
                for k in range(1, n_bays):
                    u_stile = (k / n_bays - 0.5) * (span_b - bar)
                    out.append({
                        "id": f"{pid}_stile_{k}",
                        "parent_id": parent,
                        "shape": "box",
                        "position": _bar_pos(u_stile, 0.0),
                        "rotation": list(rot),
                        "size": _bar_size(bar, sy),
                    })
            diag_len = math.hypot(max(0.05, span_b - bar), max(0.05, sy - bar))
            diag_ang = math.atan2(max(0.05, span_b - bar), max(0.05, sy - bar))
            for d_tag, d_sign in (("a", 1.0), ("b", -1.0)):
                local_drot = (0.0, 0.0, d_sign * diag_ang) if flat_x else (d_sign * diag_ang, 0.0, 0.0)
                d_rot = _sg_basis_to_euler(_sg_mat_mul(panel_basis, _sg_basis(local_drot)))
                out.append({
                    "id": f"{pid}_diag_{d_tag}",
                    "parent_id": parent,
                    "shape": "box",
                    "position": [round(px, 5), round(py, 5), round(pz, 5)],
                    "rotation": d_rot,
                    "size": [0.024, diag_len, 0.024],
                })
        else:
            out.append(p)
    return out


def _build_scaffolding(entity: dict, gran: str, *, connections=(), neighbors=()):
    w, h, d = (max(0.05, float(v)) for v in entity.get("size", [4.0, 5.0, 1.2]))
    raw_parts = list(entity.get("parts", ()))
    raw_count = len(raw_parts)
    entity_is_netting = bool(
        re.search(r"(?:^|_)(?:net|nets|netting|safety_net|mesh|screen)(?:_|\d|$)", str(entity.get("id", "")).lower())
    )
    has_authored_deck = any(
        re.search(r"deck|platform|walkway|plank", p.get("id", ""), re.I) for p in raw_parts
    )
    suppress_synthetic_decks = entity_is_netting and not has_authored_deck
    base_entity = {**entity, "parts": _decompose_netting_slabs(raw_parts, entity_is_netting=entity_is_netting)}
    decomposed_extra = max(0, len(base_entity["parts"]) - raw_count)
    budget = structural_part_budget(gran)
    if gran != "low" and decomposed_extra:
        budget = min(MAX_PARTS_PER_ENTITY, budget + decomposed_extra)
    parts, by_id, add = _make_builder(base_entity, budget)
    clearances = _doorway_clearances(entity, connections, neighbors)
    has_porch = bool(entity.get("has_porch")) or any(
        re.search(r"porch|veranda|portico|stoop|balcony", k, re.I) for k in by_id
    )
    has_steps = has_porch or bool(entity.get("has_steps")) or any("step" in k.lower() for k in by_id)
    has_neighbor_openings = any(
        isinstance(n, dict)
        and n.get("id") != entity.get("id")
        and classify_structure(n) in ("window", "door")
        and _near_entity_footprint(entity, n, pad=1.2)
        for n in neighbors
    )
    along_x = w >= d
    span = max(0.5, max(w, d))
    depth = min(w, d)
    thin_curtain = depth <= 0.25
    pole_d = max(0.028, min(0.045, depth * 0.6)) if thin_curtain else max(0.045, min(0.09, 0.05 * depth))

    def va(along: float, y: float, across: float):
        return (along, y, across) if along_x else (across, y, along)

    def sa(along: float, y: float, across: float):
        return (along, y, across) if along_x else (across, y, along)

    if thin_curtain:
        # Open-frame single-plane curtain/netting lattice (no deep slabs blocking facade openings)
        for end_s, end_t in ((-1.0, "l"), (1.0, "r")):
            px, py, pz = va(end_s * (span / 2 - pole_d * 0.5), h / 2, 0.0)
            add(f"sg_stile_{end_t}", None, "cylinder", (px, py, pz), (pole_d, h, pole_d))
        for level_idx, ly in enumerate((0.04 * h, 0.96 * h)):
            add(f"sg_ledger_{level_idx}", None, "box", (0.0, ly, 0.0), sa(span, pole_d * 0.85, pole_d * 0.85))
        if gran == "low":
            return parts

        bays = max(2, min(6, round(span / 1.8)))
        levels = max(2, min(4, round(h / 1.2)))
        for i in range(1, bays):
            u = (i / bays - 0.5) * (span - pole_d)
            px, py, pz = va(u, h / 2, 0.0)
            if not _in_clearance(px, pz, clearances):
                add(f"sg_std_mid_{i}", None, "cylinder", (px, py, pz), (pole_d * 0.9, h, pole_d * 0.9))
        for lv in range(1, levels):
            ly = (lv / levels) * h
            add(f"sg_transom_{lv}", None, "box", (0.0, ly, 0.0), sa(span, pole_d * 0.75, pole_d * 0.75))
        bay_w = span / bays
        diag_len = math.hypot(bay_w, h * 0.85)
        ang = math.atan2(bay_w, h * 0.85)
        for i in range(min(4, bays)):
            u = ((i + 0.5) / bays - 0.5) * span
            s_dir = 1.0 if i % 2 == 0 else -1.0
            rot = (0.0, 0.0, s_dir * ang) if along_x else (s_dir * ang, 0.0, 0.0)
            add(f"sg_brace_{i}", None, "box", va(u, 0.5 * h, 0.0), (0.024, diag_len, 0.024), rot)
        if gran == "medium":
            return parts

        for i in range(bays):
            u = ((i + 0.5) / bays - 0.5) * (span - pole_d)
            net_w = bay_w * 0.92
            net_h = h * 0.82
            add(f"sg_net_top_{i}", None, "box", va(u, h * 0.5 + net_h / 2, 0.0), sa(net_w, 0.026, 0.024))
            add(f"sg_net_bot_{i}", None, "box", va(u, h * 0.5 - net_h / 2, 0.0), sa(net_w, 0.026, 0.024))
            net_diag = math.hypot(net_w, net_h)
            net_ang = math.atan2(net_w, net_h)
            for d_tag, d_sign in (("a", 1.0), ("b", -1.0)):
                d_rot = (0.0, 0.0, d_sign * net_ang) if along_x else (d_sign * net_ang, 0.0, 0.0)
                add(f"sg_net_diag_{i}_{d_tag}", None, "box", va(u, h * 0.5, 0.0), (0.022, net_diag, 0.022), d_rot)
        return parts

    # Low: 4 corner standards, top/mid ledgers, base deck
    for end_s, end_t in ((-1.0, "l"), (1.0, "r")):
        for side_s, side_t in ((-1.0, "b"), (1.0, "f")):
            px, py, pz = va(end_s * (span / 2 - pole_d), h / 2, side_s * (depth / 2 - pole_d))
            add(f"sg_std_{end_t}_{side_t}", None, "cylinder", (px, py, pz), (pole_d, h, pole_d))
    for level_idx, ly in enumerate((0.45 * h, 0.92 * h)):
        for side_s, side_t in ((-1.0, "b"), (1.0, "f")):
            add(f"sg_ledger_{level_idx}_{side_t}", None, "box", va(0.0, ly, side_s * (depth / 2 - pole_d)), sa(span, pole_d * 0.9, pole_d * 0.9))
    if not suppress_synthetic_decks:
        add("sg_deck_0", None, "box", (0.0, 0.45 * h, 0.0), sa(span * 0.96, 0.06, depth * 0.86))

    if gran == "low":
        return parts

    # Medium: intermediate bays, tiered platforms, transoms, diagonal braces
    bays = max(2, min(5, round(span / 1.8)))
    levels = max(2, min(4, round(h / 2.0)))
    for i in range(1, bays):
        u = (i / bays - 0.5) * (span - 2 * pole_d)
        for side_s, side_t in ((-1.0, "b"), (1.0, "f")):
            px, py, pz = va(u, h / 2, side_s * (depth / 2 - pole_d))
            if not _in_clearance(px, pz, clearances):
                add(f"sg_std_mid_{i}_{side_t}", None, "cylinder", (px, py, pz), (pole_d, h, pole_d))
    for lv in range(levels):
        ly = (lv + 0.85) * (h / levels)
        if ly > h - 0.15:
            ly = h - 0.15
        if not suppress_synthetic_decks:
            add(f"sg_deck_lv_{lv}", None, "box", (0.0, ly, 0.0), sa(span * 0.96, 0.05, depth * 0.86))
        for i in range(bays + 1):
            u = (i / bays - 0.5) * (span - 2 * pole_d)
            add(f"sg_transom_{lv}_{i}", None, "box", va(u, ly - 0.04, 0.0), sa(pole_d * 0.85, pole_d * 0.85, depth))
    bay_w = span / bays
    diag_len = math.hypot(bay_w, h * 0.45)
    ang = math.atan2(bay_w, h * 0.45)
    for i in range(min(3, bays)):
        u = ((i + 0.5) / bays - 0.5) * span
        s_dir = 1.0 if i % 2 == 0 else -1.0
        rot = (0.0, 0.0, s_dir * ang) if along_x else (s_dir * ang, 0.0, 0.0)
        add(f"sg_brace_{i}", None, "box", va(u, 0.52 * h, depth / 2 - pole_d), (pole_d * 0.7, diag_len, pole_d * 0.7), rot)

    if gran == "medium":
        return parts

    # High: guardrails, toeboards, open-frame safety-netting border & diagonal bars (never solid wall slabs)
    for lv in range(levels):
        ly = min(h - 0.15, (lv + 0.85) * (h / levels))
        for side_s, side_t in ((-1.0, "b"), (1.0, "f")):
            across = side_s * (depth / 2 - pole_d)
            add(f"sg_guard_{lv}_{side_t}", None, "box", va(0.0, min(h, ly + 0.85), across), sa(span, 0.04, 0.04))
            if not suppress_synthetic_decks:
                add(f"sg_toeboard_{lv}_{side_t}", None, "box", va(0.0, ly + 0.08, across), sa(span, 0.14, 0.03))
    for i in range(bays):
        u = ((i + 0.5) / bays - 0.5) * (span - 2 * pole_d)
        net_w = bay_w * 0.92
        net_h = h * 0.75
        across = depth / 2 - 0.02
        add(f"sg_net_top_{i}", None, "box", va(u, h * 0.55 + net_h / 2, across), sa(net_w, 0.03, 0.025))
        add(f"sg_net_bot_{i}", None, "box", va(u, h * 0.55 - net_h / 2, across), sa(net_w, 0.03, 0.025))
        net_diag = math.hypot(net_w, net_h)
        net_ang = math.atan2(net_w, net_h)
        for d_tag, d_sign in (("a", 1.0), ("b", -1.0)):
            d_rot = (0.0, 0.0, d_sign * net_ang) if along_x else (d_sign * net_ang, 0.0, 0.0)
            add(f"sg_net_diag_{i}_{d_tag}", None, "box", va(u, h * 0.55, across), (0.024, net_diag, 0.024), d_rot)
    return parts


def _build_wall_barrier(entity: dict, gran: str):
    w, h, d = (max(0.12, float(v)) for v in entity.get("size", [4.0, 2.0, 0.3]))
    budget = structural_part_budget(gran)
    parts, by_id, add = _make_builder(entity, budget)
    along_x = w >= d
    length = max(w, d)
    thick = min(w, d)

    def va(along: float, y: float, across: float):
        return (along, y, across) if along_x else (across, y, along)

    def sa(along: float, y: float, across: float):
        return (along, y, across) if along_x else (across, y, along)

    plinth_h = min(0.22, 0.14 * h)
    coping_h = min(0.14, 0.09 * h)
    if "body" not in by_id and "panel" not in by_id:
        add("sg_barrier_body", None, "box", (0.0, h / 2, 0.0), sa(length, max(0.08, h - coping_h), thick))
    add("sg_plinth", None, "box", (0.0, plinth_h / 2, 0.0), sa(length * 1.01, plinth_h, thick * 1.18))
    add("sg_coping", None, "box", (0.0, h - coping_h / 2, 0.0), sa(length * 1.02, coping_h, thick * 1.24))

    if gran == "low":
        return parts

    n_piers = max(2, min(5, round(length / 1.8) + 1))
    pier_t = max(thick * 1.35, min(0.45, 0.10 * length))
    for i in range(n_piers):
        u = (i / (n_piers - 1) - 0.5) * (length - pier_t * 0.5)
        add(f"sg_pier_{i}", None, "box", va(u, h / 2, 0.0), (pier_t, h, pier_t))
    add("sg_dado_rail", None, "box", (0.0, 0.42 * h, 0.0), sa(length, 0.07, thick * 1.15))

    if gran == "medium":
        return parts

    for i in range(n_piers):
        u = (i / (n_piers - 1) - 0.5) * (length - pier_t * 0.5)
        add(f"sg_pier_cap_{i}", None, "wedge" if i % 2 else "box", va(u, h + coping_h * 0.5, 0.0), (pier_t * 1.16, coping_h, pier_t * 1.16))
        if i < n_piers - 1:
            mid_u = ((i + 0.5) / (n_piers - 1) - 0.5) * (length - pier_t * 0.5)
            add(f"sg_buttress_{i}", None, "box", va(mid_u, 0.30 * h, 0.0), sa(0.18, 0.56 * h, thick * 1.32))
    return parts


def _build_utility_pole(entity: dict, gran: str):
    w, h, d = (max(0.08, float(v)) for v in entity.get("size", [0.25, 4.5, 0.25]))
    budget = structural_part_budget(gran)
    parts, by_id, add = _make_builder(entity, budget)
    r = max(0.05, min(w, d) * 0.5)
    plinth_h = min(0.28, 0.10 * h)

    if len(parts) == 0:
        add("sg_shaft", None, "cylinder", (0.0, h / 2, 0.0), (r * 2.0, h, r * 2.0))
    add("sg_plinth", None, "cylinder", (0.0, plinth_h / 2, 0.0), (r * 2.9, plinth_h, r * 2.9))
    add("sg_collar_top", None, "cylinder", (0.0, h * 0.92, 0.0), (r * 2.3, max(0.04, 0.03 * h), r * 2.3))
    add("sg_cap", None, "cone", (0.0, h + min(0.14, 0.04 * h) / 2, 0.0), (r * 2.4, min(0.14, 0.04 * h), r * 2.4))

    if gran == "low":
        return parts

    arm_w = max(0.55, min(1.4, 0.30 * h))
    arm_y = h * 0.86
    add("sg_collar_mid", None, "cylinder", (0.0, h * 0.50, 0.0), (r * 2.25, max(0.04, 0.025 * h), r * 2.25))
    add("sg_crossarm", None, "box", (0.0, arm_y, 0.0), (arm_w, max(0.05, r * 0.7), max(0.05, r * 0.7)))
    for sign, tag in ((-1.0, "l"), (1.0, "r")):
        add(f"sg_brace_{tag}", None, "box", (sign * arm_w * 0.22, arm_y - 0.14, 0.0), (0.03, 0.34, 0.03), (0.0, 0.0, -sign * 0.75))

    if gran == "medium":
        return parts

    for k in range(3):
        ux = (k - 1) * arm_w * 0.38
        add(f"sg_insulator_{k}", None, "cylinder", (ux, arm_y + 0.07, 0.0), (0.06, 0.11, 0.06))
    for k in range(4):
        ang = k * math.pi / 2 + math.pi / 4
        add(f"sg_anchor_{k}", None, "box", (r * 1.1 * math.cos(ang), plinth_h * 0.75, r * 1.1 * math.sin(ang)), (0.04, plinth_h * 0.8, 0.04))
    return parts


def ensure_multipart_prop(entity: dict) -> dict:
    """Enrich a single-part custom prop with 2 scaled sg_* structural parts while preserving the root part."""
    result = copy.deepcopy(entity)
    parts = result.get("parts", [])
    if result.get("kind") != "prop" or len(parts) != 1:
        return result
    root = parts[0]
    pid = root["id"]
    shape = root.get("shape", "box")
    sx, sy, sz = (max(0.008, float(v)) for v in root.get("size", [0.2, 0.2, 0.2]))
    rot = root.get("rotation", [0.0, 0.0, 0.0])
    built_parts, _, add = _make_builder(result, 4)

    if shape == "cylinder":
        vertical = sy >= max(sx, sz) and abs(rot[0]) < 0.35 and abs(rot[2]) < 0.35
        if vertical:
            add("sg_base_collar", pid, "cylinder", (0.0, -0.45 * sy, 0.0), (1.35 * sx, max(0.01, 0.10 * sy), 1.35 * sz))
            add("sg_top_cap", pid, "cylinder", (0.0, 0.47 * sy, 0.0), (1.15 * sx, max(0.01, 0.06 * sy), 1.15 * sz))
        else:
            add("sg_end_cap_l", pid, "cylinder", (0.0, -0.46 * sy, 0.0), (1.12 * sx, max(0.01, 0.08 * sy), 1.12 * sz))
            add("sg_end_cap_r", pid, "cylinder", (0.0, 0.46 * sy, 0.0), (1.12 * sx, max(0.01, 0.08 * sy), 1.12 * sz))
    elif shape == "box":
        if sy <= 0.3 * min(sx, sz):
            add("sg_bevel_trim", pid, "box", (0.0, 0.41 * sy, 0.0), (0.94 * sx, max(0.008, 0.18 * sy), 0.94 * sz))
            add("sg_base_foot", pid, "box", (0.0, -0.41 * sy, 0.0), (1.03 * sx, max(0.008, 0.18 * sy), 1.03 * sz))
        else:
            add("sg_base_plinth", pid, "box", (0.0, -0.44 * sy, 0.0), (1.06 * sx, max(0.008, 0.12 * sy), 1.06 * sz))
            add("sg_top_trim", pid, "box", (0.0, 0.45 * sy, 0.0), (1.02 * sx, max(0.008, 0.10 * sy), 1.02 * sz))
    else:
        ring_shape = "torus" if shape in ("sphere", "dome") else "cylinder"
        ring_rot = (math.pi / 2, 0.0, 0.0) if ring_shape == "torus" else (0.0, 0.0, 0.0)
        add("sg_base_ring", pid, ring_shape, (0.0, -0.42 * sy, 0.0), (1.08 * sx, max(0.008, 0.14 * sy), 1.08 * sz), ring_rot)
        finial_shape = "sphere" if shape in ("cone", "dome") else "cylinder"
        add("sg_finial", pid, finial_shape, (0.0, 0.46 * sy, 0.0), (0.35 * sx, max(0.008, 0.12 * sy), 0.35 * sz))

    result["parts"] = built_parts
    return result


def _build_stairs(entity: dict, gran: str):
    w, h, d = (max(0.4, float(v)) for v in entity.get("size", [1.5, 2.0, 3.0]))
    budget = structural_part_budget(gran)
    parts, by_id, add = _make_builder(entity, budget)
    steps = 5 if gran == "low" else (9 if gran == "medium" else 14)
    along_x = w > d
    axis = "x+" if along_x else "z+"
    if "flight" not in by_id and not any(isinstance(p.get("shape"), dict) and "stairs" in p["shape"] for p in parts):
        add("flight", None, {"stairs": {"axis": axis, "steps": steps}}, (0.0, h / 2, 0.0), (w, h, d))
    if gran == "low":
        return parts
    for sign, tag in ((-1.0, "l"), (1.0, "r")):
        if along_x:
            add(f"sg_stringer_{tag}", None, "box", (0.0, h / 2, sign * (d / 2 + 0.04)), (w * 1.02, 0.16, 0.07))
            add(f"sg_newel_bot_{tag}", None, "box", (-w / 2 + 0.06, 0.55, sign * (d / 2 + 0.04)), (0.10, 1.0, 0.10))
            add(f"sg_newel_top_{tag}", None, "box", (w / 2 - 0.06, h + 0.45, sign * (d / 2 + 0.04)), (0.10, 0.90, 0.10))
        else:
            add(f"sg_stringer_{tag}", None, "box", (sign * (w / 2 + 0.04), h / 2, 0.0), (0.07, 0.16, d * 1.02))
            add(f"sg_newel_bot_{tag}", None, "box", (sign * (w / 2 + 0.04), 0.55, -d / 2 + 0.06), (0.10, 1.0, 0.10))
            add(f"sg_newel_top_{tag}", None, "box", (sign * (w / 2 + 0.04), h + 0.45, d / 2 - 0.06), (0.10, 0.90, 0.10))
    if gran == "medium":
        return parts
    pitch = math.atan2(h, w if along_x else d)
    rail_len = math.hypot(h, w if along_x else d)
    for sign, tag in ((-1.0, "l"), (1.0, "r")):
        if along_x:
            add(f"sg_handrail_{tag}", None, "box", (0.0, h / 2 + 0.85, sign * (d / 2 + 0.04)), (rail_len, 0.06, 0.07), (0.0, 0.0, pitch))
        else:
            add(f"sg_handrail_{tag}", None, "box", (sign * (w / 2 + 0.04), h / 2 + 0.85, 0.0), (0.07, 0.06, rail_len), (-pitch, 0.0, 0.0))
        for k in range(5):
            t = (k + 1) / 6
            y_pos = t * h + 0.45
            u_pos = (t - 0.5) * (w if along_x else d)
            pos = (u_pos, y_pos, sign * (d / 2 + 0.04)) if along_x else (sign * (w / 2 + 0.04), y_pos, u_pos)
            add(f"sg_baluster_{tag}_{k}", None, "box", pos, (0.045, 0.90, 0.045))
    return parts


_HUMANOID_CORE_RIG_IDS = frozenset({
    "pelvis",
    "chest",
    "neck",
    "head",
    "face",
    "upper_arm_left",
    "upper_arm_right",
    "forearm_left",
    "forearm_right",
    "hand_left",
    "hand_right",
    "thigh_left",
    "thigh_right",
    "shin_left",
    "shin_right",
    "foot_left",
    "foot_right",
})


def _clamp_part_bounds(part: dict, *, is_authored: bool = False) -> dict:
    sz = part.get("size")
    if sz is not None:
        for i in range(min(3, len(sz))):
            v = float(sz[i])
            if not math.isfinite(v) or v <= 0.0:
                if not is_authored:
                    sz[i] = 0.004
            elif v < 0.004:
                sz[i] = 0.004
            elif v > 500.0:
                sz[i] = 500.0
    pos = part.get("position")
    if pos is not None:
        for i in range(min(3, len(pos))):
            v = float(pos[i])
            if not math.isfinite(v):
                if not is_authored:
                    pos[i] = 0.0
            elif v < -500.0:
                pos[i] = -500.0
            elif v > 500.0:
                pos[i] = 500.0
    return part


def _enforce_entity_limits(
    entity: dict,
    *,
    authored_ids: frozenset[str] = frozenset(),
    priority_ids: frozenset[str] = frozenset(),
) -> dict:
    parts = list(entity.get("parts", ()))
    if len(parts) > MAX_PARTS_PER_ENTITY:
        keep_set = authored_ids | priority_ids
        base = [p for p in parts if p["id"] in keep_set]
        if len(base) > MAX_PARTS_PER_ENTITY:
            must_keep = [p for p in base if p["id"] in priority_ids]
            other = [p for p in base if p["id"] not in priority_ids]
            base = (must_keep + other)[:MAX_PARTS_PER_ENTITY]
        kept_ids = {p["id"] for p in base}
        added = [p for p in parts if p["id"] not in keep_set]
        for p in added:
            if len(base) >= MAX_PARTS_PER_ENTITY:
                break
            par = p.get("parent_id")
            if par is None or par in kept_ids:
                base.append(p)
                kept_ids.add(p["id"])
        by_id = {p["id"]: p for p in base}
        valid_parts = []
        for p in base:
            seen = {p["id"]}
            par = p.get("parent_id")
            ok = True
            while par is not None:
                if par not in by_id or par in seen:
                    ok = False
                    break
                seen.add(par)
                par = by_id[par].get("parent_id")
            if ok:
                valid_parts.append(p)
        parts = valid_parts
    for p in parts:
        _clamp_part_bounds(p, is_authored=p["id"] in authored_ids)
    entity["parts"] = parts
    return entity


def refine_structure(
    entity: dict,
    granularity: str | int | float | None = None,
    *,
    scene: dict | None = None,
    shots: Iterable[dict] = (),
    connections: Iterable[dict] = (),
    neighbors: Iterable[dict] = (),
) -> dict:
    """Return an upgraded pure-geometry copy of entity for its structural family and granularity."""
    gran = normalize_granularity(granularity if granularity is not None else entity.get("granularity"), default="medium")
    authored_ids = frozenset(p["id"] for p in entity.get("parts", ()) if isinstance(p, dict) and "id" in p)
    result = copy.deepcopy(entity)
    if (
        result.get("structure_type") == "custom_structure"
        or (
            result.get("kind") == "architecture"
            and len(authored_ids) >= 4
            and not any(pid.startswith("sg_") for pid in authored_ids)
            and result.get("structure_type") is None
        )
    ):
        result["structure_type"] = "custom_structure"
        result["granularity"] = gran
        return _enforce_entity_limits(result, authored_ids=authored_ids)
    stype = classify_structure(entity, scene=scene)
    if stype != "custom_structure" or entity.get("kind") == "architecture":
        result["structure_type"] = stype
    if entity.get("granularity") is not None or granularity is not None or stype != "custom_structure":
        result["granularity"] = gran

    if stype == "humanoid" or entity.get("kind") == "person":
        from .subject_geometry import refine_subject
        refined = refine_subject(result, "", granularity=gran)
        refined["structure_type"] = "humanoid"
        refined["granularity"] = gran
        return _enforce_entity_limits(refined, authored_ids=authored_ids, priority_ids=_HUMANOID_CORE_RIG_IDS)

    if stype == "car":
        from .vehicle_geometry import refine_vehicle, vehicle_parts
        if not result.get("parts"):
            seed_size = [max(0.3, float(v)) for v in (result.get("size") or [1.8, 1.4, 4.2])]
            result["parts"] = vehicle_parts(seed_size)
        refined = refine_vehicle(result, "", granularity=gran)
        refined["structure_type"] = "car"
        refined["granularity"] = gran
        return _enforce_entity_limits(refined, authored_ids=authored_ids)

    if stype in ("truck", "van", "boat", "ferry", "train", "cart"):
        result["parts"] = _build_vehicle_noncar(result, stype, gran)
        return _enforce_entity_limits(result, authored_ids=authored_ids)

    if stype in _BRIDGE_TYPES:
        result["parts"] = _build_bridge(result, stype, gran, scene=scene, shots=shots)
        return _enforce_entity_limits(result, authored_ids=authored_ids)

    if stype in _BUILDING_TYPES:
        result["parts"] = _build_building(result, stype, gran, scene=scene, connections=connections, neighbors=neighbors)
        return _enforce_entity_limits(result, authored_ids=authored_ids)

    if stype == "room_enclosure":
        result["parts"] = _build_room_enclosure(result, gran, connections=connections, neighbors=neighbors)
        return _enforce_entity_limits(result, authored_ids=authored_ids)

    if stype in _TERRAIN_TYPES:
        result["parts"] = _build_terrain(result, stype, gran, shots=shots)
        return _enforce_entity_limits(result, authored_ids=authored_ids)

    if stype == "stairs":
        result["parts"] = _build_stairs(result, gran)
        return _enforce_entity_limits(result, authored_ids=authored_ids)

    if stype == "tree":
        result["parts"] = _build_tree(result, gran)
        return _enforce_entity_limits(result, authored_ids=authored_ids)

    if stype == "scaffolding":
        result["parts"] = _build_scaffolding(result, gran, connections=connections, neighbors=neighbors)
        return _enforce_entity_limits(result, authored_ids=authored_ids)

    if stype == "wall_barrier":
        result["parts"] = _build_wall_barrier(result, gran)
        return _enforce_entity_limits(result, authored_ids=authored_ids)

    if stype == "utility_pole":
        result["parts"] = _build_utility_pole(result, gran)
        return _enforce_entity_limits(result, authored_ids=authored_ids)

    if stype in _PROP_PRESETS:
        result["parts"] = _build_prop_preset(result, stype, gran)
        return _enforce_entity_limits(result, authored_ids=authored_ids)

    if stype in _FURNITURE_TYPES:
        if stype == "case" or any(p["id"].startswith("hinge") for p in result.get("parts", ())):
            from .subject_geometry import refine_subject
            refined = refine_subject(result, "", granularity=gran)
            refined["structure_type"] = stype
            refined["granularity"] = gran
            return _enforce_entity_limits(refined, authored_ids=authored_ids)
        from .environment_detail import refine_environment
        refined = refine_environment(result, granularity=gran)
        refined["structure_type"] = stype
        refined["granularity"] = gran
        return _enforce_entity_limits(refined, authored_ids=authored_ids)

    # Untyped custom prop (e.g., a generic 3-part prop without hinge parts): leave untouched
    if entity.get("kind") == "prop" and any(p["id"].startswith("hinge") for p in result.get("parts", ())):
        from .subject_geometry import refine_subject
        refined = refine_subject(result, "", granularity=gran)
        return _enforce_entity_limits(refined, authored_ids=authored_ids)
    if result.get("kind") == "prop" and len(result.get("parts", ())) == 1:
        result = ensure_multipart_prop(result)
    return _enforce_entity_limits(result, authored_ids=authored_ids)


def refine_structures(
    world: dict,
    granularity: str | int | float | None = None,
    shots: Iterable[dict] = (),
) -> dict:
    """Apply pure-geometry structural white-box refinement across a world without reading prose."""
    explicit_gran = normalize_granularity(granularity) if granularity is not None else None
    world_gran = explicit_gran or normalize_granularity(world.get("granularity"), default="medium")
    scenes = {s["id"]: s for s in world.get("scenes", ())}
    connections = list(world.get("connections", ()))
    by_scene: dict[str, list[dict]] = {}
    for e in world.get("entities", ()):
        by_scene.setdefault(e.get("scene_id", ""), []).append(e)

    entities = []
    for entity in world.get("entities", ()):
        ent_gran = explicit_gran or normalize_granularity(entity.get("granularity"), default=world_gran)
        sid = entity.get("scene_id", "")
        refined = refine_structure(
            entity,
            ent_gran,
            scene=scenes.get(sid),
            shots=shots,
            connections=connections,
            neighbors=by_scene.get(sid, ()),
        )
        entities.append(refined)

    updated = {**world, "entities": entities}
    if world.get("granularity") is not None or explicit_gran is not None:
        updated["granularity"] = world_gran
    return updated
