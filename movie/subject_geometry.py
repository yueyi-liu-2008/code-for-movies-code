"""Evidence-guided, editable figure and hinged-prop geometry in local meters."""

import copy
import math
import re


def _part(parts, name, parent, shape, pos, size, rot=(0, 0, 0)):
    if name not in parts:
        parts[name] = {
            "id": name,
            "parent_id": parent,
            "shape": shape,
            "position": list(pos),
            "size": list(size),
            "rotation": list(rot),
        }


def _figure(parts, size, appearance, *, granularity="medium"):
    # Build around the articulated rig, preserving the authored pose at every original joint.
    if not {"head", "face", "chest", "pelvis", "upper_arm_right", "thigh_left"} <= parts.keys():
        return
    w, h, d = size
    # Guard against inflated bounding-box depths producing stretched heads or limbs.
    d = min(d, max(0.34, 0.22 * h))
    size = (w, h, d)

    def ell(name, parent, xyz, dims, rot=(0, 0, 0)):
        _part(
            parts,
            name,
            parent,
            "sphere",
            [x * v for x, v in zip(xyz, size)],
            [x * v for x, v in zip(dims, size)],
            rot,
        )

    if granularity in ("medium", "high"):
        ell("abdomen", "pelvis", (0, 0.084, 0.015), (0.74, 0.155, 0.82))
        ell("ribcage", "chest", (0, 0.015, 0.015), (0.91, 0.20, 0.94))
        ell("jaw", "head", (0, -0.034, 0.045), (0.43, 0.089, 0.64))
        ell("nose_bridge", "head", (0, -0.002, 0.345), (0.115, 0.061, 0.235), (0.03, 0, 0))
        for sign, side in ((-1, "left"), (1, "right")):
            ell("deltoid_" + side, "chest", (sign * 0.373, 0.061, -0.012), (0.247, 0.086, 0.55))
            hand = "hand_" + side
            if hand in parts:
                ell("palm_" + side, hand, (0, -0.012, 0.018), (0.172, 0.085, 0.349))
            shin = "shin_" + side
            if shin in parts:
                ell("calf_" + side, shin, (0, 0.035, -0.048), (0.288, 0.151, 0.53))

    if granularity == "high":
        ell("chin", "head", (0, -0.049, 0.135), (0.21, 0.027, 0.235))
        ell("nose_tip", "head", (0, -0.022, 0.395), (0.094, 0.016, 0.13))
        for sign, side in ((-1, "left"), (1, "right")):
            ell(
                "brow_" + side,
                "head",
                (sign * 0.104, 0.007, 0.342),
                (0.184, 0.014, 0.083),
                (0, sign * 0.21, sign * 0.06),
            )
            ell(
                "upper_cheek_" + side,
                "head",
                (sign * 0.120, -0.015, 0.320),
                (0.209, 0.029, 0.105),
                (0, sign * 0.13, 0),
            )
            ell("ear_" + side, "head", (sign * 0.263, -0.001, 0.012), (0.085, 0.045, 0.185))
            ell(
                "clavicle_" + side,
                "chest",
                (sign * 0.216, 0.080, 0.063),
                (0.415, 0.046, 0.45),
                (0, 0, -sign * 0.16),
            )
            upper, lower, hand = "upper_arm_" + side, "forearm_" + side, "hand_" + side
            if lower in parts:
                ell("elbow_" + side, upper, (0, -0.083, -0.016), (0.218, 0.057, 0.42))
                ell("forearm_taper_" + side, lower, (0, 0.034, 0), (0.217, 0.102, 0.425))
            if hand in parts:
                ell(
                    "thumb_" + side, hand, (-sign * 0.060, 0.005, 0.108), (0.096, 0.046, 0.16), (0, 0, -sign * 0.41)
                )
            shin, foot = "shin_" + side, "foot_" + side
            if shin in parts:
                ell("knee_" + side, shin, (0, 0.107, 0.067), (0.286, 0.075, 0.55))
            if foot in parts:
                ell("heel_" + side, foot, (0, 0.014, -0.205), (0.264, 0.06, 0.45))
                ell("toe_" + side, foot, (0, -0.007, 0.235), (0.30, 0.048, 0.45))

    if appearance:
        hair = re.search(r"hair|bob\b|buzz[ -]?cut|pony[ -]?tail|头发|短发|白发|灰发|黑发|长发|寸头|马尾|低束发", appearance)
        bald = re.search(r"bald|shaved head|无发|光头", appearance)
        if hair and not bald:
            ell("hair_crown", "head", (0, 0.030, -0.012), (0.572, 0.110, 0.80))
            if re.search(r"\bbob\b|jaw.length|齐耳|齐颌|波波头", appearance):
                ell("hair_nape", "head", (0, -0.022, -0.238), (0.53, 0.152, 0.49))
                for s, side in ((-1, "left"), (1, "right")):
                    ell(
                        "hair_side_" + side,
                        "head",
                        (s * 0.227, -0.014, -0.07),
                        (0.153, 0.130, 0.54),
                        (0, 0, -s * 0.09),
                    )
            elif re.search(r"brushed.back|swept.back|梳向后|后梳|背头", appearance):
                ell("swept_hair", "head", (0, 0.026, -0.182), (0.54, 0.097, 0.60), (-0.17, 0, 0))
                ell("hairline_nape", "head", (0, -0.010, -0.315), (0.42, 0.081, 0.38))
            elif (re.search(r"pony[ -]?tail|hair.{0,24}tied (?:back|low)|马尾|低束发", appearance)
                  and not any("ponytail" in key or "pony_tail" in key for key in parts)):
                length = 0.25 if re.search(r"long|waist.length|长发", appearance) else 0.15
                _part(parts, "hair_ponytail", "head", "tied_hair_form",
                      (0, -(length / 2 + .032) * h, -.44 * d),
                      (.225 * w, length * h, .32 * d), (.12, 0, 0))
        if re.search(r"shirt|jacket|coat|blazer|uniform|制服|工作衫|衬衫|外套|夹克", appearance):
            ell("shirt_body", "chest", (0, -0.026, 0), (0.965, 0.306, 0.97))
            for s, side in ((-1, "left"), (1, "right")):
                ell(
                    "collar_" + side, "chest", (s * 0.14, 0.077, 0.314), (0.17, 0.072, 0.155), (-0.20, 0, -s * 0.55)
                )
                lower = "forearm_" + side
                if lower in parts:
                    ell("sleeve_cuff_" + side, lower, (0, -0.046, 0), (0.239, 0.038, 0.447))
        # Long outerwear has a visible free hem below the waist. A shorter jacket finishes at the hip.
        long_coat = re.search(r"raincoat|overcoat|trench ?coat|long[ -]coat|风衣|大衣|雨衣", appearance)
        jacket = re.search(r"jacket|blazer|夹克|西装", appearance)
        if (long_coat or jacket) and not any(
            ("skirt" in key or "hem" in key) and any(word in key for word in ("coat", "jacket", "blazer"))
            for key in parts
        ):
            length = .37 if long_coat else .16
            _part(parts, "coat_hem" if long_coat else "jacket_hem", "pelvis", "coat_hem_form",
                  (0, (.108 - length / 2) * h, -.018 * d),
                  ((1.03 if long_coat else .94) * w, length * h, 1.02 * d))
        if re.search(r"\bapron\b|围裙", appearance):
            ell("apron_bib", "chest", (0, -0.017, 0.486), (0.605, 0.235, 0.083))
            ell("apron_skirt", "pelvis", (0, -0.076, 0.362), (0.77, 0.316, 0.191))
            for s, side in ((-1, "left"), (1, "right")):
                ell(
                    "apron_strap_" + side,
                    "chest",
                    (s * 0.215, 0.075, 0.405),
                    (0.085, 0.137, 0.118),
                    (-0.46, 0, s * 0.12),
                )

    # Original transforms, dimensions and joint identifiers remain editable; only the primitive
    # silhouette of recognized template parts is upgraded. Extra authored meshes keep their shapes.
    profiles = {
        "head": "head_form",
        "face": "face_form",
        "pelvis": "pelvis_form",
        "chest": "torso_form",
        "shirt_body": "shirt_form",
        "apron_bib": "apron_bib_form",
        "apron_skirt": "apron_skirt_form",
        "ribcage": "torso_form",
        "jaw": "jaw_form",
        "nose_bridge": "nose_form",
        "hair_crown": "crown_form",
    }
    for side in ("left", "right"):
        for part, shape in (
            ("upper_arm", "arm_form"),
            ("forearm", "forearm_form"),
            ("hand", "palm_form"),
            ("thigh", "thigh_form"),
            ("shin", "calf_form"),
            ("foot", "shoe_form"),
            ("hair_side", "hair_side_form"),
        ):
            profiles[part + "_" + side] = shape
    for key, shape in profiles.items():
        if key in parts and parts[key]["shape"] in ("sphere", "capsule"):
            parts[key]["shape"] = shape
    for side in ("left", "right"):
        palm = parts.get("palm_" + side)
        if palm and palm["shape"] == "sphere":
            palm["shape"] = "palm_form"
        cuff = parts.get("sleeve_cuff_" + side)
        if cuff and cuff["shape"] == "sphere":
            cuff["shape"] = "fabric_cuff_form"
    for key, part in parts.items():
        if re.fullmatch(r"(?:.*_)?(?:satchel|tote|pouch|handbag|shoulder_bag)(?:_body)?", key) and part["shape"] == "box":
            part["shape"] = "fabric_bag_form"
        elif "ponytail" in key and part["shape"] == "capsule":
            part["shape"] = "tied_hair_form"
        elif any(term in key for term in ("coat_skirt", "coat_hem", "jacket_hem")) and part["shape"] == "apron_skirt_form":
            part["shape"] = "coat_hem_form"


def _finger_group(parts, appearance):
    """Refine a single coarse finger pad only when its wrist and thumb establish the orientation."""
    fingers, cuff, thumb = (parts.get(name) for name in ("fingers", "cuff", "thumb"))
    if not fingers or not cuff or not thumb or re.search(r"mitten|连指|并指", appearance):
        return
    shape = fingers["shape"]
    coarse = shape in ("box", "capsule", "sphere") or isinstance(shape, dict) and len(shape.get("profile", ())) in (2, 3)
    if not coarse or cuff["parent_id"] != fingers["parent_id"]:
        return
    sx, sy, sz = fingers["size"]
    if sy > .65 * min(sx, sz):
        return
    # Express the measured wrist-to-pad vector in the pad's own frame. This also
    # works when the whole accessory is later held upright or reoriented.
    delta = [a - b for a, b in zip(fingers["position"], cuff["position"])]
    axis = _rotate(zip(*_basis(fingers["rotation"])), delta)
    length, across = (0, 2) if abs(axis[0]) >= abs(axis[2]) else (2, 0)
    if abs(axis[length]) < max(.2 * fingers["size"][length], 1.4 * abs(axis[across]), 1.4 * abs(axis[1])):
        return
    direction = ("x" if length == 0 else "z") + ("p" if axis[length] > 0 else "n")
    fingers["shape"] = "finger_group_" + direction
    if cuff["shape"] == "box":
        cuff["shape"] = "fabric_cuff_form"


def _basis(rot):
    x, y, z = map(math.cos, rot)
    u, v, w = map(math.sin, rot)
    return (
        (y * z, -y * w, v),
        (u * v * z + x * w, -u * v * w + x * z, -u * y),
        (-x * v * z + u * w, x * v * w + u * z, x * y),
    )


def _rotate(basis, vector):
    return [sum(a * b for a, b in zip(row, vector)) for row in basis]


def _hinge(parts, body, lid, appearance, *, granularity="medium"):
    # Retain the actual lid geometry and pose, whether authored flat, already tilted, or vertically modeled.
    bw, bh, bd = body["size"]
    lw, lh, ld = lid["size"]
    upright = lh > ld
    length = lh if upright else ld
    thickness = ld if upright else lh
    basis = _basis(lid["rotation"])
    axis = _rotate(basis, [1, 0, 0])
    radial = _rotate(basis, [0, 1, 0] if upright else [0, 0, 1])
    parent = lid["parent_id"]
    lid_id = lid["id"]
    pivot = [a - v * length / 2 for a, v in zip(lid["position"], radial)]
    current = math.degrees(math.atan2(radial[1], radial[2]))
    radius = min(0.034 * bw, 0.08 * bh, 0.05 * bd)
    axis_rot = (math.atan2(axis[2], axis[1]), 0, -math.asin(max(-1, min(1, axis[0]))))
    for i, (u, extent) in enumerate(((-0.35, 0.16), (0, 0.34), (0.35, 0.16))):
        center = [p + u * lw * a for p, a in zip(pivot, axis)]
        _part(
            parts,
            "hinge_knuckle_" + str(i),
            parent,
            "cylinder",
            center,
            (radius * 2, extent * lw, radius * 2),
            axis_rot,
        )
    if parent == body["id"]:
        for u, side in ((-0.35, "left"), (0.35, "right")):
            end = [p + u * lw * a for p, a in zip(pivot, axis)]
            start = [max(-0.46 * v, min(0.46 * v, n)) for n, v in zip(end, (bw, bh, bd))]
            delta = [b - a for a, b in zip(start, end)]
            dist = math.hypot(*delta)
            if dist > 0.001:
                dx, dy, dz = [n / dist for n in delta]
                rot = (math.atan2(dz, dy), 0, -math.asin(max(-1, min(1, dx))))
                _part(
                    parts,
                    "hinge_bracket_" + side,
                    parent,
                    "box",
                    [(a + b) / 2 for a, b in zip(start, end)],
                    (0.09 * lw, dist + radius, radius * 1.9),
                    rot,
                )
    # Seating ledges surround the lower original surface. Visible on an open case, they form a
    # shallow well without destroying the previous author's solid body or inserting a mechanism.
    if abs(current) > 25 or (appearance and re.search(r"open|inside|interior|打开|开启|内部", appearance)):
        lip_height = 0.18 * bh
        if parent == body["id"] and pivot[1] > bh / 2:
            lip_height = max(0.055 * bh, min(lip_height, pivot[1] - bh / 2 - thickness * 0.5))
        for sign, tag in ((-1, "left"), (1, "right")):
            _part(
                parts,
                "rim_" + tag,
                body["id"],
                "box",
                (sign * 0.466 * bw, 0.5 * bh + 0.5 * lip_height, 0),
                (0.068 * bw, lip_height, bd),
            )
            _part(
                parts,
                "inner_ledge_" + tag,
                body["id"],
                "box",
                (sign * 0.411 * bw, 0.5 * bh + 0.21 * lip_height, 0),
                (0.044 * bw, 0.42 * lip_height, 0.88 * bd),
            )
        for sign, tag in ((-1, "back"), (1, "front")):
            _part(
                parts,
                "rim_" + tag,
                body["id"],
                "box",
                (0, 0.5 * bh + 0.5 * lip_height, sign * 0.463 * bd),
                (0.864 * bw, lip_height, 0.074 * bd),
            )
            _part(
                parts,
                "inner_ledge_" + tag,
                body["id"],
                "box",
                (0, 0.5 * bh + 0.21 * lip_height, sign * 0.409 * bd),
                (0.795 * bw, 0.42 * lip_height, 0.045 * bd),
            )
        _part(
            parts,
            "inner_well_floor",
            body["id"],
            "box",
            (0, 0.502 * bh, 0),
            (0.782 * bw, 0.008 * bh, 0.765 * bd),
        )
    _part(parts, "hinge_axle", parent, "cylinder", pivot, (radius, 0.92 * lw, radius), axis_rot)

    def face(x, along, normal):
        return (x, along, normal) if upright else (x, normal, along)

    for s, side in ((-1, "left"), (1, "right")):
        _part(
            parts,
            "hinge_leaf_" + side,
            lid_id,
            "box",
            face(s * 0.35 * lw, -0.41 * length, -0.49 * thickness),
            face(0.14 * lw, 0.19 * length, 0.2 * thickness),
        )
    if granularity == "high" or (appearance and re.search(r"brass|rim|trim|metal|edg|框|镶边|黄铜", appearance)):
        # Raised bindings follow the actual orientation of the lid.
        for s, name in ((-1, "left"), (1, "right")):
            _part(
                parts,
                "lid_binding_" + name,
                lid_id,
                "box",
                face(s * 0.475 * lw, 0, 0.5 * thickness),
                face(0.046 * lw, 0.94 * length, 0.16 * thickness),
            )
        for s, name in ((-1, "back"), (1, "front")):
            _part(
                parts,
                "lid_binding_" + name,
                lid_id,
                "box",
                face(0, s * 0.47 * length, 0.5 * thickness),
                face(lw, 0.053 * length, 0.16 * thickness),
            )
    if granularity == "high" or (appearance and re.search(r"corner|边角|包角", appearance)):
        for x, side in ((-1, "left"), (1, "right")):
            for z, end in ((-1, "back"), (1, "front")):
                for k, dims in enumerate(((0.13, 0.39, 0.034), (0.032, 0.39, 0.14))):
                    cx = (0.438 if k == 0 else 0.49) * x * bw
                    cz = (0.49 if k == 0 else 0.438) * z * bd
                    _part(
                        parts,
                        "corner_" + side + "_" + end + "_" + str(k),
                        body["id"],
                        "box",
                        (cx, -0.26 * bh, cz),
                        tuple(v * t for v, t in zip((bw, bh, bd), dims)),
                    )
    if appearance and re.search(r"winding key|wind.up key|发条钥匙|侧.*发条", appearance):
        side = -1 if re.search(r"left.side|left.mounted|左侧", appearance) else 1
        _part(
            parts,
            "key_spindle",
            body["id"],
            "cylinder",
            (side * 0.51 * bw, 0, 0),
            (0.10 * bh, 0.15 * bw, 0.10 * bh),
            (0, 0, math.pi / 2),
        )
        _part(
            parts,
            "key_bow",
            body["id"],
            "torus",
            (side * 0.595 * bw, 0, 0),
            (0.23 * bd, 0.36 * bh, 0.10 * bh),
            (0, math.pi / 2, 0),
        )
    return {
        "id": "lid_hinge",
        "kind": "hinge",
        "part_id": lid_id,
        "parent_id": parent,
        "pivot": pivot,
        "axis": axis,
        "reference_angle_degrees": current,
        "angle_degrees": current,
        "reference_position": list(lid["position"]),
        "reference_rotation": list(lid["rotation"]),
    }


def refine_subject(entity, appearance="", *, granularity=None):
    """Return an editable copy. Appearance is text only when explicitly supplied by legacy callers."""
    from .structure_geometry import normalize_granularity
    gran = normalize_granularity(granularity if granularity is not None else entity.get("granularity"), default="medium")
    result = copy.deepcopy(entity)
    parts = {p["id"]: p for p in result["parts"]}
    appearance = (appearance or "").casefold()
    if result["kind"] == "person":
        _figure(parts, result["size"], appearance, granularity=gran)
    elif result["kind"] == "prop":
        _finger_group(parts, appearance)
        # Require both physical parts; a name alone cannot establish the existence of a lid or hinge.
        body = next((parts[k] for k in ("body", "base", "case_body", "box_body") if k in parts), None)
        lid = next((parts[k] for k in ("lid", "case_lid", "box_lid", "hinged_lid") if k in parts), None)
        hinged = (
            any(k.startswith("hinge") for k in parts)
            or result.get("structure_type") in ("case", "hinged_case", "chest")
            or (bool(appearance) and bool(re.search(r"hinge|铰链|合页|铰接", appearance)))
        )
        if body and lid and hinged:
            joint = _hinge(parts, body, lid, appearance, granularity=gran)
            joints = result.setdefault("articulations", [])
            if not any(j["id"] == joint["id"] for j in joints):
                joints.append(joint)
    result["parts"] = list(parts.values())
    if result["kind"] == "prop":
        from .vehicle_geometry import refine_vehicle
        return refine_vehicle(result, appearance, granularity=gran)
    return result


def refine_subjects(world, identities=(), views=(), *, granularity=None):
    """Apply to a current or archived world; pipeline callers omit identities/views prose."""
    descriptions = {}
    for ref in [*identities, *views]:
        eid = ref.get("target_id") or ref.get("id")
        if eid:
            descriptions.setdefault(eid, []).extend(ref[k] for k in ("appearance", "view") if ref.get(k))
    world_gran = granularity if granularity is not None else world.get("granularity")
    return {
        **world,
        "entities": [
            refine_subject(e, " ".join(descriptions.get(e["id"], [])), granularity=granularity if granularity is not None else e.get("granularity", world_gran))
            if e["kind"] in ("person", "prop")
            else e
            for e in world["entities"]
        ],
    }


def set_hinge_angle(entity, angle_degrees, joint_id="lid_hinge"):
    """Pose a hinge from its measured rest transform, returning a new entity; positive angles open the lid."""
    if not math.isfinite(angle_degrees):
        raise ValueError("Hinge angle must be finite.")
    result = copy.deepcopy(entity)
    joint = next((j for j in result.get("articulations", []) if j["id"] == joint_id), None)
    if joint is None:
        raise ValueError(f"Unknown hinge {joint_id}.")
    lid = next(p for p in result["parts"] if p["id"] == joint["part_id"])
    delta = -math.radians(angle_degrees - joint["reference_angle_degrees"])
    co, si = math.cos(delta), math.sin(delta)
    axis, pivot = joint["axis"], joint["pivot"]
    offset = [v - p for v, p in zip(joint["reference_position"], pivot)]
    x, y, z = axis
    dx, dy, dz = offset
    cross = [y * dz - z * dy, z * dx - x * dz, x * dy - y * dx]
    dot = sum(a * b for a, b in zip(axis, offset))
    lid["position"] = [
        p + v * co + n * si + a * dot * (1 - co) for p, v, n, a in zip(pivot, offset, cross, axis)
    ]
    # Three.js uses XYZ Euler angles. Rotate in the lid's reference frame around its local hinge axis.
    basis = _basis(joint["reference_rotation"])
    m = [(a, b * co + c * si, -b * si + c * co) for a, b, c in basis]
    pitch = math.asin(min(1, max(-1, m[0][2])))
    if abs(m[0][2]) < 0.9999999:
        lid["rotation"] = [math.atan2(-m[1][2], m[2][2]), pitch, math.atan2(-m[0][1], m[0][0])]
    else:
        lid["rotation"] = [math.atan2(m[2][1], m[1][1]), pitch, 0.0]
    joint["angle_degrees"] = angle_degrees
    return result


def reanchor_hinge(entity, previous_joint):
    """Recompute one hinge record from the current measured lid/base pose, or return None if either disappeared."""
    parts = {p["id"]: p for p in entity["parts"]}
    lid = parts.get(previous_joint["part_id"])
    body = next((parts[k] for k in ("body", "base", "case_body", "box_body") if k in parts), None)
    if not lid or not body:
        return None
    record = _hinge(dict(parts), body, lid, "")
    record["id"] = previous_joint["id"]
    return record
