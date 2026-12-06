"""Review established state with visual confirmations and explicit spatial corrections."""

import json
import math
from pathlib import Path

from . import review_delta
from .appearance_db import resolve_identity_color, resolve_prompt_name
from .bootstrap_agent import SHAPES
from .pipeline import InvalidModelData


def _anchors(context, ends):
    scenes = {shot["scene_id"] for shot in context["plan"]["shots"]}
    return [
        entity
        for entity in context["world"]["entities"]
        if entity["scene_id"] in scenes and entity["id"] not in ends and entity["kind"] != "person"
    ]


def _support_hints(pose, anchors, scene):
    """Rank physically nearby top planes; offsets are guide measurements, not film observations."""
    px, py, pz = pose["position"]
    options = []
    for index, anchor in enumerate(anchors):
        if anchor["scene_id"] != scene:
            continue
        ax, ay, az = anchor["position"]
        width, height, depth = anchor["size"]
        cosine, sine = math.cos(anchor["yaw"]), math.sin(anchor["yaw"])
        dx, dz = px - ax, pz - az
        ox = max(0, abs(cosine * dx - sine * dz) - width / 2)
        oz = max(0, abs(sine * dx + cosine * dz) - depth / 2)
        gap = py - ay - height
        miss = math.hypot(ox, oz)
        options.append((abs(gap) + 2 * miss, index, round(100 * gap), round(100 * miss)))
    return [row[1:] for row in sorted(options)[:3]]


def prompt(context):
    ends = review_delta.endpoints(context["plan"])
    world = context["world"]
    entities = {e["id"]: e for e in world["entities"]}
    proposal = review_delta.proposed_prop(context)
    if proposal:
        entities[proposal["id"]] = proposal
    scenes = [s["id"] for s in world["scenes"]]
    anchors = _anchors(context, ends)
    appearance = (
        context.get("appearance")
        or context.get("appearance_library")
        or context.get("identities")
    )
    subjects = []
    for name, (scene, key) in ends.items():
        prop = entities[name]["kind"] == "prop"
        hints = _support_hints(key, anchors, scene) if prop else []
        entity = entities[name]
        subjects.append([
            name,
            resolve_prompt_name(entity, appearance),
            resolve_identity_color(entity, appearance) or "",
            scenes.index(scene),
            key["position"],
            key["yaw"],
            hints,
        ])
    indices = {name: i for i, name in enumerate(ends)}
    data = {
        "detected": context["evidence"].get("detected_cut_candidates", []),
        "visible": context["evidence"]["sampled_frames"],
        "shots": [[s["start_frame"], s["scene_id"],
                   [indices[t["entity_id"]] for t in s["tracks"]], s["description"]]
                  for s in context["plan"]["shots"]],
        "scenes": scenes,
        "subjects": subjects,
        "anchors": [[a["id"], round(a["position"][1] + a["size"][1], 3)] for a in anchors],
        "reference_tiles": [
            [r["tile"], r["target_id"]] for r in context.get("references", []) if "tile" in r
        ],
    }
    rules = Path(__file__).with_name("instructions").joinpath("verdict.md").read_text(encoding="utf-8")
    if proposal:
        rules += (
            Path(__file__).with_name("instructions").joinpath("review-prop.md").read_text(encoding="utf-8")
        )
        data["unconfirmed"] = [
            proposal["id"],
            proposal["label"],
            proposal["size"],
            [p["id"] for p in proposal["parts"]],
        ]
    return rules + json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def schema(with_prop=False):
    def array(item):
        return {"type": "array", "items": item}

    integer, number, string = ({"type": name} for name in ("integer", "number", "string"))
    row = array({"anyOf": [number, string]})
    diagnostic = {
        "type": "object",
        "required": ["f", "k", "fact"],
        "additionalProperties": False,
        "properties": {
            "f": integer,
            "k": {"type": "string", "enum": ["minor", "material"]},
            "fact": string,
        },
    }
    fields = {
        "cuts": array(integer),
        "at": array(integer),
        "fix": array(array(number)),
        "fact": string,
        "diff": array(diagnostic),
        "extra": array(row),
    }
    if with_prop:
        proof = {
            "status": {"type": "string", "enum": ["seen", "unseen", "ambiguous"]},
            "frame": integer,
            "box": array(number),
            "feature": string,
        }
        fields["prop"] = {
            "type": "object",
            "properties": proof,
            "required": list(proof),
            "additionalProperties": False,
        }
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def prop_sheet(context, source, destination):
    """Show larger H3-only tiles in shots containing the new prop for pixel confirmation."""
    from PIL import Image, ImageDraw

    proposal = review_delta.proposed_prop(context)
    shown = []
    for f in context["evidence"]["sampled_frames"]:
        shot = next(s for s in reversed(context["plan"]["shots"]) if s["start_frame"] <= f)
        if any(t["entity_id"] == proposal["id"] for t in shot["tracks"]):
            shown.append(f)
    if not shown:
        return None
    frames = sorted({shown[0], shown[len(shown) // 2]})
    image = Image.new("RGB", (448, 256 * len(frames)), "#141414")
    draw = ImageDraw.Draw(image)
    for i, frame in enumerate(frames):
        path = Path(source) / "output" / f"{frame:04d}.png"
        with Image.open(path) as pic:
            pic.thumbnail((448, 244), Image.Resampling.LANCZOS)
            image.paste(pic, ((448 - pic.width) // 2, 256 * i + 12))
        draw.text((4, 256 * i), f"H3 film f{frame}", fill="white")
    path = Path(destination) / "prop-film.jpg"
    image.save(path, quality=92)
    return path


def _seat_prop(key, prop, anchor):
    """Seat the base on the selected bounding top, preserving heading and horizontal placement if possible."""
    ax, ay, az = anchor["position"]
    width, height, depth = anchor["size"]
    px, _, pz = key["position"]
    cosine, sine = math.cos(anchor["yaw"]), math.sin(anchor["yaw"])
    dx, dz = px - ax, pz - az
    lx, lz = cosine * dx - sine * dz, sine * dx + cosine * dz
    relative = key["yaw"] - anchor["yaw"]
    footprint_x = abs(math.cos(relative)) * prop["size"][0] + abs(math.sin(relative)) * prop["size"][2]
    footprint_z = abs(math.sin(relative)) * prop["size"][0] + abs(math.cos(relative)) * prop["size"][2]
    rx, rz = max(0, (width - footprint_x) / 2), max(0, (depth - footprint_z) / 2)
    lx, lz = max(-rx, min(rx, lx)), max(-rz, min(rz, lz))
    return [ax + cosine * lx + sine * lz, ay + height, az - sine * lx + cosine * lz]


def expand(answer, context, *, verified_cuts=()):
    """Return a production review or None for an explicitly requested full-evidence pass."""
    if ["deep"] in answer["extra"]:
        return None
    ends = review_delta.endpoints(context["plan"])
    world = context["world"]
    entities = {e["id"]: e for e in world["entities"]}
    proposal = review_delta.proposed_prop(context)
    if proposal:
        entities[proposal["id"]] = proposal
    anchors = _anchors(context, ends)
    scenes = [s["id"] for s in world["scenes"]]
    shown = set(context["evidence"]["sampled_frames"])
    frames = answer["at"]
    if len(frames) == 1:
        frames = frames * len(ends)
    if len(frames) != len(ends) or any(f != -1 and f not in shown for f in frames):
        raise InvalidModelData("Each subject needs one displayed frame or -1.")
    if not answer["fact"].strip():
        raise InvalidModelData("Describe the filmed end state.")
    for frame in answer["cuts"]:
        if not ({frame - 1, frame} <= shown or frame in verified_cuts):
            raise InvalidModelData("An extra cut requires adjacent or independently verified film frames.")
    rows = {i: [i, frame] for i, frame in enumerate(frames) if frame >= 0}
    confirmed = None
    if proposal:
        proof = answer["prop"]
        if proof["status"] == "ambiguous":
            return None
        eid = proposal["id"]
        index = list(ends).index(eid)
        if proof["status"] == "unseen":
            rows.pop(index, None)
            if proof["frame"] != -1 or proof["box"]:
                raise InvalidModelData("An unseen proposed prop cannot have cited pixels.")
        else:
            frame = proof["frame"]
            box = proof["box"]
            if (
                frame not in shown
                or not proof["feature"].strip()
                or len(box) != 4
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)
                or min(box[:2]) < 0
                or min(box[2:]) <= 0
                or box[0] + box[2] > 1.000001
                or box[1] + box[3] > 1.000001
            ):
                raise InvalidModelData(
                    "Visible proposed prop requires a displayed H3 frame, bbox and identifying feature."
                )
            review_delta.pose_at(context["plan"], eid, frame)
            rows[index] = [index, frame]
            confirmed = {
                "entity": proposal,
                "frame": frame,
                "note": f"H3 f{frame}, bbox {box}: {proof['feature']}",
            }
    fixed = set()
    ids = list(ends)
    for correction in answer["fix"]:
        if len(correction) not in (2, 6):
            raise InvalidModelData("Unknown pose correction format.")
        index, target = correction[:2]
        if type(index) is not int or index not in rows or index in fixed or type(target) is not int:
            raise InvalidModelData(
                "Pose corrections require distinct visible subjects and integer target IDs."
            )
        fixed.add(index)
        if len(correction) == 6:
            if not 0 <= target < len(scenes):
                raise InvalidModelData("Scene index outside the submitted model.")
            rows[index].extend(correction[1:])
        else:
            name = ids[index]
            if entities[name]["kind"] != "prop" or not 0 <= target < len(anchors):
                raise InvalidModelData("Surface confirmation requires a prop and a valid anchor.")
            anchor = anchors[target]
            _, key = (
                review_delta.pose_at(context["plan"], name, confirmed["frame"])
                if confirmed and name == confirmed["entity"]["id"]
                else ends[name]
            )
            xyz = _seat_prop(key, entities[name], anchor)
            rows[index].extend([scenes.index(anchor["scene_id"]), *xyz, key["yaw"]])
    new, refs = [], []
    for row in answer["extra"]:
        if not row or len(row) < 2 or type(row[1]) is not int or row[1] not in shown:
            raise InvalidModelData("Extras require displayed evidence.frames.")
        tag, frame = row[:2]
        if tag == "part" and len(row) == 11:
            index, part_id, shape = row[2:5]
            if (
                type(index) is not int
                or not 0 <= index < len(anchors)
                or not isinstance(part_id, str)
                or shape not in SHAPES
                or any(type(x) not in (int, float) for x in row[5:])
                or any(x <= 0 for x in row[8:])
            ):
                raise InvalidModelData("Invalid anchored primitive.")
            new.append(
                {
                    "anchor": anchors[index]["id"],
                    "id": part_id,
                    "shape": shape,
                    "xyz": row[5:8],
                    "size": row[8:],
                    "f": frame,
                }
            )
        elif tag == "ref" and len(row) in (4, 8):
            name, view = row[2:4]
            if not isinstance(name, str) or not isinstance(view, str) or not view.strip():
                raise InvalidModelData("Reference requires a target and a view.")
            if name not in scenes and (
                name not in entities or entities[name]["kind"] not in ("person", "prop")
            ):
                raise InvalidModelData("Reference must identify a known scene, person or prop.")
            if len(row) == 8 and any(type(x) not in (int, float) for x in row[4:]):
                raise InvalidModelData("Reference crop requires numerical coordinates.")
            if proposal and name == proposal["id"] and not confirmed:
                raise InvalidModelData("Unseen proposed props cannot furnish an identity reference.")
            refs.append(
                {
                    "kind": "scene" if name in scenes else "identity",
                    "id": name,
                    "frame": frame,
                    "view": view,
                    "reason": view,
                    "bbox": row[4:] or None,
                }
            )
        else:
            raise InvalidModelData("Unknown extra or wrong tuple length.")
    if confirmed and not any(r["id"] == proposal["id"] for r in refs):
        proof = answer["prop"]
        refs.append(
            {
                "kind": "identity",
                "id": proposal["id"],
                "frame": proof["frame"],
                "view": proof["feature"],
                "reason": "Filmed appearance of newly confirmed prop.",
                "bbox": proof["box"],
            }
        )
    return review_delta.expand(
        {
            "cuts": answer["cuts"],
            "state": answer["fact"],
            "findings": answer["diff"],
            "end": list(rows.values()),
            "confirmed_prop": confirmed,
            "new": new,
            "refs": refs,
        },
        context,
    )
