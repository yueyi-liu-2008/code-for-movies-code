"""Resolve a long story once into reusable visual descriptions and a timed shot list."""

from copy import deepcopy
import math
from pathlib import Path
import re

from .agent import InvalidStructuredOutput
from .media import FPS
from .pipeline import InvalidModelData, identity_color, valid_plan


def record(fields, *, optional=()):
    required = [k for k in fields if k not in optional]
    return {"type": "object", "properties": fields, "required": required, "additionalProperties": False}


def array(item):
    return {"type": "array", "items": item}


SPLIT_REASONS = ("opening", "hard_cut", "duration_limit", "offscreen_reentry")
CONTINUOUS_REASONS = frozenset({"duration_limit", "offscreen_reentry"})

_OFFSCREEN_REENTRY_PATTERNS = (
    re.compile(
        r"(?:走出画|出画|完全出镜|出镜|离开画面|走出镜头|移出画面)[\s\S]{0,200}?"
        r"(?:重新走入|再入画|重新入画|再入镜|重新入镜|再次[\u4e00-\u9fff]{0,8}入(?:镜|画)|"
        r"回到画面|走回镜头|走回画面)"
    ),
    re.compile(
        r"(?:\b(?:exits?|leaves?)\s+(?:the\s+)?(?:frame|shot|view)\b|"
        r"\b(?:off[- ]?screen|out of (?:the )?(?:frame|shot))\b)"
        r"[\s\S]{0,260}?"
        r"\b(?:re-?enters?|walks? back in|steps? back in|comes? back in(?:to)?|"
        r"returns? to (?:the )?(?:frame|shot|view))\b",
        re.IGNORECASE,
    ),
)

TEXT = {"type": "string", "minLength": 1}
INDEX = {"type": "integer"}
TIME = {"type": "number"}
SCHEMA = record(
    {
        "title": TEXT,
        "look": TEXT,
        "cast": array({**array(TEXT), "minItems": 4, "maxItems": 4}),
        "places": array({**array(TEXT), "minItems": 2, "maxItems": 2}),
        "clips": array(
            record(
                {
                    "d": INDEX,
                    "trim_d": {"type": "number", "exclusiveMinimum": 0, "maximum": 15},
                    "entry": {"type": "string", "enum": ["opening", "continue", "cut"]},
                    "split_reason": {"type": "string", "enum": list(SPLIT_REASONS)},
                    "shots": array(record({"t": TIME, "p": INDEX, "who": array(INDEX), "action": TEXT})),
                    "new": array(record({"id": TEXT, "p": INDEX, "detail": TEXT})),
                },
                optional=("trim_d", "split_reason"),
            )
        ),
        "opening": TEXT,
        "first_views": array({"type": "string", "enum": ["front", "reverse", "left", "right", "high"]}),
    }
)


def _story_has_offscreen_reentry(story):
    if not isinstance(story, str) or not story.strip():
        return False
    return any(pattern.search(story) for pattern in _OFFSCREEN_REENTRY_PATTERNS)


def split_hard_cuts(draft, *, minimum=4):
    """Ensure every internal hard cut (shot index >= 1) starts its own generation clip."""
    result = deepcopy(draft)
    clips = result.get("clips") or []
    if not any(len(clip.get("shots") or ()) > 1 for clip in clips):
        return result

    expanded = []
    for clip_idx, clip in enumerate(clips):
        shots = clip.get("shots") or []
        if len(shots) <= 1:
            expanded.append(clip)
            continue

        total_seconds = float(clip.get("trim_d") if clip.get("trim_d") is not None else clip["d"])
        starts = [float(s["t"]) for s in shots]
        if starts[0] != 0 or starts != sorted(set(starts)) or starts[-1] >= total_seconds:
            # Defer malformed shot start validation to valid_plan / assemble.
            expanded.append(clip)
            continue

        boundaries = [*starts, total_seconds]
        landmarks_pool = list(clip.get("new") or [])
        for shot_idx, shot in enumerate(shots):
            exact_s = round(boundaries[shot_idx + 1] - boundaries[shot_idx], 4)
            gen_d = max(int(minimum), min(15, int(math.ceil(exact_s - 1e-6))))
            if shot_idx == 0:
                entry = clip["entry"]
                reason = clip.get("split_reason") or ("opening" if clip_idx == 0 else entry)
                if reason == "continue":
                    reason = "duration_limit"
                elif reason == "cut":
                    reason = "hard_cut"
            else:
                entry = "cut"
                reason = "hard_cut"

            matching_new = []
            remaining_new = []
            for lm in landmarks_pool:
                if lm.get("p") == shot.get("p") or shot_idx == len(shots) - 1:
                    matching_new.append(lm)
                else:
                    remaining_new.append(lm)
            landmarks_pool = remaining_new

            sub_clip = {
                "d": gen_d,
                "entry": entry,
                "split_reason": reason,
                "shots": [{**shot, "t": 0}],
                "new": matching_new,
            }
            if abs(exact_s - gen_d) > 1e-6:
                sub_clip["trim_d"] = exact_s
            expanded.append(sub_clip)

        if clip_idx == 0 and isinstance(result.get("first_views"), list) and len(result["first_views"]) == len(shots):
            result["first_views"] = [result["first_views"][0]]

    result["clips"] = expanded
    return result


def rows(values, n, what):
    if any(len(row) != n or any(not text.strip() for text in row) for row in values):
        raise InvalidModelData(f"Each {what} needs {n} nonempty entries.")
    return values


def pick(items, index, what):
    if type(index) is not int or not 0 <= index < len(items):
        raise InvalidModelData(f"Invalid {what} index {index}.")
    return items[index]


def assemble(draft, with_opening, *, minimum=4, enforce_cut_splits=False):
    if enforce_cut_splits or any("split_reason" in c or "trim_d" in c for c in draft.get("clips", ())):
        draft = split_hard_cuts(draft, minimum=minimum)

    # The first H3 request has no 3-D guide. Store nominal axes for its shot metadata.
    views = {
        "front": [0, 1.55, 3.3],
        "reverse": [0, 1.55, -3.3],
        "left": [-3.3, 1.55, 0],
        "right": [3.3, 1.55, 0],
        "high": [0, 3.3, 1.6],
    }
    used = set()
    identities = []
    for id, kind, name, look in rows(draft["cast"], 4, "identity"):
        if kind not in ("person", "prop"):
            raise InvalidModelData("Identity kind must be person or prop.")
        color = identity_color("", used, vivid=True)
        used.add(color.lower())
        identities.append({"id": id, "kind": kind, "prompt_name": name, "appearance": look, "color": color})
    places = rows(draft["places"], 2, "setting")
    if len({row[0] for row in places}) != len(places):
        raise InvalidModelData("Use one distinct ID per physical setting.")
    segments = []
    for clip_idx, clip in enumerate(draft["clips"]):
        shots = []
        settings = []
        for shot in clip["shots"]:
            location, decoration = pick(places, shot["p"], "scene")
            if decoration not in settings:
                settings.append(decoration)
            ids = [pick(identities, i, "subject")["id"] for i in shot["who"]]
            if not shot["action"].strip():
                raise InvalidModelData("Each shot needs an action or visible state.")
            shots.append(
                {
                    "start_frame": math.floor(shot["t"] * FPS + 0.5),
                    "scene_id": location,
                    "identity_ids": ids,
                    "description": shot["action"],
                }
            )
        landmarks = [
            {
                "id": item["id"],
                "scene_id": pick(places, item["p"], "landmark scene")[0],
                "description": item["detail"],
            }
            for item in clip["new"]
        ]
        split_reason = clip.get("split_reason")
        entry = clip["entry"]
        if clip_idx > 0 and split_reason in CONTINUOUS_REASONS:
            entry = "continue"
        prompt_parts = [draft["look"], *(settings if clip_idx == 0 else ()), *(s["description"] for s in shots)]
        segment = {
            "duration": clip["d"],
            "entry_transition": entry,
            "shots": shots,
            "landmarks": landmarks,
            "prompt": " ".join(prompt_parts),
        }
        if split_reason:
            segment["split_reason"] = split_reason
        if clip.get("trim_d") is not None:
            trim_d = round(float(clip["trim_d"]), 4)
            if not (0 < trim_d <= clip["d"]) or round(trim_d * FPS) < 1:
                raise InvalidModelData("Clip trim_d must be positive and at most d seconds.")
            if abs(trim_d - clip["d"]) > 1e-6:
                segment["trim_duration"] = trim_d
        segments.append(segment)
    plan = valid_plan({"title": draft["title"], "identities": identities, "segments": segments})
    if with_opening:
        first = segments[0]
        if not draft["opening"].strip() or len(draft["first_views"]) != len(first["shots"]):
            raise InvalidModelData(
                "Supply a frame-zero still and one view direction per opening clip shot."
            )
        cast = [i for i in identities if i["id"] in first["shots"][0]["identity_ids"]]
        description = " ".join(
            [
                draft["look"],
                places[draft["clips"][0]["shots"][0]["p"]][1],
                draft["opening"],
                *(f"{i['prompt_name']}: {i['appearance']}" for i in cast),
            ]
        )
        cameras = [
            [
                {
                    "frame": shot["start_frame"],
                    "position": views[direction],
                    "target": [0, 1.15, 0],
                    "fov": 48,
                }
            ]
            for shot, direction in zip(first["shots"], draft["first_views"])
        ]
        first["prepared_opening"] = {"description": description, "cameras": cameras}
    return plan


def _validate_director_splits(story, raw):
    clips = raw.get("clips") or []
    if not any("split_reason" in c or "trim_d" in c for c in clips):
        return
    if _story_has_offscreen_reentry(story):
        has_cont = any(
            c.get("entry") == "continue" or c.get("split_reason") == "offscreen_reentry"
            for c in clips[1:]
        )
        if not has_cont:
            raise InvalidModelData(
                "When a primary subject completely leaves the frame/view and later re-enters, "
                "split into two consecutive clips during the off-screen interval with "
                "entry='continue' and split_reason='offscreen_reentry'."
            )


def plan(agent, story, *, with_opening=False, enforce_cut_splits=False):
    instructions = Path(__file__).with_name("instructions").joinpath("story.md").read_text(encoding="utf-8")
    minimum = getattr(agent, "min_clip_seconds", 4)
    instructions = instructions.replace("{min_clip_seconds}", str(minimum))
    schema = deepcopy(SCHEMA)
    schema["properties"]["clips"]["items"]["properties"]["d"] = {"type": "integer", "enum": list(range(minimum, 16))}
    if not with_opening:
        schema = record(
            {k: v for k, v in schema["properties"].items() if k not in ("opening", "first_views")}
        )
        instructions += "\nThe caller will plan a reference-conditioned opening separately."
    prompt = instructions + "\n\n" + story
    try:
        raw = agent._request("story-plan", prompt, schema, [], "low")
        _validate_director_splits(story, raw)
        return assemble(raw, with_opening, minimum=minimum, enforce_cut_splits=enforce_cut_splits)
    except (InvalidModelData, InvalidStructuredOutput) as exc:
        correction = f"\n\nThe storyboard failed local validation: {exc}. Return the corrected complete storyboard."
    raw = agent._request("story-plan", prompt + correction, schema, [], "low")
    _validate_director_splits(story, raw)
    return assemble(raw, with_opening, minimum=minimum, enforce_cut_splits=enforce_cut_splits)
