"""Retrieve preceding library images for this clip using local metadata and one visual selection."""
import json
import math
from pathlib import Path
import re

from PIL import Image, ImageDraw

from .appearance_db import find_forbidden_keys
from .stage_contracts import (
    FORBIDDEN_RETRIEVE_GEOMETRY_KEYS,
    InvalidModelData,
    validate_retrieval_output,
)


PROMPT = Path(__file__).with_name("instructions") / "retrieve.md"
VERSION = 2
STOP = frozenset("a an the and of in on to from with as it her his is at by into through same".split())
CHOICE = {
    "type": "object", "additionalProperties": False, "required": ["picks"],
    "properties": {"picks": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["tile", "use", "why"],
        "properties": {"tile": {"type": "integer"}, "use": {"type": "string", "enum": ["opening", "video", "both"]},
                       "why": {"type": "string"}}}}},
}


def _terms(text):
    tokens = set()
    for word in re.findall(r"[a-z0-9]+|[\u3400-\u9fff]+", text.lower()):
        if word[0].isascii():
            if word not in STOP:
                tokens.add(word)
        elif len(word) == 1:
            tokens.add(word)
        else:
            tokens.update(word[i:i+2] for i in range(len(word)-1))
    return tokens


def _targets(segment, world, identities, refs):
    primary = []
    shots = segment["shots"]
    query = " ".join(s.get("description", "") for s in shots).casefold()
    for shot in shots:
        primary.append(("scene", shot["scene_id"]))
        primary.extend(("identity", name) for name in shot.get("identity_ids", []))
        primary.extend(("identity", t["entity_id"]) for t in shot.get("tracks", []))
    # Older plans can predate the per-shot registry. Prefer explicitly named subjects;
    # spatially local modeled subjects are considered as lower-priority candidates too.
    for identity in identities:
        names = [identity["id"], identity.get("prompt_name", "")]
        if any(name and name.casefold() in query for name in names):
            primary.append(("identity", identity["id"]))
    scenes = {s["scene_id"] for s in shots}
    adjacent = []
    for link in world.get("connections", []):
        if link.get("kind") in ("passage", "shared_exterior") and {link["from_scene"], link["to_scene"]} & scenes:
            adjacent.extend(("scene", name) for name in (link["from_scene"], link["to_scene"]) if name not in scenes)
    if any("identity_ids" not in s for s in shots):
        adjacent.extend(("identity", e["id"]) for e in world.get("entities", [])
                        if e.get("scene_id") in scenes and e.get("kind") in ("person", "prop"))
        if not any(kind == "identity" for kind, _ in primary + adjacent):
            adjacent.extend((r["kind"], r["target_id"]) for r in reversed(refs) if r["kind"] == "identity")
    # Supplied seed names can predate or differ from generated model IDs.
    adjacent.extend((r["kind"], r["target_id"]) for r in refs if r["id"].startswith("seed-"))
    return list(dict.fromkeys(primary)), [key for key in dict.fromkeys(adjacent) if key not in primary]


def candidates(references, segment, world, identities, transition, *, limit=9):
    primary, secondary = _targets(segment, world, identities, references)
    groups = {key: [] for key in primary + secondary}
    query = _terms(segment.get("prompt", "") + " " + " ".join(s.get("description", "") for s in segment["shots"]))
    for index, ref in enumerate(references):
        group = groups.get((ref["kind"], ref["target_id"]))
        if group is None:
            continue
        tags = _terms(ref.get("view", "") + " " + ref.get("reason", ""))
        view = _terms(ref.get("view", ""))
        weight = len(tags & query) / math.sqrt(max(1, len(tags)))
        age = (index + 1) / max(len(references), 1)
        weight += age * (1.2 if transition == "continue" else .35)
        group.append((weight, view, index, ref))
    chosen = []
    for group in groups.values():
        if group and len(chosen) < limit:
            chosen.append(max(group, key=lambda row: (row[0], row[2])))
    # Fill remaining tiles with complementary views/timepoints of visible subjects.
    while len(chosen) < limit:
        options = []
        chosen_ids = {row[3]["id"] for row in chosen}
        for key in primary:
            prior = [row for row in chosen if (row[3]["kind"], row[3]["target_id"]) == key]
            if len(prior) >= 3:
                continue
            for row in groups[key]:
                weight, view, index, ref = row
                if ref["id"] in chosen_ids:
                    continue
                overlap = max((len(view & other[1])/max(1,len(view | other[1])) for other in prior), default=0)
                duplicate_clip = any(ref.get("source") and ref["source"] == other[3].get("source") for other in prior)
                diversity = weight - 1.5*overlap - .65*duplicate_clip - len(prior)
                options.append((diversity, index, row))
        if not options:
            break
        chosen.append(max(options, key=lambda entry: entry[:2])[2])
    return [row[3] for row in chosen]


def _limits(transition, purpose):
    if purpose not in ("prepare", "rebuild"):
        raise ValueError("Unknown reference retrieval purpose.")
    return {"opening": 0 if purpose == "rebuild" or transition == "continue" else 4,
            "video": 0 if purpose != "rebuild" and transition == "opening" else 8}


def _query(segment, transition, purpose, repair):
    shots = [[s["scene_id"], s.get("identity_ids", []), s.get("description", "")] for s in segment["shots"]]
    query = {"purpose": purpose, "transition": transition, "limits": _limits(transition, purpose), "shots": shots}
    if repair:
        if isinstance(repair, str):
            query["repair"] = repair[:800]
        else:
            review = repair.get("review", repair)
            query["repair"] = [x.get("description", "")[:240] for x in review.get("issues", [])[:5]]
    return query


def _sheet(source, refs, home):
    path = home / "reference-candidates.jpg"
    columns = min(3, len(refs))
    rows = math.ceil(len(refs)/columns)
    width, height = 512//columns, min(196, 512//rows)
    image = Image.new("RGB", (columns*width, rows*height), "#16181c")
    draw = ImageDraw.Draw(image)
    for i, ref in enumerate(refs):
        x, y = (i%columns)*width, (i//columns)*height
        with Image.open(source / ref["file"]) as frame:
            frame.thumbnail((width-2, height-16), Image.Resampling.LANCZOS)
            image.paste(frame, (x+(width-frame.width)//2, y+15+(height-16-frame.height)//2))
        draw.text((x+3,y+1), str(i+1),fill="white")
    image.save(path, quality=88)
    return path


def selected_sheet(source, refs, home):
    """Number selected references in the order passed to the geometry stage."""
    if not refs:
        return []
    home = Path(home) / "selected"
    home.mkdir(parents=True, exist_ok=True)
    return [_sheet(Path(source), refs, home)]


def _resolve(answer, pool, limits):
    validate_retrieval_output(answer)
    if "picks" not in answer:
        raise InvalidModelData("Reference retrieval must return only 'picks'.")
    roles = {"opening": [], "video": []}
    ids = set()
    for pick in answer["picks"]:
        i = pick["tile"]
        if type(i) is not int or not 1 <= i <= len(pool) or i in ids or not pick["why"].strip():
            raise InvalidModelData("Reference retrieval must pick distinct known tiles with reasons.")
        ids.add(i)
        use = list(roles) if pick["use"] == "both" else [pick["use"]]
        for role in use:
            if role not in roles or len(roles[role]) >= limits[role]:
                raise InvalidModelData("Reference retrieval exceeded a role or its capacity.")
            roles[role].append({"reference_id": pool[i-1]["id"], "reason": pick["why"]})
    return validate_retrieval_output({**roles, "selected": [pool[item["tile"]-1] for item in answer["picks"]]})


def _unique_identity_sources(pool, query):
    """Confirmed crops with one choice per requested ID need no visual ranking."""
    if query.get("repair") or not pool or not all(s[1] for s in query["shots"]):
        return None
    visible = {eid for _, ids, _ in query["shots"] for eid in ids}
    opening = set(query["shots"][0][1])
    ids = [r["target_id"] for r in pool]
    if len(set(ids)) != len(ids) or set(ids) != visible:
        return None
    picks = []
    limits = query["limits"]
    for tile, ref in enumerate(pool, 1):
        if ref["kind"] != "identity" or not ref.get("source") or type(ref.get("frame")) is not int:
            return None
        roles = []
        if limits["opening"] and ref["target_id"] in opening:
            roles.append("opening")
        if limits["video"]:
            roles.append("video")
        if roles:
            picks.append({"tile": tile, "use": "both" if len(roles) == 2 else roles[0],
                          "why": f"Only confirmed appearance crop for {ref['target_id']} in the requested shot."})
    if any(sum(p["use"] in (role, "both") for p in picks) > capacity for role, capacity in limits.items()):
        return None
    return {"picks": picks}


def retrieve(agent, source, references, segment, world, identities, cache_dir, *, transition, purpose="prepare", repair=None):
    """Select from caller-supplied, already accepted records. Cache a valid result per attempt."""
    from .pipeline import write
    source, home = Path(source), Path(cache_dir)
    home.mkdir(parents=True, exist_ok=True)
    refs = [ref for ref in references if (source / ref["file"]).is_file()]
    pool = candidates(refs, segment, world, identities, transition)
    query = _query(segment, transition, purpose, repair)
    rows = [[r["kind"], r["target_id"], r.get("view", "")[:145], r.get("reason", "")[:180]] for r in pool]
    instructions = PROMPT.read_text(encoding="utf-8")
    signature = {"version": VERSION, "query": query, "instructions": instructions,
                 "assets": [[ref["id"], ref["file"], (source/ref["file"]).stat().st_mtime_ns,
                             ref.get("source"), ref.get("frame"), row]
                            for ref, row in zip(pool, rows)]}
    cache = home / "retrieval.json"
    if cache.is_file():
        try:
            prior = json.loads(cache.read_text(encoding="utf-8"))
            if isinstance(prior, dict) and prior.get("signature") == signature:
                if not ({"signature", "answer"} <= set(prior.keys()) <= {"signature", "answer", "opening", "video"}):
                    raise InvalidModelData("Cached retrieval contains unexpected keys.")
                if find_forbidden_keys(prior.get("answer"), FORBIDDEN_RETRIEVE_GEOMETRY_KEYS):
                    raise InvalidModelData("Cached retrieval answer contains forbidden geometry keys.")
                extras = {k: prior[k] for k in ("opening", "video") if k in prior}
                if extras and find_forbidden_keys(extras, FORBIDDEN_RETRIEVE_GEOMETRY_KEYS):
                    raise InvalidModelData("Cached retrieval contains forbidden geometry keys.")
                return _resolve(prior["answer"], pool, query["limits"])
        except (ValueError, KeyError, TypeError):
            pass
    answer = _unique_identity_sources(pool, query) if pool else {"picks": []}
    if answer is None:
        sheet = _sheet(source, pool, home)
        prompt = instructions + "\n" + json.dumps({**query, "numbered_rows": rows},
                                                 ensure_ascii=False, separators=(",", ":"))
        answer = agent._request("retrieve", prompt, CHOICE, [sheet], "low")
    result = _resolve(answer, pool, query["limits"])
    write(cache, {"signature": signature, "answer": answer, "opening": result["opening"], "video": result["video"]})
    return result
