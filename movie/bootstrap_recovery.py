"""Compile recoverable native observations without treating storyboard text as film evidence."""

import math
from pathlib import Path

from .pipeline import EMPTY_WORLD, InvalidModelData, valid_review


def observed_review(response, context):
    from .bootstrap_agent import _camera_plan, _decode, _inventory, _registered_ids, expand

    lines = response.get("lines")
    if not isinstance(lines, list) or not lines:
        raise InvalidModelData("First-world construction lacks any complete filmed observations.")
    notes = []
    kept = []
    for line in lines:
        if not isinstance(line, str) or not line.strip():
            continue
        try:
            _decode({"lines": [line]}, require_observations=False)
        except InvalidModelData:
            # Optional rows cannot supply missing scene extents, entities, views or ending.
            code = line.split()[0]
            if code not in {"I", "P", "T", "L", "R"}:
                raise
            notes.append(f"Ignored a malformed optional {code} row.")
            continue
        kept.append(line)

    data = _decode({"lines": kept}, require_observations=False)
    frames = set(context["evidence"]["sampled_frames"])
    last = context["evidence"]["frame_count"] - 1
    if not data["views"] or not any(v[0] == 0 for v in data["views"]):
        raise InvalidModelData("First-world construction lacks a measured camera at frame 0.")
    answer = _registered_ids(data, context)
    answer["views"].sort(key=lambda v: v[0])
    answer["cuts"] = [v[0] for v in answer["views"][1:]]
    core = {r[0] for r in answer["entities"]}
    people = {r[0]: r[1] for r in answer["entities"] if r[2] == "person"}
    entity_scenes = {r[0]: r[1] for r in answer["entities"]}
    scenes = {r["id"] for r in answer["scenes"]}
    for view in answer["views"]:
        if view[1] in scenes:
            # The shell is created from S, so a V naming the scene itself targets the measured envelope.
            view[1] += "_shell"
        if len(view) == 11:
            foreground = view[-1].partition(":")[0]
            if foreground not in people or people[foreground] != entity_scenes.get(view[1]):
                view.pop()
                notes.append("Omitted a foreground qualifier without a same-scene shoulder; kept the measured primary camera.")
    refs = []
    for row in answer["refs"]:
        if row[0] not in core | scenes or row[1] not in frames:
            notes.append(f"Omitted unbound reference {row[0]} at frame {row[1]}.")
            continue
        if len(row) == 7:
            x, y, w, h = row[3:]
            if not all(math.isfinite(n) for n in (x, y, w, h)):
                raise InvalidModelData("Nonfinite first-world reference crop.")
            # Some observations include the off-screen edge of a cropped object. Clip intersecting
            # normalized boxes; an unrecognizable coordinate system is never inferred as pixels.
            if not (-0.25 <= x <= 1 and -0.25 <= y <= 1 and 0 < w <= 1.25 and 0 < h <= 1.25):
                raise InvalidModelData(f"Invalid normalized crop for {row[0]}.")
            left, top = max(0, x), max(0, y)
            right, bottom = min(1, x + w), min(1, y + h)
            if right <= left or bottom <= top:
                raise InvalidModelData(f"Reference crop for {row[0]} lies outside the film.")
            if left != x or top != y or right < x + w or bottom < y + h:
                row[3:] = [left, top, right - left, bottom - top]
                notes.append(f"Clipped {row[0]}'s observed crop to the film boundaries.")
        refs.append(row)
    answer["refs"] = refs
    if not answer.get("state"):
        # A partial program must still cover the film. A detector candidate is not an observed cut,
        # but an unresolved candidate prevents using a truncated answer to assert a continuous shot.
        tolerance = context.get("cut_tolerance_frames", 12)
        for cut in context["evidence"].get("detected_cut_candidates", []):
            if not any(abs(cut - f) <= tolerance for f in answer["cuts"]):
                raise InvalidModelData("Incomplete first-world observations leave a candidate cut unreviewed.")
        end_views = [r[2] for r in refs if r[1] == last and last in frames]
        if not end_views:
            raise InvalidModelData(
                "First-world construction lacks an observed ending or a description on the final film frame."
            )
        answer["state"] = f"Final frame {last}. " + " ".join(end_views)
        notes.append(f"Reused the existing visual descriptions on final frame {last} for the ending.")
    review = expand(_inventory(answer, context), context)
    review["observed_camera_plan"] = _camera_plan(answer, review, context["evidence"])
    valid_review(
        review,
        frames,
        context.get("world", EMPTY_WORLD),
        context["plan"],
        context["evidence"]["frame_count"],
        known_identities=set(),
        identities=context.get("identities", []),
    )
    review["geometry_program"] = list(lines)
    if notes or answer.get("recovery"):
        review["geometry_recovery"] = notes + answer.get("recovery", [])
    return review, answer


def request_or_replay(agent, request, schema, sheets, context, compile_response):
    """Repair a previously returned program for this exact image set before spending again."""
    from . import model_budget

    repair = context.get("validation_error")
    if repair:
        indexes = [i for i, p in enumerate(sheets, 1) if Path(p).name == "first-detail.jpg"]
        key = model_budget.request_key("build-first-world", request, schema, sheets, "high", indexes)
        previous = model_budget.replay(model_budget.directory(agent), "build-first-world", key)
        if previous is not None:
            try:
                return compile_response(previous)
            except InvalidModelData:
                pass
        request += "\nCorrect the observed construction: " + str(repair)[:450]
    return compile_response(agent._request("build-first-world", request, schema, sheets, "high"))
