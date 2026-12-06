"""Locate corresponding visible features in a guide and its photoreal opening."""

import json
from pathlib import Path

from .pipeline import read, write


def locate(agent, guide, photo, judgement, directory):
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    cache = directory / "correspondences.json"
    if cache.is_file():
        return read(cache)
    point = {"type": "array", "items": {"type": "number"}}
    pair = {"type": "object", "properties": {
        "name": {"type": "string"}, "guide": point, "image": point},
        "required": ["name", "guide", "image"], "additionalProperties": False}
    schema = {"type": "object", "properties": {
        "registerable": {"type": "boolean"}, "reason": {"type": "string"},
        "points": {"type": "array", "items": pair}},
        "required": ["registerable", "reason", "points"], "additionalProperties": False}
    instructions = (
        "Image 1 is a white-model guide. Image 2 is a proposed finished photo. Match actual visible "
        "features for small 2D registration. First decide if the two already depict the same major "
        "subjects with the same visible faces, facing, rough viewpoint, depth order and principal "
        "landmarks. The proportions of visible faces or size may vary. A missing subject, a front/rear "
        "or left/right reversal, a different visible face, or a materially different viewpoint needs "
        "a new render; set registerable=false. Do not invent correspondences for missing features. "
        "If registerable, return about 10–20 reliable, distinct, well-spread pairs. For each pair "
        "measure one precise identifiable feature on each image independently: [x,y] in percent of "
        "the entire canvas from the top left. Prefer extremities along the subject silhouette, front "
        "and rear contacts on the floor, visible face junctions, left/right top corners and the outline "
        "of distinct components. Also measure corresponding background features on both sides and "
        "at different heights, including crest, horizon, wall or floor intersections and edges. "
        "If a contour meets the frame edge in both, use that intersection. Do not assign matching "
        "coordinates just to keep landmarks fixed. Distinguish near/far corners. Name each pair so "
        "a human can verify it. The prior check listed these differences: "
        + json.dumps(judgement["observation"], ensure_ascii=False))
    answer = agent._request("opening-landmarks", instructions, schema, [Path(guide), Path(photo)], "high")
    write(cache, answer)
    return answer
