"""Build any missing set once, then block the new shots in that set."""

import hashlib
import json
from pathlib import Path

from .appearance_db import find_forbidden_keys
from .pipeline import (
    FORBIDDEN_RETRIEVE_GEOMETRY_KEYS,
    InvalidModelData,
    assert_pure_geometry_payload,
    overlay,
    read,
    valid_world,
    write,
)


def _missing_landmarks(segment, staging):
    modeled = {(e["scene_id"], e["id"]) for e in staging["entities"] if e["parts"]}
    return [item for item in segment.get("landmarks", []) if (item["scene_id"], item["id"]) not in modeled]


def _complete(segment, staging):
    if _missing_landmarks(segment, staging):
        return False
    architecture = {
        e["scene_id"] for e in staging["entities"] if e["kind"] == "architecture" and e["parts"]
    }
    modeled = {e["id"] for e in staging["entities"] if e["parts"]}
    for shot in segment["shots"]:
        if shot["scene_id"] not in architecture or set(shot.get("identity_ids", [])) - modeled:
            return False
    try:
        valid_world(staging, connected=True)
    except InvalidModelData:
        return False
    return True


def _build(agent, context, images):
    from .extend_agent import extend

    segment = context["segment"]
    world = context["world"]
    if _complete(segment, world):
        return {"scenes": [], "entities": [], "connections": []}, world

    checkpoint = context.get("_geometry_checkpoint")
    fingerprint = None
    if checkpoint:
        checkpoint = Path(checkpoint)
        inputs = [
            world,
            segment,
            context["identities"],
            context.get("review"),
            context.get("reference_candidates"),
        ]
        fingerprint = hashlib.blake2s(
            json.dumps(inputs, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        if checkpoint.is_file():
            cached = read(checkpoint)
            if cached.get("input") == fingerprint:
                setup = cached["setup"]
                staging = overlay(world, setup, identities=context["identities"])
                if _complete(segment, staging):
                    return setup, staging

    setup = extend(agent, {**context, "missing_landmarks": _missing_landmarks(segment, world)}, images)
    staging = valid_world(overlay(world, setup, identities=context["identities"]), connected=True)
    if not _complete(segment, staging):
        raise InvalidModelData(
            "Build every scripted region, visible identity and named prop before blocking."
        )
    if checkpoint:
        write(checkpoint, {"input": fingerprint, "setup": setup})
    return setup, staging


def prepare(agent, context, images):
    from .block_agent import block
    from .camera_clearance import clear_shots
    from .structure_geometry import refine_structures

    if "retrieval" in context and context["retrieval"] is not None:
        hits = find_forbidden_keys(context["retrieval"], FORBIDDEN_RETRIEVE_GEOMETRY_KEYS)
        if hits:
            sample = ", ".join(path for path, _ in hits[:5])
            raise InvalidModelData(f"Retrieval context must not contain geometry keys ({sample}).")
    setup, staging = _build(agent, context, images)
    granularity = context.get("granularity") or staging.get("granularity", "medium")
    detailed = refine_structures(staging, granularity=granularity, shots=context["segment"]["shots"])
    edits = {e["id"]: e for e in setup["entities"]}
    for old, new in zip(staging["entities"], detailed["entities"]):
        if old != new:
            edits[new["id"]] = new
    setup = {**setup, "entities": list(edits.values())}
    assert_pure_geometry_payload(setup, label="build_agent.prepare setup")
    staging = detailed
    shots, opening = block(agent, context, staging, images)
    clear_shots(shots, staging, continued=context.get("entry_transition") == "continue")
    segment = context["segment"]
    selection = context["retrieval"]
    return {
        "duration": segment["duration"],
        "prompt": segment["prompt"],
        "shots": shots,
        "setup": setup,
        "opening_frame": {
            "description": opening,
            "reference_ids": [item["reference_id"] for item in selection["opening"]],
        },
        "references": selection["video"],
    }
