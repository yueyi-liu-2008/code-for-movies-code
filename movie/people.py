"""Bindings between identities, proxy colors, appearance stills and shot timelines."""

from .appearance_db import (
    appearance_to_people_list,
    build_appearance_db,
    resolve_identity_color,
    resolve_prompt_name,
)
from .media import FPS


def prompt_name(entity, appearance=None):
    return resolve_prompt_name(entity, appearance=appearance)


def modeled_people(world, plan, *, appearance=None):
    """Find the people represented in each shot's simulation."""
    return _modeled_identities(world, plan, kind="person", appearance=appearance)


def modeled_props(world, plan, *, appearance=None):
    """Find the props represented in each shot's simulation."""
    return _modeled_identities(world, plan, kind="prop", appearance=appearance)


def _modeled_identities(world, plan, kind, *, appearance=None):
    shots = plan["shots"]
    entities = {entity["id"]: entity for entity in world["entities"] if entity["kind"] == kind}
    if kind == "prop":
        identified = {entity_id for shot in shots for entity_id in shot.get("identity_ids", [])}
        identified.update(track["entity_id"] for shot in shots for track in shot.get("tracks", []))
        entities = {entity_id: entities[entity_id] for entity_id in entities if entity_id in identified}
    modeled = {
        entity_id: {
            "id": entity_id,
            "prompt_name": prompt_name(entity, appearance=appearance),
            "color": resolve_identity_color(entity, appearance) or "",
            "dynamic_scenes": [],
        }
        for entity_id, entity in entities.items()
    }
    for number, shot in enumerate(shots, start=1):
        end_frame = shots[number]["start_frame"] if number < len(shots) else plan["duration"] * FPS
        tracks = {track["entity_id"]: track for track in shot.get("tracks", [])}
        visible_ids = shot.get("identity_ids") if kind == "prop" else None
        for entity_id, entry in modeled.items():
            track = tracks.get(entity_id)
            if visible_ids is None:
                visible = entities[entity_id]["scene_id"] == shot["scene_id"]
            else:
                visible = entity_id in visible_ids
            if track is None and not visible:
                continue
            action = (track.get("action") or "").strip() if track else ""
            entry["dynamic_scenes"].append({
                "scene_id": shot["scene_id"], "shot": number,
                "start_frame": shot["start_frame"], "end_frame": end_frame,
                "action": action or shot["description"],
            })
    return [entry for entry in modeled.values() if entry["dynamic_scenes"]]


def appearance_library(world, references, history, identities=(), *, appearance=None):
    """Include story identities as well as subjects established by footage."""
    db = build_appearance_db(
        world=world,
        references=references,
        history=history,
        identities=identities,
        existing=appearance,
    )
    return appearance_to_people_list(db)
