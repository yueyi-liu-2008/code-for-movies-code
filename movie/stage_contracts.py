"""Explicit 5-role multi-agent contract registry and stage-isolation validators."""

from __future__ import annotations

from .appearance_db import (
    FORBIDDEN_APPEARANCE_GEOMETRY_KEYS,
    FORBIDDEN_WORLD_APPEARANCE_KEYS,
    find_forbidden_keys,
)


class InvalidModelData(ValueError):
    """Raised when an agent payload or model artifact violates schema or stage contracts."""


FORBIDDEN_RETRIEVE_GEOMETRY_KEYS = FORBIDDEN_APPEARANCE_GEOMETRY_KEYS | frozenset(
    {"scenes", "entities", "regions", "links", "openings", "assets", "setup", "world"}
)


AGENT_ROLES: dict[str, dict] = {
    "story_director": {
        "name": "Story / Director",
        "modules": ("movie.story_agent",),
        "stages": ("story-plan", "plan"),
        "owned_artifacts": ("plan.json",),
        "allowed_outputs": (
            "title",
            "look",
            "cast",
            "places",
            "clips",
            "opening",
            "first_views",
            "identities",
            "segments",
        ),
        "forbidden_output_keys": frozenset(),
    },
    "appearance_curator": {
        "name": "Appearance Curator",
        "modules": ("movie.reference_agent", "movie.appearance_db", "movie.people"),
        "stages": ("retrieve",),
        "owned_artifacts": ("appearance.json", "references.json", "people.json", "retrieval.json"),
        "allowed_outputs": ("picks", "opening", "video", "selected"),
        "forbidden_output_keys": FORBIDDEN_RETRIEVE_GEOMETRY_KEYS,
    },
    "structural_modeler": {
        "name": "Structural White-Box Modeler",
        "modules": (
            "movie.bootstrap_agent",
            "movie.extend_agent",
            "movie.build_agent",
            "movie.structure_geometry",
            "movie.shape_feedback",
            "movie.environment_detail",
            "movie.outdoor_detail",
            "movie.subject_geometry",
            "movie.vehicle_geometry",
        ),
        "stages": ("build-first-world", "extend-world", "geometry-contour"),
        "owned_artifacts": ("world.json", "staging-geometry.json"),
        "allowed_outputs": (
            "scenes",
            "entities",
            "connections",
            "granularity",
            "setup",
            "lines",
            "regions",
            "links",
            "openings",
            "assets",
            "parts",
            "description",
        ),
        "forbidden_output_keys": FORBIDDEN_WORLD_APPEARANCE_KEYS,
    },
    "shot_blocking_camera": {
        "name": "Shot Blocking & Camera",
        "modules": (
            "movie.block_agent",
            "movie.opening_camera",
            "movie.opening_alignment",
            "movie.opening_layers",
            "movie.opening_landmarks",
            "movie.opening_seed",
            "movie.opening_recovery",
            "movie.camera_clearance",
            "movie.camera_moves",
            "movie.camera_retarget",
            "movie.vehicle_camera",
            "movie.guide_repair",
            "movie.proxy_physics",
            "movie.proxy_visual_review",
            "movie.mujoco_engine",
            "movie.mujoco_agent",
            "movie.prompt_refine",
        ),
        "stages": (
            "block-shots",
            "prepare",
            "opening-camera-features",
            "opening-composition",
            "opening-photo-layers",
            "opening-photo-integrity",
            "opening-landmarks",
            "proxy-visual-review",
            "mujoco-director",
            "prompt-refine",
        ),
        "owned_artifacts": (
            "shots",
            "opening-frame.png",
            "proxy.mp4",
            "screen-guidance.json",
            "opening-camera.json",
            "proxy-physics.json",
            "proxy-visual-review.json",
            "mujoco-director.json",
            "prompt-refined.json",
        ),
        "allowed_outputs": ("shots", "opening", "duration", "prompt", "setup", "opening_frame", "references"),
        "forbidden_output_keys": FORBIDDEN_WORLD_APPEARANCE_KEYS,
    },
    "continuity_review": {
        "name": "Continuity & Visual Review",
        "modules": (
            "movie.visual_verdict",
            "movie.spatial_review",
            "movie.review_delta",
            "movie.rebuild",
            "movie.rebuild_delta",
        ),
        "stages": ("review-verdict", "review", "rebuild-fit"),
        "owned_artifacts": (
            "review.json",
            "grade.json",
            "candidate-world.json",
            "rebuild-observations.json",
        ),
        "allowed_outputs": (
            "observed_cuts",
            "issues",
            "observations",
            "scene_updates",
            "entity_updates",
            "connection_updates",
            "reference_candidates",
            "cuts",
            "at",
            "fix",
            "fact",
            "diff",
            "extra",
            "prop",
            "alignment",
            "deep",
            "points",
            "supports",
            "note",
        ),
        "forbidden_output_keys": FORBIDDEN_WORLD_APPEARANCE_KEYS,
    },
}


STAGE_CONTRACTS: dict[str, dict] = {
    stage: {
        "role": role_key,
        "role_name": spec["name"],
        "modules": spec["modules"],
        "owned_artifacts": spec["owned_artifacts"],
        "allowed_outputs": spec["allowed_outputs"],
        "forbidden_output_keys": spec["forbidden_output_keys"],
    }
    for role_key, spec in AGENT_ROLES.items()
    for stage in spec["stages"]
}


def role_for_stage(stage: str) -> str:
    """Return the specialized role key owning `stage`."""
    if stage not in STAGE_CONTRACTS:
        raise ValueError(f"Unknown pipeline stage: {stage!r}")
    return STAGE_CONTRACTS[stage]["role"]


def assert_pure_geometry_payload(payload, *, label: str = "Geometry payload"):
    """Ensure a geometry/setup/world payload contains zero appearance keys."""
    hits = find_forbidden_keys(payload, FORBIDDEN_WORLD_APPEARANCE_KEYS)
    if hits:
        sample = ", ".join(path for path, _ in hits[:5])
        raise InvalidModelData(f"{label} must not contain appearance keys ({sample}).")
    return payload


def validate_retrieval_output(result):
    """Ensure Appearance Curator retrieval output contains zero geometry keys or unknown fields."""
    if not isinstance(result, dict):
        raise InvalidModelData("Reference retrieval output must be a JSON object.")
    hits = find_forbidden_keys(result, FORBIDDEN_RETRIEVE_GEOMETRY_KEYS)
    if hits:
        sample = ", ".join(path for path, _ in hits[:5])
        raise InvalidModelData(f"Reference retrieval must not contain geometry keys ({sample}).")
    if "picks" in result:
        if set(result.keys()) != {"picks"} or not isinstance(result["picks"], list):
            raise InvalidModelData("Reference retrieval raw answer must contain only 'picks'.")
        for pick in result["picks"]:
            if not isinstance(pick, dict) or set(pick.keys()) != {"tile", "use", "why"}:
                raise InvalidModelData("Each reference pick must contain only tile, use, and why.")
        return result
    if set(result.keys()) != {"opening", "video", "selected"}:
        raise InvalidModelData(
            "Reference retrieval result must contain only opening, video, and selected."
        )
    for key in ("opening", "video", "selected"):
        if not isinstance(result[key], list):
            raise InvalidModelData(f"Reference retrieval field {key!r} must be a list.")
    for key in ("opening", "video"):
        for item in result[key]:
            if not isinstance(item, dict) or set(item.keys()) != {"reference_id", "reason"}:
                raise InvalidModelData(
                    f"Reference retrieval {key} items must contain only reference_id and reason."
                )
    for item in result["selected"]:
        if not isinstance(item, dict):
            raise InvalidModelData("Reference retrieval selected items must be reference objects.")
    return result
