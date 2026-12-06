"""Appearance-only database: identity attributes, colors, prompt names, and reference metadata."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

APPEARANCE_DB_VERSION = 1
FORBIDDEN_WORLD_APPEARANCE_KEYS = frozenset({"color", "appearance", "prompt_name", "texture", "textures"})
FORBIDDEN_APPEARANCE_GEOMETRY_KEYS = frozenset({"parts", "position", "yaw", "size", "enclosure", "connections"})
DEFAULT_COLORS = (
    "#e03460",
    "#338bed",
    "#30b771",
    "#e9a02b",
    "#ab55db",
    "#23aab0",
    "#df5940",
    "#9cb62d",
    "#6549e7",
    "#a4683e",
)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _pick_color(color: str | None, used: set[str], *, vivid: bool = True) -> str:
    raw = (color or "").strip()
    normalized = raw.lower()
    excluded = used | {"#ffffff", "#000000"}
    if normalized not in excluded and re.fullmatch(r"#[0-9a-f]{6}", normalized):
        rgb = [int(normalized[i : i + 2], 16) for i in (1, 3, 5)]
        if not vivid or max(rgb) - min(rgb) >= 48:
            return raw
    for candidate in DEFAULT_COLORS:
        if candidate.lower() not in excluded:
            return candidate
    offset = len(excluded)
    while True:
        candidate = f"#{(0x97A7EF * offset) % (1 << 24):06x}"
        rgb = [int(candidate[i : i + 2], 16) for i in (1, 3, 5)]
        if candidate not in excluded and (not vivid or max(rgb) - min(rgb) >= 48):
            return candidate
        offset += 1


def find_forbidden_keys(obj, forbidden_keys: frozenset[str] | set[str], prefix: str = "$") -> list[tuple[str, str]]:
    """Recursively locate any forbidden dictionary keys inside nested dicts/lists."""
    hits: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            path = f"{prefix}.{key}"
            if key in forbidden_keys:
                hits.append((path, key))
            hits.extend(find_forbidden_keys(value, forbidden_keys, path))
    elif isinstance(obj, list):
        for index, item in enumerate(obj):
            hits.extend(find_forbidden_keys(item, forbidden_keys, f"{prefix}[{index}]"))
    return hits


def _strip_keys(obj, forbidden_keys: frozenset[str] | set[str]):
    if isinstance(obj, dict):
        return {
            key: _strip_keys(value, forbidden_keys)
            for key, value in obj.items()
            if key not in forbidden_keys
        }
    if isinstance(obj, list):
        return [_strip_keys(item, forbidden_keys) for item in obj]
    return copy.deepcopy(obj)


def assert_pure_world(world: dict) -> dict:
    """Validate that world contains no appearance, color, prompt_name, or texture keys."""
    hits = find_forbidden_keys(world, FORBIDDEN_WORLD_APPEARANCE_KEYS)
    if hits:
        sample = ", ".join(path for path, _ in hits[:5])
        raise ValueError(f"Pure-geometry world must not contain appearance keys ({sample}).")
    return world


def validate_appearance_db(db: dict) -> dict:
    """Validate canonical appearance.json v1 structure and forbid 3D geometry keys."""
    if not isinstance(db, dict):
        raise ValueError("Appearance DB must be a JSON object.")
    if db.get("version") != APPEARANCE_DB_VERSION:
        raise ValueError(f"Unsupported appearance DB version: {db.get('version')!r}.")
    hits = find_forbidden_keys(db, FORBIDDEN_APPEARANCE_GEOMETRY_KEYS)
    if hits:
        sample = ", ".join(path for path, _ in hits[:5])
        raise ValueError(f"Appearance DB must not contain 3D geometry keys ({sample}).")
    identities = db.get("identities")
    if not isinstance(identities, dict):
        raise ValueError("Appearance DB 'identities' must be a mapping keyed by entity ID.")
    for eid, record in identities.items():
        if not isinstance(record, dict) or record.get("id") != eid:
            raise ValueError(f"Appearance record for {eid!r} must be a dict with matching 'id'.")
        if record.get("kind") not in ("person", "prop"):
            raise ValueError(f"Appearance record {eid!r} must have kind 'person' or 'prop'.")
        if not isinstance(record.get("prompt_name"), str):
            raise ValueError(f"Appearance record {eid!r} needs a string 'prompt_name'.")
        color = record.get("identity_color")
        if not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            raise ValueError(f"Appearance record {eid!r} needs a #rrggbb 'identity_color'.")
        if not isinstance(record.get("appearance"), str):
            raise ValueError(f"Appearance record {eid!r} needs a string 'appearance'.")
        if not isinstance(record.get("appearance_refs"), list) or not isinstance(record.get("dynamic_scenes"), list):
            raise ValueError(f"Appearance record {eid!r} needs list 'appearance_refs' and 'dynamic_scenes'.")
    scenes = db.get("scenes")
    if scenes is not None:
        if not isinstance(scenes, dict):
            raise ValueError("Appearance DB 'scenes' must be a mapping keyed by scene ID.")
        for sid, record in scenes.items():
            if not isinstance(record, dict) or record.get("id") != sid:
                raise ValueError(f"Scene appearance record for {sid!r} must be a dict with matching 'id'.")
            if not isinstance(record.get("appearance"), str) or not isinstance(record.get("appearance_refs"), list):
                raise ValueError(f"Scene appearance record {sid!r} needs 'appearance' and 'appearance_refs'.")
    return db


def _clean_refs(refs) -> list[dict]:
    cleaned = []
    for ref in refs or ():
        if isinstance(ref, dict):
            cleaned.append(_strip_keys(ref, FORBIDDEN_APPEARANCE_GEOMETRY_KEYS))
    return cleaned


def _existing_identities_map(existing) -> dict[str, dict]:
    if isinstance(existing, dict):
        source = existing.get("identities", existing) if "identities" in existing else existing
        if isinstance(source, dict):
            return {k: dict(v) for k, v in source.items() if isinstance(v, dict)}
    elif isinstance(existing, (list, tuple)):
        return {str(v["id"]): dict(v) for v in existing if isinstance(v, dict) and v.get("id")}
    return {}


def build_appearance_db(
    world=None,
    references=(),
    history=None,
    identities=(),
    existing=None,
    *,
    scenes=(),
    initial_colors=None,
) -> dict:
    """Build canonical appearance.json v1 without any 3D geometry keys."""
    world = world or {}
    history = history or {}
    initial_colors = initial_colors or {}
    by_target_identity: dict[str, list[dict]] = {}
    by_target_scene: dict[str, list[dict]] = {}
    seed_colors = dict(initial_colors)
    for ref in _clean_refs(references):
        target_id = ref.get("target_id")
        if not target_id:
            continue
        if ref.get("kind") == "scene":
            by_target_scene.setdefault(target_id, []).append(ref)
        else:
            by_target_identity.setdefault(target_id, []).append(ref)
            if ref.get("identity_color") and target_id not in seed_colors:
                seed_colors[target_id] = ref["identity_color"]

    existing_map = _existing_identities_map(existing)
    plan_map = {item["id"]: dict(item) for item in (identities or ()) if isinstance(item, dict) and item.get("id")}

    ordered_ids: list[str] = []
    for eid in existing_map:
        if eid not in ordered_ids:
            ordered_ids.append(eid)
    for eid in plan_map:
        if eid not in ordered_ids:
            ordered_ids.append(eid)

    entity_map: dict[str, dict] = {}
    for entity in world.get("entities", ()):
        if not isinstance(entity, dict) or not entity.get("id"):
            continue
        eid = entity["id"]
        entity_map[eid] = entity
        kind = entity.get("kind")
        if eid in ordered_ids:
            continue
        if kind == "person" or (
            kind == "prop"
            and (
                by_target_identity.get(eid)
                or history.get(eid)
                or entity.get("prompt_name")
                or entity.get("appearance")
            )
        ):
            ordered_ids.append(eid)

    used_colors: set[str] = set()
    identities_out: dict[str, dict] = {}
    for eid in ordered_ids:
        prior = existing_map.get(eid, {})
        planned = plan_map.get(eid, {})
        ent = entity_map.get(eid, {})
        kind = prior.get("kind") or planned.get("kind") or ent.get("kind") or "prop"
        if kind not in ("person", "prop"):
            kind = "prop"
        pname = (
            (prior.get("prompt_name") or "").strip()
            or (planned.get("prompt_name") or "").strip()
            or (ent.get("prompt_name") or "").strip()
            or (ent.get("label") or "").strip()
            or eid
        )
        raw_color = (
            prior.get("identity_color")
            or prior.get("color")
            or planned.get("identity_color")
            or planned.get("color")
            or seed_colors.get(eid)
            or ent.get("identity_color")
            or ent.get("color")
        )
        color = _pick_color(raw_color, used_colors, vivid=True)
        used_colors.add(color.lower())
        appearance_text = (
            prior.get("appearance")
            if isinstance(prior.get("appearance"), str) and prior.get("appearance").strip()
            else (
                planned.get("appearance")
                if isinstance(planned.get("appearance"), str) and planned.get("appearance").strip()
                else (
                    ent.get("appearance")
                    if isinstance(ent.get("appearance"), str) and ent.get("appearance").strip()
                    else (ent.get("label") or pname or "")
                )
            )
        )
        refs = by_target_identity.get(eid)
        if refs is None:
            refs = _clean_refs(prior.get("appearance_refs", []))
        dyn = history.get(eid)
        if dyn is None:
            dyn = copy.deepcopy(prior.get("dynamic_scenes", []))
        identities_out[eid] = {
            "id": eid,
            "kind": kind,
            "prompt_name": pname,
            "identity_color": color,
            "appearance": str(appearance_text),
            "appearance_refs": refs,
            "dynamic_scenes": list(dyn),
        }

    scenes_out: dict[str, dict] = {}
    existing_scenes = existing.get("scenes", {}) if isinstance(existing, dict) else {}
    if isinstance(existing_scenes, dict):
        for sid, srec in existing_scenes.items():
            if isinstance(srec, dict):
                scenes_out[sid] = {
                    "id": sid,
                    "appearance": str(srec.get("appearance") or ""),
                    "appearance_refs": _clean_refs(srec.get("appearance_refs", [])),
                }
    for scene in [*world.get("scenes", ()), *(scenes or ())]:
        if isinstance(scene, dict) and scene.get("id"):
            sid = scene["id"]
            prev = scenes_out.get(sid, {})
            app_text = (
                prev.get("appearance")
                or scene.get("appearance")
                or scene.get("description")
                or ""
            )
            srefs = by_target_scene.get(sid)
            if srefs is None:
                srefs = prev.get("appearance_refs", [])
            scenes_out[sid] = {
                "id": sid,
                "appearance": str(app_text),
                "appearance_refs": srefs,
            }
    for sid, srefs in by_target_scene.items():
        if sid not in scenes_out:
            scenes_out[sid] = {
                "id": sid,
                "appearance": "",
                "appearance_refs": srefs,
            }

    return {
        "version": APPEARANCE_DB_VERSION,
        "identities": identities_out,
        "scenes": scenes_out,
    }


def normalize_legacy_world(world: dict, *, identities=(), references=()) -> tuple[dict, dict]:
    """Return (pure_world, extracted_appearance_db) without mutating the input world."""
    pure_world = _strip_keys(world or {"scenes": [], "entities": []}, FORBIDDEN_WORLD_APPEARANCE_KEYS)
    if "scenes" not in pure_world:
        pure_world["scenes"] = []
    if "entities" not in pure_world:
        pure_world["entities"] = []

    # Extract any legacy entity appearance metadata without polluting pure_world.
    extracted = build_appearance_db(
        world=world,
        references=references,
        history={},
        identities=identities,
    )
    return pure_world, extracted


def _normalize_existing_appearance_db(raw_db: dict) -> dict:
    """Normalize an explicit on-disk appearance.json without inventing missing identities."""
    identities_raw = raw_db.get("identities", {})
    identities_out: dict[str, dict] = {}
    if isinstance(identities_raw, dict):
        for eid, rec in identities_raw.items():
            if not isinstance(rec, dict):
                continue
            color = rec.get("identity_color") or rec.get("color") or ""
            identities_out[eid] = {
                "id": rec.get("id") or eid,
                "kind": rec.get("kind") or "prop",
                "prompt_name": rec.get("prompt_name") if isinstance(rec.get("prompt_name"), str) else (rec.get("label") or eid),
                "identity_color": color,
                "appearance": rec.get("appearance") if isinstance(rec.get("appearance"), str) else "",
                "appearance_refs": _clean_refs(rec.get("appearance_refs", [])),
                "dynamic_scenes": copy.deepcopy(rec.get("dynamic_scenes", [])),
            }
    scenes_raw = raw_db.get("scenes", {})
    scenes_out: dict[str, dict] = {}
    if isinstance(scenes_raw, dict):
        for sid, srec in scenes_raw.items():
            if isinstance(srec, dict):
                scenes_out[sid] = {
                    "id": srec.get("id") or sid,
                    "appearance": str(srec.get("appearance") or ""),
                    "appearance_refs": _clean_refs(srec.get("appearance_refs", [])),
                }
    return {
        "version": int(raw_db.get("version") or APPEARANCE_DB_VERSION),
        "identities": identities_out,
        "scenes": scenes_out,
    }


def load_run_appearance(run_dir, *, world=None, plan=None, references=None, people=None) -> dict:
    """Read-only appearance DB loader. Authoritative if appearance.json exists on disk."""
    run_path = Path(run_dir) if run_dir is not None else None
    if run_path is not None:
        app_path = run_path / "appearance.json"
        if app_path.is_file():
            return _normalize_existing_appearance_db(_read_json(app_path))

    if world is None and run_path is not None and (run_path / "world.json").is_file():
        world = _read_json(run_path / "world.json")
    if plan is None and run_path is not None and (run_path / "plan.json").is_file():
        plan = _read_json(run_path / "plan.json")
    if references is None and run_path is not None and (run_path / "references.json").is_file():
        references = _read_json(run_path / "references.json")
    if people is None and run_path is not None and (run_path / "people.json").is_file():
        people = _read_json(run_path / "people.json")

    identities = (plan or {}).get("identities", ()) if isinstance(plan, dict) else ()
    history = {}
    if isinstance(people, list):
        for entry in people:
            if isinstance(entry, dict) and entry.get("id"):
                history[entry["id"]] = list(entry.get("dynamic_scenes", []))

    return build_appearance_db(
        world=world or {},
        references=references or (),
        history=history,
        identities=identities,
        existing=people,
    )


def resolve_identity_color(entity, appearance=None) -> str | None:
    """Resolve #rrggbb color from appearance DB/list/dict, falling back to legacy entity['color']."""
    eid = entity.get("id") if isinstance(entity, dict) else entity
    if isinstance(appearance, dict):
        if "identities" in appearance:
            rec = appearance["identities"].get(eid)
            if isinstance(rec, dict):
                c = rec.get("identity_color") or rec.get("color")
                return c.strip() if isinstance(c, str) and c.strip() else None
            return None  # Explicit appearance DB present; absent entity returns None cleanly.
        if eid in appearance:
            val = appearance[eid]
            if isinstance(val, dict):
                c = val.get("identity_color") or val.get("color")
                return c.strip() if isinstance(c, str) and c.strip() else None
            return val.strip() if isinstance(val, str) and val.strip() else None
    elif isinstance(appearance, (list, tuple)):
        for rec in appearance:
            if isinstance(rec, dict) and rec.get("id") == eid:
                c = rec.get("identity_color") or rec.get("color")
                return c.strip() if isinstance(c, str) and c.strip() else None
    if isinstance(entity, dict):
        c = entity.get("color")
        return c.strip() if isinstance(c, str) and c.strip() else None
    return None


def resolve_prompt_name(entity, appearance=None) -> str:
    """Resolve human-readable prompt name from appearance binding, else entity fields."""
    eid = entity.get("id") if isinstance(entity, dict) else entity
    if isinstance(appearance, dict):
        identities = appearance.get("identities", appearance) if "identities" in appearance else appearance
        rec = identities.get(eid) if isinstance(identities, dict) else None
        if isinstance(rec, dict) and isinstance(rec.get("prompt_name"), str) and rec["prompt_name"].strip():
            return rec["prompt_name"].strip()
    elif isinstance(appearance, (list, tuple)):
        for rec in appearance:
            if (
                isinstance(rec, dict)
                and rec.get("id") == eid
                and isinstance(rec.get("prompt_name"), str)
                and rec["prompt_name"].strip()
            ):
                return rec["prompt_name"].strip()
    if isinstance(entity, dict):
        pname = entity.get("prompt_name")
        if isinstance(pname, str) and pname.strip():
            return pname.strip()
        label = entity.get("label")
        if isinstance(label, str) and label.strip():
            return label.strip()
        return str(eid or "")
    return str(eid or "")


def identity_colors(db, *, entities=(), include_legacy: bool = True) -> dict[str, str]:
    """Return {entity_id: '#rrggbb'} map from appearance DB and optional entities."""
    out: dict[str, str] = {}
    if isinstance(db, dict):
        source = db.get("identities", db) if "identities" in db else db
        if isinstance(source, dict):
            for eid, rec in source.items():
                if isinstance(rec, dict):
                    c = rec.get("identity_color") or rec.get("color")
                    if isinstance(c, str) and c.strip():
                        out[eid] = c.strip()
                elif isinstance(rec, str) and rec.strip():
                    out[eid] = rec.strip()
    elif isinstance(db, (list, tuple)):
        for rec in db:
            if isinstance(rec, dict) and rec.get("id"):
                c = rec.get("identity_color") or rec.get("color")
                if isinstance(c, str) and c.strip():
                    out[rec["id"]] = c.strip()
    if include_legacy:
        for ent in entities or ():
            if isinstance(ent, dict) and ent.get("id") and ent["id"] not in out:
                c = ent.get("color")
                if isinstance(c, str) and c.strip():
                    out[ent["id"]] = c.strip()
    return out


def prompt_names(db, *, entities=()) -> dict[str, str]:
    """Return {entity_id: prompt_name} map from appearance DB and optional entities."""
    out: dict[str, str] = {}
    if isinstance(db, dict):
        source = db.get("identities", db) if "identities" in db else db
        if isinstance(source, dict):
            for eid, rec in source.items():
                if isinstance(rec, dict) and isinstance(rec.get("prompt_name"), str) and rec["prompt_name"].strip():
                    out[eid] = rec["prompt_name"].strip()
    elif isinstance(db, (list, tuple)):
        for rec in db:
            if isinstance(rec, dict) and rec.get("id") and isinstance(rec.get("prompt_name"), str) and rec["prompt_name"].strip():
                out[rec["id"]] = rec["prompt_name"].strip()
    for ent in entities or ():
        if isinstance(ent, dict) and ent.get("id") and ent["id"] not in out:
            out[ent["id"]] = resolve_prompt_name(ent)
    return out


def appearance_to_people_list(db: dict) -> list[dict]:
    """Convert appearance.json v1 identities into people.json-compatible list with zero geometry keys."""
    identities = db.get("identities", {}) if isinstance(db, dict) else {}
    result = []
    for eid, rec in identities.items():
        color = rec.get("identity_color") or rec.get("color") or ""
        result.append(
            {
                "id": rec.get("id") or eid,
                "kind": rec.get("kind") or "prop",
                "prompt_name": rec.get("prompt_name") or eid,
                "color": color,
                "identity_color": color,
                "appearance": rec.get("appearance") or "",
                "appearance_refs": _clean_refs(rec.get("appearance_refs", [])),
                "dynamic_scenes": copy.deepcopy(rec.get("dynamic_scenes", [])),
            }
        )
    return result
