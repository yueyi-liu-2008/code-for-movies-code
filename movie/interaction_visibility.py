"""Verify an authored handoff against encoded guide pixels and the posed meshes."""

import json
import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from .appearance_db import resolve_prompt_name
from .block_agent import _sample
from .handoff import NEGATIVE, OFFER, RECEIVE, TRANSFER
from .media import ffmpeg
from .node_runtime import resolve_node_binary
from .rebuild_delta import _sample as _camera
from .screen_guidance import _palette

SIZE = 480, 270
BARRIER = re.compile(r"\b(?:rail(?:ing)?|handrail|balustrade|barrier)\b|栏杆|护栏|围栏", re.I)
ACROSS = re.compile(r"\b(?:over|across|opposite sides of|through)\b[^.;!?]{0,40}(?:rail|barrier|bar\b)|隔着.{0,8}(?:栏杆|护栏|围栏)", re.I)


def _spans(world, shot, *, appearance=None):
    labels = []
    for entity in world["entities"]:
        words = " ".join(
            str(v)
            for v in (entity.get("id"), entity.get("label"), resolve_prompt_name(entity, appearance))
            if v
        ).replace("_", " ")
        for part in entity["parts"]:
            name = part["id"].replace("_", " ")
            if not BARRIER.search(words + " " + name):
                continue
            w, h, d = part["size"]
            axis = 0 if w > d else 2
            if max(w, d) >= max(.4, 3 * h, 3 * min(w, d)):
                labels.append([entity["id"], part["id"], axis])
    return labels


def _states(shot, world, frame):
    states = {}
    for entity in world["entities"]:
        rest = shot.get("held_poses", {}).get(entity["id"], entity)
        if rest["scene_id"] in shot.get("visible_scene_ids", [shot["scene_id"]]):
            states[entity["id"]] = [rest["position"], rest["yaw"]]
    states.update({track["entity_id"]: _sample(track["keys"], frame) for track in shot["tracks"]})
    return states


def _masks(rgb, palette):
    hsv = np.array(Image.fromarray(rgb).convert("HSV"), dtype=np.int16)
    valid = (hsv[:, :, 1] >= 57) & (hsv[:, :, 2] >= 34)
    result = {}
    for eid, (hue, sat) in palette.items():
        delta = np.abs(hsv[:, :, 0] - hue)
        result[eid] = valid & (hsv[:, :, 1] >= .35*sat) & (np.minimum(delta, 256-delta) <= 8)
    return result


def _frames(video, numbers):
    w, h = SIZE
    selector = "+".join(f"eq(n\\,{f})" for f in numbers)
    raw = ffmpeg("-v", "error", "-xerror", "-i", video, "-map", "0:v:0", "-an", "-vf",
                 f"select={selector},scale={w}:{h}:flags=area", "-fps_mode", "passthrough",
                 "-pix_fmt", "rgb24", "-f", "rawvideo", "-")
    decoded = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    if len(decoded) != len(numbers):
        raise ValueError("Interaction frames are missing from the encoded white guide.")
    return dict(zip(numbers, decoded))


def _geometry(world, shots, samples, *, prop_colors=None, identity_colors=None):
    node = resolve_node_binary()
    if not node:
        raise RuntimeError("Interaction visibility check requires Node.js.")
    js = Path(__file__).parent / "web" / "measure-interaction.mjs"
    payload = dict(
        world=world,
        shots=shots,
        samples=samples,
        width=SIZE[0],
        height=SIZE[1],
        prop_colors=prop_colors or {},
        identity_colors=identity_colors or {},
    )
    result = subprocess.run([node, "--no-warnings", str(js)], input=json.dumps(payload),
                            text=True, capture_output=True, check=True, timeout=80)
    return json.loads(result.stdout)


def _local_pixels(mask, point, radius):
    x, y = np.rint(point).astype(int)
    h, w = mask.shape
    if not 0 <= x < w or not 0 <= y < h:
        return 0
    return int(mask[max(0,y-radius):min(h,y+radius+1), max(0,x-radius):min(w,x+radius+1)].sum())


def _rail_pixels(rails, rgb):
    """A predicted rail is usable only where a visible 3D span also has contrast in the decoded frame."""
    good = []
    for rail in rails:
        points = np.array(rail["visible_points"])
        if len(points) < 3 or not rail["opposite_sides"]:
            continue
        delta = points[-1] - points[0]
        length = np.linalg.norm(delta)
        if length < SIZE[0]*.04:
            continue
        normal = np.array([-delta[1], delta[0]]) / length
        pts = np.rint(points).astype(int)
        center = rgb[pts[:,1], pts[:,0]].astype(int)
        contrast = np.zeros(len(pts))
        for offset in (-6, 6):
            other = np.rint(points + normal*offset).astype(int).clip((0, 0), (SIZE[0]-1, SIZE[1]-1))
            contrast = np.maximum(contrast, np.abs(center - rgb[other[:,1], other[:,0]]).max(axis=1))
        count = int((contrast >= 12).sum())
        if count >= 3:
            good.append({"entity": rail["entity"], "part": rail["part"], "visible_stations": count,
                         "span_px": round(float(length)), "opposite_sides": True})
    return good


def _visible_interval(pixels, colors, start, end, actors, prop, fps):
    hidden = []
    minimum = {key: SIZE[0]*SIZE[1] for key in [*actors, prop]}
    for frame in range(start, end+1):
        counts = {key: int(mask.sum()) for key, mask in _masks(pixels[frame], colors).items()}
        for key in minimum:
            minimum[key] = min(minimum[key], counts.get(key, 0))
        if counts.get(prop, 0) >= 8 and all(counts.get(key, 0) >= .003*SIZE[0]*SIZE[1] for key in actors):
            continue
        if hidden and frame == hidden[-1][1]+1:
            hidden[-1][1] = frame
        else:
            hidden.append([frame, frame])
    gaps = [last-first+1 for first,last in hidden]
    length = end-start+1
    return {"first_frame": start, "last_frame": end, "decoded_frames": length,
            "minimum_identity_px": minimum, "obscured_frame_ranges": hidden,
            "passed": sum(gaps) <= .20*length and max(gaps, default=0) < max(2, round(fps*.25))}


def inspect_interactions(video, simulation, *, appearance=None):
    """Check the exact submitted guide, in screen pixels, at offer, contact and release.

    Return a small serializable report. Other shot types do not invoke FFmpeg or Node.
    """
    world, shots = simulation["world"], simulation["shots"]
    colors_binding = appearance if appearance is not None else (
        simulation.get("identity_colors") or simulation.get("prop_colors")
    )
    fpe = max(1, simulation.get("fps", 24))
    result = {"checked": False, "passed": True, "issues": [], "events": [], "analysis_size": list(SIZE)}
    samples, groups = [], []
    people = {e["id"] for e in world["entities"] if e["kind"] == "person"}
    for idx, shot in enumerate(shots):
        text = " ".join([shot.get("description", ""), *(t.get("action", "") for t in shot["tracks"])]).lower()
        events = [e for e in shot.get("hand_contacts", []) if "giver" in e]
        if not events and len(people & set(shot.get("identity_ids", ()))) >= 2 and not NEGATIVE.search(text):
            if TRANSFER.search(text) or (OFFER.search(text) and RECEIVE.search(text)):
                result["checked"] = True
                result["issues"].append(f"Shot {idx+1} scripts a handoff but has no reachable giver/receiver/prop contact.")
        for event in events:
            result["checked"] = True
            first, last, touch = shot["start_frame"], shot["end_frame"]-1, event["contact_frame"]
            phases = {"offer": max(first, touch-fpe), "contact": touch, "release": min(last, touch+fpe)}
            barrier = bool(ACROSS.search(text))
            rails = _spans(world, shot, appearance=appearance) if barrier else []
            groups.append((event, phases, barrier, idx))
            for frame in phases.values():
                samples.append({"shot": idx, "frame": frame, "event": event, "barriers": rails,
                                "entities": _states(shot, world, frame),
                                "lens": _camera(shot["camera"], frame, ("position", "target", "fov"))})
    if samples:
        palette = _palette(world, shots, appearance=colors_binding)
        pixel_frames = {frame for _, phases, _, _ in groups
                        for frame in range(phases["offer"], phases["release"]+1)}
        pixels = _frames(video, sorted(pixel_frames))
        poses = iter(_geometry(
            world,
            shots,
            samples,
            prop_colors=simulation.get("prop_colors"),
            identity_colors=simulation.get("identity_colors"),
        ))
        for event, phases, barrier, idx in groups:
            giver, receiver, prop = (event[k] for k in ("giver", "receiver", "prop"))
            colors = {k: palette[k] for k in (giver, receiver, prop) if k in palette}
            details, issues = {}, []
            for phase, frame in phases.items():
                geom = next(poses)
                rgb = pixels[frame]
                mask = _masks(rgb, colors)
                ids = [giver, receiver, prop]
                if len(mask) != len(ids):
                    issues.append("Expected handoff identities have no unique measurable guide colors.")
                    continue
                counts = {k:int(mask[k].sum()) for k in ids}
                hands = {}
                for eid in (giver, receiver):
                    hands[eid] = [{**hand, "xy":[round(n,1) for n in hand["xy"]],
                                   "visible_identity_px":_local_pixels(mask[eid], hand["xy"], 6),
                                   "near_prop_px":_local_pixels(mask[prop], hand["xy"], 12)}
                                  for hand in geom["palms"][eid]]
                spans = _rail_pixels(geom["rails"], rgb)
                details[phase] = {"frame":frame, "identity_px":counts, "palms":hands, "visible_spans":spans}
                if min(counts[giver], counts[receiver]) < .003*SIZE[0]*SIZE[1]:
                    issues.append(f"Both participants must be visible during {phase}.")
                if counts[prop] < 8:
                    issues.append(f"Transferred prop is obscured during {phase}.")
                actors = [giver, receiver] if phase == "contact" else [giver if phase == "offer" else receiver]
                for eid in actors:
                    # This measures actual palm-to-mesh separation and checks the encoded
                    # pixels around that same projected working hand, rather than a body box.
                    if not any(h["gap_cm"] is not None and h["gap_cm"] <= 12 and h["near_prop_px"] >= 3 and h["visible_identity_px"] >= 4 for h in hands[eid]):
                        issues.append(f"Cannot resolve {eid}'s hand contacting {prop} during {phase}.")
                if phase == "release" and any(h["gap_cm"] is not None and h["gap_cm"] < 13 for h in hands[giver]):
                    issues.append(f"{giver} has not visibly released the prop.")
                if phase == "contact" and barrier and not spans:
                    issues.append("No visible dividing rail with the participants on opposite sides at contact.")
            interval = _visible_interval(pixels, colors, phases["offer"], phases["release"], (giver, receiver), prop, fpe)
            if not interval["passed"]:
                issues.append("Sustained loss of a participant or the prop within the encoded handoff.")
            result["events"].append({**event, "shot":idx+1, "required_barrier":barrier,
                                     "phases":details, "visibility_interval": interval, "issues":issues})
            result["issues"].extend(issues)
    result["passed"] = not result["issues"]
    return result
