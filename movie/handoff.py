"""Derive coarse hand contacts from an authored transfer and its tracked participants."""

import math
import re

from .appearance_db import resolve_prompt_name
from .block_agent import _sample


# Descriptions may mention a background handrail, people passing each other or a
# camera handoff. Require a receiving/taking action, or an explicit transfer verb.
TRANSFER = re.compile(r"\bhand[- ]?off\b|\b(?:hands?|pass(?:es|ed)?|gives?|gave)\s+(?:it|this|that|the|a|an|his|her|their)\b[^.;!?]{0,52}\bto\b|"
                      r"\b(?:hands?|handed|handing) over\b|递给|递回|递出|交给|交还|接过")
OFFER = re.compile(r"\b(?:push\w*|extend\w*|hold\w* (?:[^.;!?]{1,42} )?out|offer\w*|reach\w* out)\b|递|伸出")
RECEIVE = re.compile(r"\b(?:receiv\w*|tak(?:e|es|ing)|grasp\w*|grip\w*|catch\w*|clos\w* (?:around|over))\b|接住|接过|接手")
HOLD = re.compile(r"\b(?:hold\w*|clutch\w*|grip\w*|tuck\w*|pocket\w*|carry\w*|cradl\w*)\b|拿着|握|攥|收进")
NEGATIVE = re.compile(r"\b(?:never|pretend\w* to|refus\w* to|declin\w* to|avoid\w*|does(?:n't| not)|without)\s+"
                      r"(?:an?\s+)?(?:hand\w*|pass\w*|giv\w*|tak\w*|receiv\w*|offer\w*)|拒绝(?:接|递)|没有(?:接|递)")
BOTH = re.compile(r"\bboth hands\b|\b(?:take\w*|receiv\w*|catch\w*)[^.;]{0,45}\btwo hands\b|双手接")


def _pose(person, tracks, shot, frame):
    keys = tracks.get(person["id"])
    if keys:
        return _sample(keys, frame)
    rest = shot.get("held_poses", {}).get(person["id"], person)
    return rest["position"], rest["yaw"]


def _hand_distance(person, prop_position, tracks, shot, frame):
    base, _ = _pose(person, tracks, shot, frame)
    height = person["size"][1]
    return math.dist((base[0], base[1] + .60 * height, base[2]), prop_position) / height


def _side(person, prop_position, tracks, shot, frame):
    base, yaw = _pose(person, tracks, shot, frame)
    # Only choose a side once per gesture, including shots that continue it.
    lateral = (prop_position[0] - base[0]) * math.cos(yaw) - (prop_position[2] - base[2]) * math.sin(yaw)
    return "left" if lateral < -.025 else "right"


def _contradicts_roles(text, giver, receiver, *, appearance=None):
    # Check directly named subjects/recipients before letting proximity assign
    # ownership. Ignore incidental names elsewhere in a camera description.
    for person, wrong_giver in ((receiver, True), (giver, False)):
        aliases = {
            str(v).lower()
            for v in (person.get("id"), person.get("label"), resolve_prompt_name(person, appearance))
            if v
        } - {""}
        for alias in aliases:
            name = re.escape(alias)
            if alias.isascii():
                name = rf"(?<![a-z0-9]){name}(?![a-z0-9])"
            pattern = (name + r"\s*(?:hands? over|hands? (?:it|the)|passes? (?:it|the)|gives? (?:it|the)|递给|交给)"
                       if wrong_giver else r"(?:over to |(?:passes?|gives?|hands?) [^.;!?]{1,50} to |递给|交给)\s*" + name)
            if re.search(pattern, text):
                return True
    return False


def _contact(shot, tracks, people, prop, text, *, appearance=None):
    keys = tracks[prop["id"]]
    start, end = shot["start_frame"], shot["end_frame"] - 1
    if len(keys) < 2 or end - start < 4:
        return None
    here, there = _sample(keys, start)[0], _sample(keys, end)[0]
    if math.dist(here, there) < .12 or max(prop["size"]) > .75 * min(p["size"][1] for p in people):
        return None

    def nearest(frame, point):
        distances = sorted((_hand_distance(p, point, tracks, shot, frame), p["id"], p) for p in people)
        if distances[0][0] > .35 or distances[1][0] - distances[0][0] < .065:
            return None
        return distances[0][2]

    giver, taker = nearest(start, here), nearest(end, there)
    if not giver or not taker or giver["id"] == taker["id"] or _contradicts_roles(text, giver, taker, appearance=appearance):
        return None
    # Choose a physically reachable overlap on the authored path. Dividing the
    # shot into fixed thirds would put the contact in the wrong place on a hold.
    def distance(frame):
        point = _sample(keys, frame)[0]
        return max(_hand_distance(p, point, tracks, shot, frame) for p in (giver, taker))
    touch = min(range(start, end + 1), key=distance)
    # Distance is from the trunk centre, not the shoulder. A reachable object held
    # between two extended arms can be just beyond 0.4 of standing height.
    if distance(touch) > .43:
        return None
    point = _sample(keys, touch)[0]
    giving_hand = _side(giver, point, tracks, shot, touch)
    taking_hands = ["left", "right"] if BOTH.search(text) else [_side(taker, point, tracks, shot, touch)]
    specified = re.search(r"\b(?:grip\w*|tak\w*|receiv\w*|grasp\w*)\b[^.;!?]{0,60}\b(?:with|in) (?:his |her |their )?(?:bare )?(left|right) hand\b", text)
    if specified and len(taking_hands) == 1:
        taking_hands = [specified[1]]
    return {"prop": prop["id"], "giver": giver["id"], "giving_hand": giving_hand,
            "receiver": taker["id"], "taking_hands": taking_hands, "contact_frame": touch}


def add_hand_contacts(shots, entities, *, appearance=None):
    """Attach pose instructions to the simulation snapshot. Leave the source plan intact."""
    by_id = {e["id"]: e for e in entities}
    last_grips = {}
    for shot in shots:
        text = " ".join([shot.get("description", ""), *(t.get("action", "") for t in shot["tracks"])]).lower()
        tracks = {t["entity_id"]: t["keys"] for t in shot["tracks"]}
        ids = set(tracks) | set(shot.get("identity_ids", ()))
        people = [p for e in ids if (p := by_id.get(e, {})).get("kind") == "person" and p.get("size")]
        props = [by_id[e] for e in tracks if by_id[e]["kind"] == "prop" and by_id[e].get("size")]
        events = []
        explicit = TRANSFER.search(text) or (OFFER.search(text) and RECEIVE.search(text))
        if len(people) >= 2 and explicit and not NEGATIVE.search(text):
            candidates = [event for p in props if (event := _contact(shot, tracks, people, p, text, appearance=appearance))]
            if len(candidates) == 1:
                events = candidates

        next_grips = {}
        for event in events:
            next_grips[event["prop"]] = event["receiver"], event["taking_hands"], shot["scene_id"]
        # Emit single-person carrying hand_contacts from proxy_physics carry_bindings.
        for binding in shot.get("carry_bindings", ()):
            pid_prop = binding.get("prop")
            receiver = binding.get("receiver")
            hands = binding.get("taking_hands") or ["right"]
            if not pid_prop or not receiver or pid_prop not in tracks or receiver not in by_id:
                continue
            existing = next((ev for ev in events if ev["prop"] == pid_prop), None)
            if existing is not None:
                if existing.get("receiver") == receiver:
                    existing["taking_hands"] = list(hands)
                continue
            ev = {
                "prop": pid_prop,
                "receiver": receiver,
                "taking_hands": list(hands),
            }
            if binding.get("start_frame") is not None:
                ev["start_frame"] = int(binding["start_frame"])
            if binding.get("end_frame") is not None:
                ev["end_frame"] = int(binding["end_frame"])
            events.append(ev)
            next_grips[pid_prop] = receiver, list(hands), shot["scene_id"]
        # Also detect single-person pickup/inspection holds (e.g., lifting an object off a workbench).
        for prop in props:
            if prop["id"] in next_grips or max(prop["size"]) >= 0.85:
                continue
            q_keys = tracks[prop["id"]]
            if len(q_keys) < 2:
                continue
            best_lift = None
            for person in people:
                near_frames = []
                for k in q_keys:
                    base, _ = _pose(person, tracks, shot, k["frame"])
                    rel_y = float(k["position"][1]) - float(base[1])
                    d_xz = math.hypot(float(k["position"][0]) - float(base[0]), float(k["position"][2]) - float(base[2]))
                    if 0.45 <= rel_y <= 1.45 and d_xz <= 0.48:
                        near_frames.append((k["frame"], k["position"], d_xz))
                if len(near_frames) >= 2:
                    # Check if the prop was lifted off a surface (relative to its own min Y in this shot) or displaced.
                    all_ys = [float(k["position"][1]) for k in q_keys]
                    near_ys = [float(p[1]) for _, p, _ in near_frames]
                    disp = math.dist(near_frames[0][1], near_frames[-1][1])
                    lifted = (max(near_ys) - min(all_ys)) >= 0.12
                    if lifted or disp >= 0.25:
                        mean_d = sum(d for _, _, d in near_frames) / len(near_frames)
                        if best_lift is None or mean_d < best_lift[0]:
                            # If lifted from rest, start blending when the rise begins.
                            start_f = near_frames[0][0]
                            if lifted:
                                prev_keys = [k for k in q_keys if k["frame"] < start_f]
                                if prev_keys:
                                    start_f = prev_keys[-1]["frame"]
                            best_lift = (mean_d, person, near_frames, start_f)
            if best_lift is not None:
                _, person, near_frames, start_f = best_lift
                mid_f, mid_pos, _ = near_frames[len(near_frames) // 2]
                hands = (
                    ["left", "right"]
                    if max(prop["size"][0], prop["size"][2]) >= 0.26
                    else [_side(person, mid_pos, tracks, shot, mid_f)]
                )
                events.append({
                    "prop": prop["id"],
                    "receiver": person["id"],
                    "taking_hands": hands,
                    "start_frame": start_f,
                    "end_frame": near_frames[-1][0],
                })
                next_grips[prop["id"]] = person["id"], hands, shot["scene_id"]
        if HOLD.search(text):
            for prop in props:
                saved = last_grips.get(prop["id"])
                if not saved or saved[2] != shot["scene_id"] or saved[0] not in ids or prop["id"] in next_grips:
                    continue
                receiver, hands, _ = saved
                near = all(_hand_distance(by_id[receiver], k["position"], tracks, shot, k["frame"]) < .40
                           for k in tracks[prop["id"]])
                if near:
                    events.append({"prop": prop["id"], "receiver": receiver, "taking_hands": hands})
                    next_grips[prop["id"]] = saved
        if events:
            shot["hand_contacts"] = events
        last_grips = next_grips
