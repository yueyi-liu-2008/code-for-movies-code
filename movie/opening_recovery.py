"""Select visible frame-zero alternatives from the same photograph and editable scene."""
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image

from .geometry import build_simulation
from .opening_camera import (
    OBSERVATION_VERSION,
    _angles,
    _axes,
    _calibrate,
    _role_context,
    _scene_blocking_boxes,
    _screen,
    _shot_sightline_targets,
    _sightline_blocked,
    camera_clearance_margin,
)
from .pipeline import PipelineError, read, write
from .rebuild_delta import _blocked
from .screen_guidance import _palette


def _prior_observation(attempt, photo, *, appearance=None):
    root = attempt / "opening-camera"
    image = Path(photo).read_bytes()
    for scene_path in sorted(root.glob("*/scene.json"), key=lambda x:x.stat().st_mtime, reverse=True):
        scene = read(scene_path)
        first = scene["shots"][0]
        roles = _role_context(attempt, scene["world"], first, appearance=appearance or scene.get("identity_colors"))
        if roles is None:
            continue
        signature = hashlib.sha256(json.dumps([OBSERVATION_VERSION,scene,"identity-order-1",roles],
                                              sort_keys=True).encode())
        signature.update(image)
        folder = root / signature.hexdigest()[:24] / "round-01"
        if (folder/"matches.json").is_file() and (folder/"observations.json").is_file() and not (folder/"transfer.json").exists():
            return scene, folder
    raise PipelineError("No identity-verified measurement of this opening photograph is available.")


def _poses(scene):
    first = scene["shots"][0]
    poses = {e["id"]: e for e in scene["world"]["entities"]}
    for track in first["tracks"]:
        poses[track["entity_id"]] = {**poses[track["entity_id"]], **track["keys"][0]}
    return poses


def _relocate(points, old, new):
    if old["parts"] != new["parts"] or old["size"] != new["size"]:
        raise PipelineError("An opening landmark's measured mesh changed shape.")
    angle = new["yaw"] - old["yaw"]
    c, s = math.cos(angle), math.sin(angle)
    matrix = np.array([[c,0,s],[0,1,0],[-s,0,c]])
    xyz = np.asarray(points) - old["position"]
    return (xyz @ matrix.T + new["position"]).tolist()


def relocate_observation(attempt, photo, scene, destination, *, appearance=None):
    """Reuse photographed measurements after rigid repositioning of their measured meshes."""
    try:
        original, source = _prior_observation(attempt, photo, appearance=appearance)
    except PipelineError:
        return None
    if original == scene:
        return None
    measures = read(source / "matches.json")
    old, new = _poses(original), _poses(scene)
    observation = read(source / "observations.json")
    try:
        points = [{**m, "world": _relocate(m["world"], old[m["entity"]], new[m["entity"]])}
                  for m in measures["matches"]]
        lines = [{**edge, "world_ends": _relocate(edge["world_ends"], old[edge["entity_id"]], new[edge["entity_id"]])}
                 for edge in measures.get("lines", ())]
    except (KeyError, PipelineError) as error:
        raise PipelineError(f"Stored photo measurements cannot follow the changed staging: {error}") from error
    destination.mkdir(parents=True, exist_ok=True)
    write(destination / "transfer.json", {"source_observation": str(source), "photo": str(photo),
          "method": "world points transformed by each unchanged mesh's measured rigid root"})
    write(destination / "observations.json", observation)
    write(destination / "matches.json", {**measures, "matches": points, "lines": lines})
    return source


def _photo_masks(photo, folder, people, measured):
    dest = folder/"photo-masks"
    dest.mkdir(exist_ok=True)
    local = dest/"opening.png"
    if not list(dest.glob("opening.instance-*.pgm")):
        shutil.copyfile(photo, local)
        if not shutil.which("swift"):
            return {}
        try:
            subprocess.run(["swift", str(Path(__file__).with_name("foreground_masks.swift")), str(local)],
                           check=True, capture_output=True, timeout=90)
        except (OSError,subprocess.SubprocessError):
            return {}
    masks = [np.asarray(Image.open(f).resize((320,180))) >= 128 for f in sorted(dest.glob("opening.instance-*.pgm"))]
    hits = {}
    for eid in people:
        xy = np.array([r["photo_xy"] for r in measured if r["entity"] == eid])
        if len(xy) < 2:
            return {}
        px = np.rint(xy / 100 * [319,179]).astype(int)
        voted = [i for i,m in enumerate(masks) if np.mean(m[px[:,1],px[:,0]]) >= .60]
        if len(voted) != 1 or voted[0] in hits.values():
            return {}
        hits[eid] = voted[0]
    return {eid:masks[i] for eid,i in hits.items()}


def _camera_grid(initial, poses, order):
    # Start on the side of the nearer identified performer. Sweep a restricted
    # arc to keep the reverse angle and test two elevations around chest level.
    near,far = (np.array(poses[i]["position"],dtype=float) for i in (order[0],order[-1]))
    axis = near-far
    axis[1] = 0
    dist = np.linalg.norm(axis)
    if dist < .08:
        raise PipelineError("The observed people do not define a stable camera side.")
    axis /= dist
    offset = np.linalg.norm(np.subtract(initial["position"],initial["target"]))
    focus = .55*near + .45*far
    heights = [poses[i]["size"][1] for i in order]
    focus[1] += .69*np.mean(heights)
    result = []
    for angle in (-62,-46,-30,-14,0,14,30,46,62):
        a = math.radians(angle)
        u = [math.cos(a)*axis[0]+math.sin(a)*axis[2],0,-math.sin(a)*axis[0]+math.cos(a)*axis[2]]
        for distance in (.60,.83,1.07):
            for elevation in (-.10,.12):
                eye=focus + np.array(u)*offset*distance
                eye[1]=near[1]+(.72+elevation)*heights[0]
                result.append({**initial,"position":eye.tolist(),"target":focus.tolist()})
    return result


def _material_masks(image, palette):
    hsv = np.asarray(Image.open(image).convert("RGB").resize((320,180)).convert("HSV")).astype(int)
    out={}
    for eid,(h,s) in palette.items():
        delta = np.abs(hsv[:,:,0]-h)
        out[eid]=(np.minimum(delta,256-delta)<=8)&(hsv[:,:,1]>=max(57,.35*s))&(hsv[:,:,2]>=34)
    return out


def _center(mask):
    y,x=np.nonzero(mask)
    return np.array([x.mean()/3.2,y.mean()/1.8])


def _shape_statistics(xy):
    low, high = np.percentile(xy, (10,90), axis=0)
    return np.r_[np.mean(xy, axis=0), (high-low)*.65]


def _local_proposal(seed, rendered, masks, poses, edges):
    """Estimate optical motion from silhouette planes and rigid lines, then re-render to verify."""
    yaw, pitch = _angles(seed)
    eye = np.asarray(seed["position"])
    axes = _axes(yaw, pitch)
    distance = np.linalg.norm(np.subtract(seed["target"], eye))
    scale = math.tan(math.radians(seed["fov"])/2)
    plane_samples = []
    desired = []
    for eid, mask in masks.items():
        y, x = np.nonzero(rendered[eid])
        step = max(1, len(x)//400)
        xy = np.column_stack([x[::step]/3.2, y[::step]/1.8])
        normalized = (xy-50)*np.array([scale*16/9/50, -scale/50])
        depth = (np.asarray(poses[eid]["position"])-eye) @ axes[2]
        plane_samples.append(eye + depth * (np.column_stack([normalized,np.ones(len(xy))]) @ axes))
        ty, tx = np.nonzero(mask)
        desired.append(_shape_statistics(np.column_stack([tx/3.2,ty/1.8])))
    def residual(v):
        position = eye + v[:3]
        def project(xyz):
            return _screen(xyz, position, yaw+v[3], pitch+v[4], seed["fov"], 16/9)[0]
        components = [_shape_statistics(project(xyz))-target for xyz,target in zip(plane_samples,desired)]
        for edge in edges:
            a,b = np.asarray(edge["photo_ends"])
            n = (b-a)[[1,0]]*[1,-1]/np.linalg.norm(b-a)
            components.append((project(np.asarray(edge["world_ends"]))-a)@n)
        return np.concatenate(components)
    v = np.zeros(5)
    for _ in range(15):
        errors = residual(v)
        current = np.hypot(errors, 3).sum()
        jac = np.column_stack([(residual(v+b)-errors)/.0001 for b in np.eye(5)*.0001])
        w = 1/np.sqrt(np.hypot(errors,3))
        step = np.linalg.lstsq(jac*w[:,None],-errors*w,rcond=1e-5)[0]
        for k in (1,.5,.25,.125):
            candidate = v+k*step
            if (np.linalg.norm(candidate[:3])<=distance*.53 and np.linalg.norm(candidate[3:])<=.55
                    and np.hypot(residual(candidate),3).sum()<current-.005):
                v=candidate
                break
        else:
            break
    new_eye=eye+v[:3]
    forward=_axes(yaw+v[3],pitch+v[4])[2]
    return {**seed,"position":new_eye.tolist(),"target":(new_eye+distance*forward).tolist()}


def choose_recovery_camera(staging, plan, attempt, photo=None, *, appearance=None):
    """Return a visible replacement seed or a measured approximate fit to the same photograph."""
    attempt=Path(attempt)
    photo=Path(photo) if photo is not None else attempt/"opening-frame.png"
    original, observation_folder=_prior_observation(attempt,photo,appearance=appearance)
    source=read(observation_folder/"observations.json")
    measurements=read(observation_folder/"matches.json")
    order=source["near_to_far"]
    scene=build_simulation(staging,plan,appearance=appearance)
    old,poses=_poses(original),_poses(scene)
    points=[{**m,"world":_relocate(m["world"],old[m["entity"]],poses[m["entity"]])}
            for m in measurements["matches"] if m["entity"] in poses]
    lines=[{**l,"world_ends":_relocate(l["world_ends"],old[l["entity_id"]],poses[l["entity_id"]])}
           for l in measurements.get("lines",()) if l["entity_id"] in poses]
    key=hashlib.sha256(json.dumps(["layout-refine-2",scene,str(observation_folder),source],sort_keys=True).encode()).hexdigest()[:22]
    folder=attempt/"opening-recovery"/key
    folder.mkdir(parents=True,exist_ok=True)
    receipt=folder/"selection.json"
    if receipt.is_file():
        report=read(receipt)
        write(attempt/"opening-recovery-camera.json",report)
        return report
    masks=_photo_masks(photo,folder,order,points)
    if set(masks)!=set(order):
        raise PipelineError("Instance masks could not be independently assigned to both photographed people.")
    first=scene["shots"][0]
    boxes = _scene_blocking_boxes(scene["world"], first)
    target_points = _shot_sightline_targets(scene["world"], first, first["camera"][0])
    cameras = _camera_grid(first["camera"][0], poses, order)
    # A corrected photo was generated from a verified render of this exact pose.
    # Keep that pose eligible for validation alongside the independently scouted alternatives.
    if photo.resolve() != (attempt / "opening-frame.png").resolve():
        cameras.insert(0, first["camera"][0])
    if boxes:
        unblocked = [
            c for c in cameras
            if not _blocked(c["position"], c["position"], boxes)
            and not _sightline_blocked(c["position"], target_points, boxes)
        ]
        if unblocked:
            cameras = unblocked
    palette=_palette(scene["world"],scene["shots"],appearance=appearance if appearance is not None else scene.get("identity_colors"))
    active=set(first.get("identity_ids",()))|{t["entity_id"] for t in first["tracks"]}
    palette = {k: v for k, v in palette.items() if k in active}
    required = {k for k in active if poses[k]["kind"] in ("person", "prop")}
    if not required.issubset(palette):
        raise PipelineError("A visible actor or prop lacks a uniquely measurable guide color.")
    scene_path=folder/"scene.json"
    write(scene_path,scene)
    renders=folder/"candidate-views"
    if not (renders/f"view-{len(cameras)-1}.png").is_file():
        _calibrate(scene_path,renders,[{"camera":c,"still":True} for c in cameras])
    candidates=[]
    def evaluate(i, cam):
        if boxes and (
            _blocked(cam["position"], cam["position"], boxes)
            or _sightline_blocked(cam["position"], target_points, boxes)
        ):
            return
        rendered=_material_masks(renders/f"view-{i}.png",palette)
        if any(k not in rendered or rendered[k].sum()<5 for k in active if k in palette):
            return
        direction=_axes(*_angles(cam))[2]
        depths=[(np.array(poses[k]["position"])-cam["position"])@direction for k in order]
        if any(b<=a+.08 for a,b in zip(depths,depths[1:])):
            return
        people={}
        for k,target in masks.items():
            actual=rendered[k]
            pixel=actual.sum()
            if not pixel:
                break
            union=(actual|target).sum()
            people[k]={"coverage_ratio":round(float(pixel/target.sum()),3),
                       "mask_iou":round(float((actual&target).sum()/union),3),
                       "center_distance_pp":round(float(np.linalg.norm(_center(target)-_center(actual))),2)}
        for a,b in zip(order,order[1:]):
            photo_dx=_center(masks[a])[0]-_center(masks[b])[0]
            if abs(photo_dx)>5 and photo_dx*(_center(rendered[a])[0]-_center(rendered[b])[0])<=0:
                return
        if len(people)!=len(order):
            return
        error=[]
        for l in lines:
            a,b=np.asarray(l["photo_ends"])
            normal=(b-a)[[1,0]]*[1,-1]/np.linalg.norm(b-a)
            xy,z=_screen(np.asarray(l["world_ends"]),np.array(cam["position"]),*_angles(cam),cam["fov"],16/9)
            if min(z)>.03:
                error.append(float(np.mean(np.abs((xy-a)@normal))))
        rigid=float(np.mean(error)) if error else 100.
        visible={k:int(v.sum()) for k,v in rendered.items()}
        score=np.mean([r["center_distance_pp"]+30*(1-r["mask_iou"])+
                       10*abs(math.log(r["coverage_ratio"])) for r in people.values()])+min(rigid,35.)
        candidates.append((float(score),i,cam,people,rigid,visible))
    for i, camera in enumerate(cameras):
        evaluate(i,camera)
    for round_number in range(2):
        seeds=sorted(candidates,key=lambda c:c[0])[:8]
        if not seeds:
            break
        next_cameras = []
        for _, i, c, *_ in seeds:
            prop_cam = _local_proposal(c, _material_masks(renders / f"view-{i}.png", palette), masks, poses, lines)
            if boxes and (
                _blocked(prop_cam["position"], prop_cam["position"], boxes)
                or camera_clearance_margin(prop_cam["position"], boxes) < 0.08
                or _sightline_blocked(prop_cam["position"], target_points, boxes)
            ):
                resolved = c
                c0_pos = np.asarray(c["position"], dtype=float)
                c0_tgt = np.asarray(c["target"], dtype=float)
                c1_pos = np.asarray(prop_cam["position"], dtype=float)
                c1_tgt = np.asarray(prop_cam["target"], dtype=float)
                for alpha in (0.5, 0.25):
                    mid_pos = (1.0 - alpha) * c0_pos + alpha * c1_pos
                    if (
                        not _blocked(mid_pos, mid_pos, boxes)
                        and camera_clearance_margin(mid_pos, boxes) >= 0.08
                        and not _sightline_blocked(mid_pos, target_points, boxes)
                    ):
                        mid_tgt = (1.0 - alpha) * c0_tgt + alpha * c1_tgt
                        resolved = {**prop_cam, "position": mid_pos.tolist(), "target": mid_tgt.tolist()}
                        break
                prop_cam = resolved
            next_cameras.append(prop_cam)
        stage_folder = folder/f"refinement-{round_number+1}"
        if not (stage_folder/f"view-{len(next_cameras)-1}.png").is_file():
            _calibrate(scene_path,stage_folder,[{"camera":c,"still":True} for c in next_cameras])
        start=len(cameras)
        for i,c in enumerate(next_cameras,start):
            shutil.copyfile(stage_folder/f"view-{i-start}.png", renders/f"view-{i}.png")
            evaluate(i,c)
        cameras.extend(next_cameras)
    if not candidates:
        raise PipelineError("No rendered camera shows the interacting subjects and prop in the photographed depth order.")
    _,i,cam,people,rigid,visible=min(candidates,key=lambda t:t[0])
    median_points={}
    for k in order:
        rows=[m for m in points if m["entity"]==k]
        xy,z=_screen(np.array([m["world"] for m in rows]),np.array(cam["position"]),*_angles(cam),cam["fov"],16/9)
        median_points[k]=round(float(np.median(np.linalg.norm(xy-[m["photo_xy"] for m in rows],axis=1))),3)
    approximate=(len(lines)>=2 and rigid<=4 and all(r["mask_iou"]>=.45 and r["center_distance_pp"]<=7 and
                 .65<=r["coverage_ratio"]<=1.45 for r in people.values()) and max(median_points.values())<=7)
    report={"camera":cam,"reason":"Visible actors, prop, photographed depth order and local silhouette measurements.",
            "approximate_photo_fit":approximate,"near_to_far":order,"people":people,
            "rigid_edge_mean_error_pp":round(rigid,3),"withheld_feature_median_pp":median_points,
            "visible_guide_pixels_320x180":visible,"candidate_index":i,"candidate_count":len(cameras),
            "candidate_frame":str(renders/f"view-{i}.png"),"observation_path":str(observation_folder),
            "photo":str(photo),"fingerprint":key,"selected_round":1,"rounds":[]}
    write(receipt,report)
    write(attempt/"opening-recovery-camera.json",report)
    return report
