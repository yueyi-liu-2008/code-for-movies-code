"""Compare camera and object layout using timestamped film/guide pairs."""

from pathlib import Path

from PIL import Image

from .pipeline import InvalidModelData


def checkpoints(context, folder):
    """Choose opening, motion and terminal pairs for each shot inside the guide's duration."""
    folder = Path(folder) if folder else None
    frames = context["evidence"]["sampled_frames"]
    fps = context["evidence"].get("fps", 24)
    shots = context["plan"]["shots"]
    result = []
    for i, shot in enumerate(shots):
        start = shot["start_frame"]
        stop = shots[i + 1]["start_frame"] if i + 1 < len(shots) else context["plan"]["duration"] * fps
        available = [f for f in frames if start <= f < stop]
        samples = [0, .25, .5, .75, 1] if len(shot.get("camera", [])) > 3 else [0, .5, 1]
        targets = [start + (stop - start - 1) * t for t in samples]
        chosen = sorted({min(available, key=lambda f: abs(f - t)) for t in targets}) if available else [start]
        for frame in chosen:
            name = f"{frame:04d}.png"
            quality = "paired"
            if not folder or frame not in available or not (folder / "output" / name).is_file():
                quality = "missing_film"
            elif not (folder / "proxy" / name).is_file():
                quality = "missing_guide"
            else:
                with Image.open(folder / "proxy" / name) as img:
                    thumb = img.convert("RGB").resize((64, 36), Image.Resampling.BOX)
                # A framebuffer filled by one guide material has no usable spatial landmark.
                bins = thumb.quantize(colors=8).getcolors()
                channel_range = max(hi - lo for lo, hi in thumb.getextrema())
                if channel_range <= 4 or max(n for n, _ in bins) >= .995 * thumb.width * thumb.height:
                    quality = "featureless_guide"
            result.append({"shot": i + 1, "frame": frame, "quality": quality})
    return result


def schema():
    def enum(*values):
        return {"type": "string", "enum": list(values)}

    def obj(fields):
        return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}

    view = obj({"face": enum("front", "rear", "profile", "other", "unclear"),
                "direction": enum("left", "right", "center", "na", "unclear"),
                "fact": {"type": "string"}})
    return {"type": "array", "items": obj({
        "frame": {"type": "integer"}, "guide": view, "film": view,
        "layout": enum("matched", "minor", "mismatch", "unverifiable")})}


def apply(review, rows, expected):
    """Machine-check compared visual attributes; attach evidence and preserve retry policy."""
    lookup = {r["frame"]: r for r in rows}
    if len(lookup) != len(rows) or set(lookup) != {item["frame"] for item in expected}:
        raise InvalidModelData("Compare exactly the requested paired spatial checkpoint frames.")
    result = []
    for item in expected:
        frame = item["frame"]
        row = lookup[frame]
        guide, film = row["guide"], row["film"]
        if not all(v["fact"].strip() for v in (guide, film)):
            raise InvalidModelData("Give an independent pixel observation for each film and guide frame.")
        status = row["layout"]
        if item["quality"] != "paired":
            status = "unverifiable"
        else:
            for key in ("face", "direction"):
                a, b = guide[key], film[key]
                if a != b and "unclear" not in (a, b) and "na" not in (a, b):
                    status = "mismatch"
                elif key == "direction" and a != b and "na" in (a, b) and status != "mismatch":
                    status = "unverifiable"
            if status != "mismatch" and any("unclear" in (v["face"], v["direction"]) for v in (guide, film)):
                status = "unverifiable"
        result.append({**item, "guide": guide, "film": film, "status": status})
    overall = next((s for s in ("mismatch", "unverifiable") if any(r["status"] == s for r in result)), "matched")
    review["spatial_alignment"] = {"status": overall, "checks": result}
    # One representative issue per problem per shot. Keep all observations above.
    reported = set()
    for row in result:
        group = (row["shot"], row["status"])
        if row["status"] in ("mismatch", "unverifiable") and group not in reported:
            reported.add(group)
            retry_kind = "proxy_nonadherence" if row["status"] == "mismatch" else "none"
            review["issues"].append({"frame": row["frame"], "severity": "material", "retry_kind": retry_kind,
                                    "description": f"Spatial alignment {row['status']} ({row['quality']}). "
                                                   f"Guide: {row['guide']['fact']} Film: {row['film']['fact']}"})
    return review
