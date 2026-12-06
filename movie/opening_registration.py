"""Register a photographed opening to observed guide landmarks without generating pixels."""

from collections import Counter
from itertools import combinations
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, ImageDraw


_CORNERS = ((0., 0.), (100., 0.), (100., 100.), (0., 100.))


def _area(a, b, c):
    """Twice the signed area."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _inside_circle(a, b, c, p):
    ax, ay = a[0] - p[0], a[1] - p[1]
    bx, by = b[0] - p[0], b[1] - p[1]
    cx, cy = c[0] - p[0], c[1] - p[1]
    return ((ax*ax + ay*ay) * (bx*cy - cx*by)
            - (bx*bx + by*by) * (ax*cy - cx*ay)
            + (cx*cx + cy*cy) * (ax*by - bx*ay)) > 1e-8


def _triangulate(points):
    """Delaunay triangles of destination points. Fixed corners cover the full image."""
    n = len(points)
    span = 20 * max(max(x, y) for x, y in points)
    sites = [*points, (-span, -span), (span, -span), (0., span)]
    mesh = [(n, n + 1, n + 2)]
    for i, pt in enumerate(points):
        kept = []
        edges = Counter()
        for tri in mesh:
            a, b, c = tri
            if _inside_circle(sites[a], sites[b], sites[c], pt):
                edges.update(tuple(sorted(edge)) for edge in ((a, b), (b, c), (c, a)))
            else:
                kept.append(tri)
        for (a, b), count in edges.items():
            if count == 1:
                signed = _area(sites[a], sites[b], pt)
                if abs(signed) > 1e-8:
                    kept.append((a, b, i) if signed > 0 else (b, a, i))
        mesh = kept
    return [tri for tri in mesh if max(tri) < n]


def _matches(correspondences):
    if not isinstance(correspondences, (list, tuple)) or not 4 <= len(correspondences) <= 64:
        raise ValueError("need 4 to 64 corresponding visible landmarks")
    guide = list(_CORNERS)
    source = list(_CORNERS)
    names = set()
    for pair in correspondences:
        if not isinstance(pair, dict):
            raise ValueError("invalid correspondence")
        name = pair.get("name")
        if not isinstance(name, str) or not name.strip() or name.strip() in names:
            raise ValueError("landmarks need unique nonempty names")
        names.add(name.strip())
        dst, src = pair.get("guide"), pair.get("image")
        for xy in (dst, src):
            if not isinstance(xy, (list, tuple)) or len(xy) != 2 or not all(
                    type(p) in (int, float) and math.isfinite(p) and 0 <= p <= 100 for p in xy):
                raise ValueError(f"invalid normalized point for {name}")
        if max(abs(g-s) for g, s in zip(dst, src)) > 20:
            raise ValueError(f"displacement exceeds 20 percentage points for {name}")
        # An edge point must map to the same edge so the warp cannot expose missing content.
        if any((g in (0, 100) or s in (0, 100)) and g != s for g, s in zip(dst, src)):
            raise ValueError(f"incompatible frame edge for {name}")
        nearby = next((i for i, g in enumerate(guide) if math.dist(dst, g) < .75), None)
        if nearby is not None:
            if math.dist(src, source[nearby]) > .9:
                raise ValueError(f"conflicting matches for {name}")
            continue
        guide.append(tuple(dst))
        source.append(tuple(src))
    if len(guide) < 8 or max(abs(_area(*tri)) for tri in combinations(guide[4:], 3)) < 140:
        raise ValueError("landmarks too few, collinear, or confined to a small patch")
    return guide, source


def _inverse_map(dst, src):
    """Affine map from destination pixels into source pixels for one triangle."""
    (x0, y0), (x1, y1), (x2, y2) = dst
    (u0, v0), (u1, v1), (u2, v2) = src
    det = _area(*dst)
    if det <= 1e-8 or _area(*src) <= 1e-8:
        raise ValueError("a triangle folds or collapses")
    a = ((u1-u0)*(y2-y0) - (u2-u0)*(y1-y0)) / det
    b = ((x1-x0)*(u2-u0) - (x2-x0)*(u1-u0)) / det
    d = ((v1-v0)*(y2-y0) - (v2-v0)*(y1-y0)) / det
    e = ((x1-x0)*(v2-v0) - (x2-x0)*(v1-v0)) / det
    return a, b, u0-a*x0-b*y0, d, e, v0-d*x0-e*y0


def _scales(transform):
    """Singular values of the forward local deformation, in photographic pixels."""
    a, b, _, d, e, _ = transform
    spread = math.hypot(a+e, d-b) + math.hypot(a-e, b+d)
    largest_inverse = spread / 2
    smallest_inverse = (a*e - b*d) / largest_inverse
    return 1/largest_inverse, 1/smallest_inverse


def _warp(source, mesh):
    output = source.copy()
    w, h = source.size
    for dst, (a, b, c, d, e, f) in mesh:
        xs, ys = zip(*dst)
        left, top = max(0, math.floor(min(xs))), max(0, math.floor(min(ys)))
        right, bottom = min(w, math.ceil(max(xs))), min(h, math.ceil(max(ys)))
        size = (right-left, bottom-top)
        transform = (a, b, c+a*left+b*top, d, e, f+d*left+e*top)
        piece = source.transform(size, Image.Transform.AFFINE, transform, Image.Resampling.BICUBIC)
        mask = Image.new("L", size)
        ImageDraw.Draw(mask).polygon([(x-left, y-top) for x, y in dst], fill=255)
        output.paste(piece, (left, top), mask)
    return output


def register(guide_path, image_path, target_path, correspondences):
    """Apply a bounded local warp using observed guide/image points in 0–100 percent.

    Returns a report with 'created' and 'reason'. A rejected warp leaves target_path
    untouched. Guide pixels are never composited into the photographic image.
    """
    try:
        guide_path, image_path, target = map(Path, (guide_path, image_path, target_path))
        if target.resolve() in (guide_path.resolve(), image_path.resolve()):
            raise ValueError("output must be separate from the input images")
        guide, src = _matches(correspondences)
        with Image.open(guide_path) as proxy, Image.open(image_path) as photo:
            w, h = photo.size
            if abs(proxy.width / proxy.height / (w / h) - 1) > .02:
                raise ValueError("guide and photograph aspect ratios differ")
            source = photo.convert("RGB")
        dst_px = [(x * w / 100, y * h / 100) for x, y in guide]
        src_px = [(x * w / 100, y * h / 100) for x, y in src]
        indexes = _triangulate(dst_px)
        if {i for tri in indexes for i in tri} != set(range(len(guide))):
            raise ValueError("some landmarks cannot be triangulated")
        mesh, scales = [], []
        for tri in indexes:
            dst = [dst_px[i] for i in tri]
            source_to_sample = [src_px[i] for i in tri]
            transform = _inverse_map(dst, source_to_sample)
            low, high = _scales(transform)
            if low < .45 or high > 2.15 or high / low > 2.75:
                raise ValueError(f"excessive local deformation (scales {low:.2f}, {high:.2f})")
            mesh.append((dst, transform))
            scales.extend((low, high))
        if not math.isclose(sum(_area(*dst) for dst, _ in mesh)/2, w*h, rel_tol=1e-6):
            raise ValueError("mesh does not cover the output")
        projected = _warp(source, mesh)
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.parent, suffix=target.suffix or '.png', delete=False) as stream:
            temp = Path(stream.name)
        try:
            projected.save(temp)
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
        return {"created": True, "reason": "registered", "anchors": len(guide)-4,
                "triangles": len(mesh), "scale_range": [round(min(scales), 3), round(max(scales), 3)],
                "max_displacement_diagonal_pct": round(100 * max(map(math.dist, dst_px, src_px)) / math.hypot(w, h), 2)}
    except (OSError, TypeError, ValueError) as exc:
        return {"created": False, "reason": str(exc)}


def project_subject(source, target_mask, donor_mask, points):
    """Try one bounded projective map on the entire visible rigid photographic layer.

    Pixels and alpha follow the same homography. Inputs share a canvas, and matches
    carry guide/image percent coordinates. Returns premultiplied RGB, alpha, and a
    JSON-ready report. On unreliable geometry the first two results are None.
    """
    import random
    import numpy as np

    def fit(src, dst):
        # Coordinates are centered on each silhouette and scaled to its diagonal.
        x, y = src.T
        u, v = dst.T
        zero, one = np.zeros(len(x)), np.ones(len(x))
        ax = np.column_stack((x,y,one,zero,zero,zero,-u*x,-u*y))
        ay = np.column_stack((zero,zero,zero,x,y,one,-v*x,-v*y))
        ab, _, rank, _ = np.linalg.lstsq(np.vstack((ax,ay)), np.r_[u,v], rcond=None)
        if rank < 8:
            return None
        return np.r_[ab,1.].reshape(3,3)

    def project(matrix, xy):
        hom = np.column_stack((xy, np.ones(len(xy)))) @ matrix.T
        if (hom[:,2] <= .2).any():
            raise ValueError("projective horizon intersects the subject")
        return hom[:,:2] / hom[:,2:3]

    def normalize(mask):
        box = mask.point(lambda v: 255 if v >= 128 else 0).getbbox()
        if not box:
            raise ValueError("empty rigid subject mask")
        l,t,r,b = box
        size = math.hypot(r-l,b-t)
        matrix = np.array([[1/size, 0, -(l+r)/(2*size)], [0, 1/size, -(t+b)/(2*size)], [0,0,1.]])
        return matrix, np.array(box,dtype=float), size

    try:
        if len(points) < 6 or len(points) > 64:
            raise ValueError("need 6 to 64 matching visible features")
        src_norm,sbox,sd = normalize(donor_mask)
        dst_norm,gbox,gd = normalize(target_mask)
        w,h = donor_mask.size
        if target_mask.size != (w,h) or source.shape != (h,w,3):
            raise ValueError("incompatible rigid-layer canvas")
        raw_s = np.asarray([p["image"] for p in points],dtype=float)
        raw_t = np.asarray([p["guide"] for p in points],dtype=float)
        if (raw_s.shape != (len(points),2) or raw_t.shape != raw_s.shape or not
                all(np.isfinite(xy).all() and xy.min()>=0 and xy.max()<=100 for xy in (raw_s,raw_t))):
            raise ValueError("invalid object feature coordinates")
        src = project(src_norm, raw_s * [w/100,h/100])
        dst = project(dst_norm, raw_t * [w/100,h/100])
        span = np.ptp(src, axis=0)
        if span.min() < .12:
            raise ValueError("observations cover too little of the visible object")
        threshold = .035
        rng = random.Random(74231)
        n = len(points)
        if math.comb(n,4) <= 192:
            samples = combinations(range(n),4)
        else:
            samples = (rng.sample(range(n),4) for _ in range(192))
        best = None
        for subset in samples:
            take = list(subset)
            candidate = fit(src[take],dst[take])
            if candidate is None:
                continue
            try:
                err = np.linalg.norm(project(candidate,src)-dst,axis=1)
            except ValueError:
                continue
            score = (int((err<=threshold).sum()), -float(np.minimum(err,threshold).sum()))
            if best is None or score > best[0]:
                best = (score, err<=threshold)
        if best is None or best[0][0] < max(6,math.ceil(n*.60)):
            raise ValueError("no projectivity has majority support across visible features")
        support = best[1]
        if (np.ptp(src[support],axis=0) < .58*span).any():
            raise ValueError("projective consensus covers one local part only")
        local = fit(src[support],dst[support])
        if local is None:
            raise ValueError("underconstrained rigid projection")
        # Extreme silhouette points provide four *one-dimensional* observations.
        # They constrain the measured bounds without asserting that an imaginary
        # bounding-box corner is a material point on the object.
        matte = np.asarray(donor_mask)>=128
        edge_rows = np.nonzero(matte.any(axis=1))[0]
        left = np.argmax(matte[edge_rows],axis=1)
        right = w-1 - np.argmax(matte[edge_rows,::-1],axis=1)
        outline = project(src_norm,np.column_stack((np.r_[left,right],np.tile(edge_rows,2))))
        bounds = project(dst_norm,gbox.reshape((2,2))).ravel()
        for _ in range(8):
            edges = project(local,outline)
            selected = [np.argmin(edges[:,0]), np.argmin(edges[:,1]),
                        np.argmax(edges[:,0]), np.argmax(edges[:,1])]
            xy = np.vstack((src, outline[selected]))
            predicted = project(local,xy)
            x,y = xy.T
            u,v = predicted.T
            denom = xy @ local[2,:2] + local[2,2]
            ones,zeros = np.ones(len(xy)),np.zeros(len(xy))
            jx = np.column_stack((x,y,ones,zeros,zeros,zeros,-u*x,-u*y))/denom[:,None]
            jy = np.column_stack((zeros,zeros,zeros,x,y,ones,-v*x,-v*y))/denom[:,None]
            residual = dst-predicted[:n]
            weights = np.sqrt(np.minimum(1., .028/np.maximum(1e-7,np.linalg.norm(residual,axis=1))))
            design = np.vstack((jx[:n]*weights[:,None],jy[:n]*weights[:,None],
                                2*np.array([jx[n],jy[n+1],jx[n+2],jy[n+3]])))
            target = np.r_[residual[:,0]*weights,residual[:,1]*weights,
                            2*(bounds-predicted[n:][range(4),[0,1,0,1]])]
            # Mild camera prior damps unsupported perspective at the silhouette corners.
            prior = np.diag([.04,.08,0.,.08,.04,0.,.12,.12])
            target = np.r_[target, prior @ (np.eye(3).ravel()[:8]-local.ravel()[:8])]
            delta = np.linalg.lstsq(np.vstack((design,prior)),target,rcond=None)[0]
            local.ravel()[:8] += delta
            if np.max(np.abs(delta)) < 1e-4:
                break
        matrix = np.linalg.inv(dst_norm) @ local @ src_norm
        # Protect the actual silhouette bounds as well as the internal landmark objective.
        def coefficients(forward):
            inverse = np.linalg.inv(forward)
            return tuple((inverse / inverse[2,2]).flatten()[:8])
        trial = donor_mask.transform((w,h),Image.Transform.PERSPECTIVE,coefficients(matrix),Image.Resampling.BILINEAR)
        _, obox, _ = normalize(trial)
        width, height = obox[2:]-obox[:2]
        fw, fh = gbox[2:]-gbox[:2]
        if min(fw/width,fh/height)<.80 or max(fw/width,fh/height)>1.25:
            raise ValueError("projected subject framing displaced too far")
        # Semantic features describe the physical subject, while the guide may simplify
        # its silhouette. Fit internal junctions with a one-percent margin on each
        # frame edge instead of forcing all four extremes to coincide exactly.
        margin = np.array((w, h)) * .01
        target_size = gbox[2:] - gbox[:2]
        mapped_size = obox[2:] - obox[:2]
        lo = np.max((target_size - 2*margin) / mapped_size)
        hi = np.min((target_size + 2*margin) / mapped_size)
        if lo > hi:
            raise ValueError("projected subject shape misses guide bounds")
        gain = np.clip(1.,lo,hi)
        minimum = np.maximum(gbox[:2] - margin - gain*obox[:2], gbox[2:] - margin - gain*obox[2:])
        maximum = np.minimum(gbox[:2] + margin - gain*obox[:2], gbox[2:] + margin - gain*obox[2:])
        shift = np.clip([0.,0.],minimum,maximum)
        matrix = np.array([[gain,0,shift[0]],[0,gain,shift[1]],[0,0,1.]]) @ matrix
        local = dst_norm @ matrix @ np.linalg.inv(src_norm)
        local /= local[2,2]
        l,t,r,b = sbox
        locations = np.array([(x,y) for x in (l,(l+r)/2,r) for y in (t,(t+b)/2,b)])
        positions = project(src_norm,locations)
        sample = project(local,positions)
        eps = .0001
        jx = (project(local,positions+[eps,0])-sample)/eps
        jy = (project(local,positions+[0,eps])-sample)/eps
        jacobians = np.stack((jx,jy),axis=-1)
        sv = np.linalg.svd(jacobians,compute_uv=False)
        if (np.linalg.det(jacobians)<=0).any() or sv.min() < .58 or sv.max()>1.63 or (sv[:,0]/sv[:,1]).max()>1.80:
            raise ValueError("projectivity overcompresses or stretches part of the subject")
        unit_rigid_scale = math.sqrt(fw*fh/((r-l)*(b-t)))*sd/gd
        rigid_error = np.linalg.norm(unit_rigid_scale*src-dst,axis=1)*gd
        new_error = np.linalg.norm(project(local,src)-dst,axis=1)*gd
        rigid_med, new_med = np.median(rigid_error), np.median(new_error)
        if (rigid_med-new_med < max(1., .18*rigid_med) or
                np.minimum(new_error,.10*gd).mean() >= np.minimum(rigid_error,.10*gd).mean()):
            raise ValueError("projective fit does not improve over single scale and translation")
        rgba = Image.fromarray(source).convert("RGBA")
        rgba.putalpha(donor_mask)
        result = rgba.convert("RGBa").transform((w,h),Image.Transform.PERSPECTIVE,coefficients(matrix),Image.Resampling.BICUBIC)
        warped = np.asarray(result,dtype=float)
        report = {"created":True,"features":n,"inliers":int(support.sum()),
                  "error_rigid_median_px":round(float(rigid_med),2),"error_projective_median_px":round(float(new_med),2),
                  "relative_local_scales":[round(float(sv.min()),3),round(float(sv.max()),3)],
                  "source_to_guide_pixels":(matrix/matrix[2,2]).tolist()}
        return warped[:,:,:3], warped[:,:,3:4]/255, report
    except (ValueError, KeyError, TypeError, np.linalg.LinAlgError) as exc:
        return None,None,{"created":False,"reason":str(exc)}
