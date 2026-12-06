import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw, ImageChops

from movie.opening_registration import register


class OpeningRegistrationTests(unittest.TestCase):
    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        root = Path(self.work.name)
        self.guide, self.frame, self.out = (root/name for name in ("guide.png", "photo.png", "registered.png"))
        self.points = [{"name": name, "guide": list(q), "image": list(p)} for name, q, p in (
            ("edge west", (28, 40), (36, 42)), ("edge east", (68, 40), (64, 42)),
            ("bottom west", (28, 67), (36, 62)), ("bottom east", (68, 67), (64, 62)),
            ("landmark", (76, 22), (75, 23)))]
        im = Image.new("RGB", (200, 120), "#2f3346")
        guide = Image.new("RGB", im.size, "#00ff00")
        guide.save(self.guide)
        draw = ImageDraw.Draw(im)
        self.colors = ["#ff0000", "#00ffff", "#ffff00", "#ff00ff", "#ffffff"]
        for mark, col in zip(self.points, self.colors):
            x, y = self.pixels(mark["image"])
            draw.rectangle((x-2, y-2, x+2, y+2), fill=col)
        im.save(self.frame)

    @staticmethod
    def pixels(pair):
        return round(2*pair[0]), round(1.2*pair[1])

    def test_deforms_photograph_to_measured_positions_and_fixes_corners(self):
        result = register(self.guide, self.frame, self.out, self.points)
        self.assertTrue(result["created"], result)
        with Image.open(self.out) as dst, Image.open(self.frame) as original:
            for mark in self.points:
                actual = dst.getpixel(self.pixels(mark["guide"]))
                expected = original.getpixel(self.pixels(mark["image"]))
                self.assertLess(max(abs(a-b) for a,b in zip(actual, expected)), 5)
            self.assertEqual(dst.getpixel((199, 119)), original.getpixel((199, 119)))

    def test_identity_preserves_photographic_frame(self):
        for pt in self.points:
            pt["guide"] = pt["image"]
        result = register(self.guide, self.frame, self.out, self.points)
        self.assertTrue(result["created"], result)
        with Image.open(self.out) as dst, Image.open(self.frame) as original:
            self.assertIsNone(ImageChops.difference(dst, original).getbbox())

    def test_rejects_local_stretch_without_overwriting(self):
        self.out.write_bytes(b"older result")
        self.points[0]["image"] = [47, 42]
        self.points[1]["image"] = [48, 42]
        result = register(self.guide, self.frame, self.out, self.points)
        self.assertFalse(result["created"])
        self.assertIn("deformation", result["reason"])
        self.assertEqual(self.out.read_bytes(), b"older result")

    def test_rejects_folded_triangle(self):
        points = [{"name": str(i), "guide": guide, "image": photo}
                  for i, (guide, photo) in enumerate([
                      ((40, 35), (58, 35)), ((58, 35), (40, 35)),
                      ((58, 65), (40, 65)), ((40, 65), (58, 65))])]
        result = register(self.guide, self.frame, self.out, points)
        self.assertFalse(result["created"])
        self.assertFalse(self.out.exists())

    def test_rejects_insufficient_or_ambiguous_observations(self):
        self.assertFalse(register(self.guide, self.frame, self.out, self.points[:3])["created"])
        extra = {"name": "ambiguous", "guide": self.points[0]["guide"], "image": [38, 46]}
        self.assertFalse(register(self.guide, self.frame, self.out, self.points+[extra])["created"])
        self.assertFalse(self.out.exists())


class SingleProjectivityTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np = np
        self.w, self.h = 200, 150
        self.mask = Image.new("L", (self.w,self.h))
        ImageDraw.Draw(self.mask).polygon([(28,34),(77,28),(147,38),(163,93),(96,116),(33,88)],fill=255)
        # Interior and silhouette landmarks shared by a rigid object.
        self.sites = np.array([(34,44),(49,38),(75,30),(120,38),(144,43),(153,65),
                               (158,88),(126,102),(97,114),(74,102),(43,88),(34,75)],dtype=float)
        self.rgb = np.broadcast_to(np.array((32,143,81),dtype=np.uint8),(self.h,self.w,3))

    def fit(self, matrix, corrupt_last=False):
        from movie.opening_registration import project_subject
        np = self.np
        transformed = np.column_stack((self.sites,np.ones(len(self.sites)))) @ matrix.T
        dest = transformed[:,:2] / transformed[:,2,None]
        inverse = np.linalg.inv(matrix)
        coeff = (inverse/inverse[2,2]).ravel()[:8]
        target = self.mask.transform(self.mask.size,Image.Transform.PERSPECTIVE,tuple(coeff),Image.Resampling.BILINEAR)
        if corrupt_last:
            dest[-1] += (25,8)
        def pct(x):
            return list(x / (self.w,self.h) * 100.)
        points = [{"name":str(i),"guide":pct(q),"image":pct(p)} for i,(p,q) in enumerate(zip(self.sites,dest))]
        return project_subject(self.rgb,target,self.mask,points)

    def test_robust_single_projectivity_improves_landmarks_without_duplicating_colors(self):
        np=self.np
        matrix=np.array([[1.05,.17,-7],[.025,1.06,-4],[.0006,-.00045,1.]])
        rgb, alpha, report=self.fit(matrix,corrupt_last=True)
        self.assertTrue(report["created"],report)
        self.assertLess(report["inliers"],12)
        self.assertLess(report["error_projective_median_px"],report["error_rigid_median_px"])
        self.assertGreater(np.count_nonzero(alpha>.95),5000)
        self.assertTrue(np.allclose(np.median(rgb[alpha[:,:,0]>.99],axis=0),[32,143,81],atol=1))

    def test_keeps_similarity_when_its_landmarks_already_match(self):
        rgb, alpha, report=self.fit(self.np.eye(3))
        self.assertFalse(report["created"])
        self.assertIsNone(rgb)
        self.assertIsNone(alpha)
