import unittest

from PIL import Image, ImageDraw

from movie.camera_silhouette import _assign_bounds


def mask(rect):
    image = Image.new("L", (100, 100))
    ImageDraw.Draw(image).rectangle(rect, fill=255)
    return image


def observations(name, points):
    return [{"entity": name, "photo_xy": p} for p in points]


class CameraBoundsTests(unittest.TestCase):
    def test_whole_visible_instance_associated_with_its_own_points(self):
        photo = [mask((12, 20, 42, 64)), mask((60, 15, 90, 70))]
        pairs = observations("one", [[15, 25], [35, 53], [24, 39]])
        pairs += observations("two", [[65, 62], [80, 22], [73, 44]])
        self.assertEqual(_assign_bounds(photo, pairs, ["one", "two"]),
                         {"one": [12, 20, 43, 65], "two": [60, 15, 91, 71]})

    def test_cropped_occluded_or_merged_masks_cannot_constrain_whole_mesh(self):
        points = observations("one", [[20, 26], [30, 34], [40, 44]])
        self.assertEqual(_assign_bounds([mask((0, 10, 50, 50))], points, ["one"]), {})
        self.assertEqual(_assign_bounds([mask((10, 10, 60, 65)), mask((42, 15, 72, 60))], points, ["one"]), {})
        self.assertEqual(_assign_bounds([mask((10, 10, 60, 65)), mask((61, 30, 80, 50))], points, ["one"]), {})
        points += observations("two", [[26, 16], [55, 60], [38, 55]])
        self.assertEqual(_assign_bounds([mask((10, 10, 60, 65))], points, ["one", "two"]), {})
