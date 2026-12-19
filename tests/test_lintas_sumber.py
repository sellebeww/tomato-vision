"""Tes logika baru: label parsial (EM), peta fokus (pointing game), pemotongan otomatis tomat."""
import unittest

import numpy as np
from PIL import Image, ImageDraw

from src.data_khatun import tomato_box
from src.lintas_sumber import BUSUK, SEGAR, TIDAK, PartialHead, assemble, balanced, nearest_train_similarity
from src.peta_fokus import GRID, SIZE, cell_masks, freshness_index, letterbox_boxes, score


class PartialHeadTest(unittest.TestCase):
    def test_set_label_goes_to_the_consistent_class(self):
        """Gambar berlabel {tidak_segar, busuk} yang mirip contoh busuk harus dicondongkan ke busuk, bukan segar."""
        rng = np.random.default_rng(0)
        centers = np.array([[0, 0], [5, 0], [0, 5]], float)       # segar, tidak_segar, busuk
        labels = np.repeat([SEGAR, TIDAK, BUSUK], 40)
        own = centers[labels] + rng.normal(0, 0.5, (120, 2))
        sets = centers[BUSUK] + rng.normal(0, 0.5, (60, 2))
        allowed = np.vstack([np.eye(3, dtype=bool)[labels], np.tile([False, True, True], (60, 1))])
        model = PartialHead(c=1.0).fit(np.vstack([own, sets]), allowed, np.ones(180))
        pred = model.predict_proba(sets).argmax(1)
        self.assertGreater((pred == BUSUK).mean(), 0.9)           # bukan sekadar "bukan segar": EM memilih busuk
        self.assertEqual((pred == SEGAR).sum(), 0)

    def test_exact_labels_need_no_em(self):
        x = np.vstack([np.random.default_rng(1).normal(c, 0.3, (20, 2)) for c in ([0, 0], [4, 0], [0, 4])])
        y = np.repeat([0, 1, 2], 20)
        model = PartialHead().fit(x, np.eye(3, dtype=bool)[y], np.ones(60))
        self.assertGreater((model.predict_proba(x).argmax(1) == y).mean(), 0.95)

    def test_assemble_weights_and_sets(self):
        own, y = np.zeros((4, 2)), np.array([0, 1, 2, 0])
        data = {"kq": {"latih": (np.ones((3, 2)), np.tile([False, True, True], (3, 1)))}}
        x, allowed, w = assemble(own, y, ("kq",), data, 0.3)
        self.assertEqual(x.shape, (7, 2))
        self.assertTrue((w[:4] == 1).all() and np.allclose(w[4:], 0.3))
        self.assertEqual(allowed[4:].sum(1).tolist(), [2, 2, 2])

    def test_balanced(self):
        truth = np.array([True, True, False, False])
        self.assertEqual(balanced(truth, np.array([True, False, False, False])), 0.75)


class FocusTest(unittest.TestCase):
    def test_letterbox_box_mapping(self):
        mapped, content = letterbox_boxes(500, 400, [(0, 0, 500, 400)])      # seluruh gambar
        self.assertEqual(content, (0, 22, 224, 201))
        self.assertTrue(np.allclose(mapped[0], (0, 22, 224, 201), atol=0.5))

    def test_pointing_game_scoring(self):
        drops = np.zeros((GRID, GRID))
        drops[2, 2] = 0.5
        content = (0, 0, SIZE, SIZE)
        centre_box = [(90, 90, 134, 134)]                                     # hanya sel tengah
        inside, in_content = cell_masks(centre_box, content)
        hit, chance, mass = score(drops, inside, in_content)
        self.assertTrue(hit)
        self.assertAlmostEqual(chance, 1 / 25)
        self.assertAlmostEqual(mass, 1.0)
        drops[2, 2], drops[0, 0] = 0, 0.5
        self.assertFalse(score(drops, inside, in_content)[0])

    def test_freshness_index(self):
        self.assertAlmostEqual(float(freshness_index([0.6, 0.2, 0.2])), 70.0)
        self.assertEqual(float(freshness_index([0, 0, 1])), 0.0)
        self.assertEqual(float(freshness_index([1, 0, 0])), 100.0)


class AutoCropTest(unittest.TestCase):
    def test_box_around_red_object_on_gray_table(self):
        image = Image.new("RGB", (400, 300), (200, 195, 185))
        ImageDraw.Draw(image).ellipse((250, 80, 330, 160), fill=(200, 30, 20))
        left, top, right, bottom = tomato_box(image)
        self.assertLessEqual(left, 250)
        self.assertGreaterEqual(right, 330)
        self.assertLessEqual(top, 80)
        self.assertGreaterEqual(bottom, 160)
        self.assertLess(right - left, 200)

    def test_no_tomato_returns_none(self):
        self.assertIsNone(tomato_box(Image.new("RGB", (200, 200), (200, 195, 185))))


class TwinTest(unittest.TestCase):
    def test_nearest_train_similarity_stays_within_part(self):
        """Foto uji dibandingkan hanya dengan foto latih bagian yang sama; foto latih tidak diberi nilai."""
        kh = {"x": np.array([[1, 0], [1, 0.01], [0, 1], [0.01, 1]], float),
              "bagian": np.array(["a", "a", "b", "b"]), "uji": np.array([False, True, False, True])}
        near = nearest_train_similarity(kh)
        self.assertTrue(np.isnan(near[[0, 2]]).all())
        self.assertGreater(near[1], 0.99)
        self.assertGreater(near[3], 0.99)
        kh["bagian"] = np.array(["a", "b", "b", "a"])     # kembarannya kini beda bagian
        self.assertLess(nearest_train_similarity(kh)[1], 0.1)


if __name__ == "__main__":
    unittest.main()
