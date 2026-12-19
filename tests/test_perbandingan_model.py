"""Perbandingan model: fold per-grup tidak bocor, aturan pemilihan benar, probabilitas SVM valid."""
import unittest

import numpy as np
import pandas as pd

from src.perbandingan_model import FOLDS, SvmSoftmax, choose, folds_for


def fake_frame(groups=100):
    return pd.DataFrame({"group_id": np.repeat([f"g{i}" for i in range(groups)], 3), "label_idx": np.tile([0, 1, 2], groups)})


class FoldTests(unittest.TestCase):
    def test_group_never_split_and_folds_balanced(self):
        frame = fake_frame()
        for repeat in range(3):
            fold = folds_for(frame, repeat)
            self.assertTrue((frame.assign(f=fold).groupby("group_id").f.nunique() == 1).all())
            self.assertEqual(set(np.bincount(fold)), {300 // FOLDS})

    def test_repeats_differ_but_are_reproducible(self):
        frame = fake_frame()
        self.assertFalse((folds_for(frame, 0) == folds_for(frame, 1)).all())
        self.assertTrue((folds_for(frame, 0) == folds_for(frame, 0)).all())


class SelectionTests(unittest.TestCase):
    @staticmethod
    def entry(f1, loss, params=None, family="transfer", sd=0.05):
        return {"family": family, "macro_f1": f1, "macro_f1_sd_fold": sd, "log_loss": loss, "parameters": params}

    def test_tie_within_one_sd_prefers_lower_log_loss_then_fewer_parameters(self):
        results = {"a": self.entry(0.80, 0.70), "b": self.entry(0.78, 0.55), "c": self.entry(0.60, 0.10),
                   "x": self.entry(0.99, 0.01, family="acuan")}          # acuan tidak ikut dipilih
        self.assertEqual(choose(results)["model"], "b")
        results["b"], results["d"] = self.entry(0.78, 0.55, 500), self.entry(0.79, 0.55, 100)
        self.assertEqual(choose(results)["model"], "d")

    def test_clear_winner_is_kept(self):
        results = {"a": self.entry(0.90, 0.9), "b": self.entry(0.70, 0.1)}
        self.assertEqual(choose(results)["model"], "a")


class SvmTests(unittest.TestCase):
    def test_probabilities_are_valid_and_follow_the_decision(self):
        rng = np.random.default_rng(0)
        x = np.vstack([rng.normal(m, 0.3, (30, 4)) for m in (-2, 0, 2)])
        y = np.repeat([0, 1, 2], 30)
        model = SvmSoftmax().fit(x, y)
        probs = model.predict_proba(x)
        np.testing.assert_allclose(probs.sum(1), 1)
        self.assertGreater((probs.argmax(1) == y).mean(), 0.9)


if __name__ == "__main__":
    unittest.main()
