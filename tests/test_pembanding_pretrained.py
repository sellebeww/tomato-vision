"""Pembanding pretrained hanya boleh menilai development. Fitur MobileNet diganti agar tes tidak butuh internet."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.baselines import color_features
from src.pembanding_pretrained import compare


class PretrainedReferenceTest(unittest.TestCase):
    def test_locked_test_is_never_scored(self):
        with tempfile.TemporaryDirectory() as tmp:
            labels = np.tile([0, 1, 2], 6)
            frame = pd.DataFrame({"label_idx": labels, "role": ["dev"] * 12 + ["test"] * 6,
                                  "fold": [0] * 6 + [1] * 6 + [-1] * 6})
            frame.to_csv(Path(tmp, "frame.csv"), index=False)
            np.savez(Path(tmp, "tensors.npz"), x=np.random.default_rng(0).integers(0, 255, (18, 32, 32, 3), np.uint8))
            with patch("src.pembanding_pretrained.mobilenet_features", color_features):
                result = compare(tmp)
            self.assertEqual([r["n_images"] for r in result.values()], [12, 12])


if __name__ == "__main__":
    unittest.main()
