import csv
import hashlib
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.provenance import STATUSES, annotate, check

FIELDS = ["id", "sha256", "status_provenance", "bukti_kamera", "file", "asal"]


class ProvenanceTest(unittest.TestCase):
    def write(self, root, rows):
        folder = root / "data/kurasi_rumah"
        (folder / "status").mkdir(parents=True, exist_ok=True)
        for path, chosen in [(folder / "seleksi.csv", rows)] + [
                (folder / "status" / f"{s}.csv", [r for r in rows if r["status_provenance"] == s]) for s in STATUSES]:
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, FIELDS)
                writer.writeheader()
                writer.writerows(chosen)

    def test_status_is_applied_and_unsupported_claims_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            photo = root / "data/kurasi_rumah/utama/a.jpg"
            photo.parent.mkdir(parents=True)
            photo.write_bytes(b"a")
            row = dict(id="a", sha256=hashlib.sha256(b"a").hexdigest(),
                       status_provenance="personal_ai_processed_owner_attested", bukti_kamera="tidak_ada",
                       file="utama/a.jpg", asal="x")
            self.write(root, [row])
            self.assertEqual(check(root)[0], [])
            frame = annotate(pd.DataFrame({"sha256": [row["sha256"], "tidak-tercatat"]}), root)
            self.assertEqual(list(frame.provenance_status),
                             ["personal_ai_processed_owner_attested", "unknown_unverified"])

            self.write(root, [dict(row, status_provenance="original_camera_verified")])
            self.assertIn("tanpa bukti kamera", check(root)[0][0])
            self.write(root, [dict(row, status_provenance="terverifikasi")])
            self.assertTrue(check(root)[0])
            with self.assertRaises(ValueError):
                annotate(pd.DataFrame({"sha256": ["x"]}), root)
            self.write(root, [row])
            photo.write_bytes(b"b")
            self.assertIn("berubah", check(root)[0][0])


if __name__ == "__main__":
    unittest.main()
