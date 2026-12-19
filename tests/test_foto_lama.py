"""Foto lama hanya diterima bila setiap foto berstatus historis berdasarkan pernyataan pemilik; sintetis dan tak dikenal ditolak."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.cv_study import ATTESTED, verify_attested


class AttestedGate(unittest.TestCase):
    def test_only_attested_photos_pass(self):
        with tempfile.TemporaryDirectory() as folder:
            register = Path(folder) / "seleksi.csv"
            register.write_text(f"id,sha256,status_provenance\na,aaa,{ATTESTED}\nb,bbb,separate_series_unverified\n")
            verify_attested(pd.DataFrame({"sha256": ["aaa"]}), register)
            for bad in ("bbb", "tidak_tercatat"):
                with self.assertRaisesRegex(ValueError, "ditolak"):
                    verify_attested(pd.DataFrame({"sha256": ["aaa", bad]}), register)


if __name__ == "__main__":
    unittest.main()
