"""Tes ringan penyusun paket revisi (tanpa TensorFlow, Office, atau artefak studi)."""
import json
import tempfile
import unittest
from pathlib import Path

from scripts.pengumpulan_perbandingan import dots, model_label, package


class PengumpulanTest(unittest.TestCase):
    def test_names_and_numbers(self):
        self.assertEqual(model_label("mobilenet_v2+regresi_logistik"), "MobileNetV2 + regresi logistik")
        self.assertEqual(model_label("cnn_baseline_augmented"), "CNN dari nol + augmentasi")
        self.assertEqual(dots(f"{3104:,}"), "3.104")

    def test_package_refuses_incomplete_output_and_leaves_target_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            output, target = Path(tmp) / "out", Path(tmp) / "submission"
            output.mkdir(), target.mkdir()
            (target / "lama.pdf").write_bytes(b"%PDF-lama")
            names = {"slides": "x-Presentation.pptx", "slides_pdf": "x-Presentation.pdf", "notebook": "x-Code.ipynb",
                     "pdf": "x-Report.pdf", "docx": "x-Report.docx", "dataset": "x-Dataset.zip", "zip": "x-Final.zip"}
            (output / "status.json").write_text(json.dumps({"berkas": names}))
            with self.assertRaisesRegex(ValueError, "Belum ada"):
                package(output, target)
            self.assertEqual([p.name for p in target.iterdir()], ["lama.pdf"])


if __name__ == "__main__":
    unittest.main()
