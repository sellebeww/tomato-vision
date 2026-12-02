"""Perilaku berkas iPhone nyata: JPEG multi-gambar (MPO), profil warna lebar, pecahan detik EXIF."""
import io
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts.ingest_kamera import build, ingest, verify_research
from src.config import CLASS_NAMES
from src.preprocessing import load_image
from src.workspace import import_own_photo
from tests.test_ingest_kamera import TODAY, noise, photo

DISPLAY_P3 = Path("/System/Library/ColorSync/Profiles/Display P3.icc")


def mpo_bytes():
    """JPEG dengan gambar kedua (seperti gain map HDR iPhone)."""
    buffer = io.BytesIO()
    noise(1, (320, 240)).save(buffer, "MPO", save_all=True, append_images=[noise(2, (160, 120))])
    return buffer.getvalue()


class IphoneFileTest(unittest.TestCase):
    def test_mpo_is_loaded_from_primary_frame(self):
        data = mpo_bytes()
        plain = io.BytesIO()
        with Image.open(io.BytesIO(data)) as image:
            self.assertEqual((image.format, image.n_frames), ("MPO", 2))
            image.convert("RGB").save(plain, "PNG")
        plain.seek(0)
        np.testing.assert_array_equal(load_image(io.BytesIO(data), 64), load_image(plain, 64))

    def test_mpo_can_be_imported_by_local_app(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch("src.workspace.annotation_snapshot", return_value={"rows": []}), \
                patch("src.workspace.RAW_DATA_DIR", Path(tmp)), patch("src.workspace.init_labels"):
            result = import_own_photo(mpo_bytes(), "IMG_1.jpg")
            self.assertFalse(result["duplicate"])
            self.assertEqual(len(list(Path(tmp).glob("UPLOAD_*.jpg"))), 1)

    def test_animation_is_still_rejected(self):
        buffer = io.BytesIO()
        noise(1, (64, 64)).save(buffer, "PNG", save_all=True, append_images=[noise(2, (64, 64))])
        buffer.seek(0)
        with self.assertRaisesRegex(ValueError, "multi-frame"):
            load_image(buffer, 64)

    @unittest.skipUnless(DISPLAY_P3.is_file(), "profil Display P3 hanya tersedia di macOS")
    def test_display_p3_is_converted_to_srgb(self):
        # Nilai (200,40,30) di Display P3 lebih jenuh daripada angka yang sama di sRGB.
        buffer = io.BytesIO()
        Image.new("RGB", (64, 64), (200, 40, 30)).save(buffer, "PNG", icc_profile=DISPLAY_P3.read_bytes())
        buffer.seek(0)
        red, green, blue = load_image(buffer, 64)[32, 32] * 255
        self.assertGreater(red, 212)
        self.assertLess(green, 32)

    def test_broken_profile_is_an_error(self):
        buffer = io.BytesIO()
        noise(3, (64, 64)).save(buffer, "PNG", icc_profile=b"bukan profil")
        buffer.seek(0)
        with self.assertRaisesRegex(ValueError, "[Pp]rofil warna"):
            load_image(buffer, 64)


@unittest.skipUnless(shutil.which("sips"), "konversi HEIC memakai sips (macOS)")
class HeicTest(unittest.TestCase):
    def test_heic_import_and_dataset_build_keep_upright_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folders = []
            for number in range(9):
                label = CLASS_NAMES[number % 3]
                source = root / "impor" / f"K2-{number // 3 + 1:03d}_{label}"   # mode bertahap: buah sama
                for angle in range(4):
                    jpeg = root / "sementara.jpg"
                    # orientasi 6: sensor mendatar, tampil tegak
                    photo(jpeg, number * 4 + angle, f"2026:12:{3 + number % 3:02d} 08:{number:02d}:{angle:02d}", orientation=6)
                    source.mkdir(parents=True, exist_ok=True)
                    subprocess.run(["sips", "-s", "format", "heic", str(jpeg), "--out",
                                    str(source / f"IMG_{angle}.HEIC")], check=True, capture_output=True)
                folders.append(source)
            rows = ingest(folders, "Pemotret Uji", root / "arsip", root / "tidak_ada.csv", TODAY)
            self.assertEqual((len(rows), rows[0]["model"], rows[0]["lebar"], rows[0]["tinggi"]),
                             (36, "iPhone Uji", 2400, 1800))
            out = build(root / "arsip", root / "dataset")
            frame, _ = verify_research(out / "bundle", root / "arsip")
            with Image.open(frame.filepath.iloc[0]) as image:
                self.assertEqual(image.size, (840, 1120))   # diputar satu kali, bukan nol atau dua kali
            for path in (root / "arsip").rglob("*.HEIC"):
                path.chmod(0o644)


class OrderTest(unittest.TestCase):
    def test_fractional_seconds_decide_angle_order(self):
        # SubSecTimeOriginal adalah pecahan: "09" (0,09 s) < "1" (0,1 s) < "25" < "3".
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "K2-001_segar"
            for number, fraction in enumerate(["09", "1", "25", "3"]):
                photo(source / f"IMG_{9 - number}.jpg", number, "2026:12:03 08:00:00", subsec=fraction)
            rows = ingest([source], "Pemotret Uji", Path(tmp) / "arsip", Path(tmp) / "tidak_ada.csv", TODAY)
            self.assertEqual({r["sudut"]: r["nama_asli"] for r in rows},
                             {"kartu": "IMG_9.jpg", "A_samping": "IMG_8.jpg",
                              "B_atas": "IMG_7.jpg", "C_putar": "IMG_6.jpg"})

    def test_truncated_photo_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "K2-001_segar"
            for number in range(4):
                photo(source / f"IMG_{number}.jpg", number, f"2026:12:03 08:00:0{number}")
            broken = source / "IMG_3.jpg"
            broken.write_bytes(broken.read_bytes()[: broken.stat().st_size // 2])
            with self.assertRaisesRegex(ValueError, "tidak terbaca"):
                ingest([source], "Pemotret Uji", Path(tmp) / "arsip", Path(tmp) / "tidak_ada.csv", TODAY)
            self.assertFalse((Path(tmp) / "arsip").exists())


if __name__ == "__main__":
    unittest.main()
