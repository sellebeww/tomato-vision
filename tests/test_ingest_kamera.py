import tempfile
import unittest
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.cocokkan_sumber import match
from scripts.ingest_kamera import build, digest, ingest, read_register, verify
from src.manifest import load_bundle

TODAY = date(2026, 12, 20)


def noise(seed, size):
    small = np.random.default_rng(seed).integers(0, 256, (12, 16, 3), dtype=np.uint8)
    return Image.fromarray(small).resize(size, Image.Resampling.BICUBIC)


def photo(path, seed, when, model="iPhone Uji", software="18.1", size=(2400, 1800), make="Apple", subsec="",
          orientation=None):
    """JPEG buatan untuk tes saja; EXIF-nya bukan bukti apa pun."""
    exif = Image.Exif()
    exif[271], exif[272], exif[305] = make, model, software
    if orientation:
        exif[274] = orientation
    detail = {tag: value for tag, value in ((36867, when), (37521, subsec)) if value}
    if detail:
        exif[0x8769] = detail  # ditetapkan utuh: Pillow lama tidak menulis sub-IFD yang diubah lewat get_ifd
    path.parent.mkdir(parents=True, exist_ok=True)
    noise(seed, size).save(path, "JPEG", exif=exif)


def folder(root, sample, label, day, seed, **options):
    target = root / f"{sample}_{label}"
    for i in range(4):  # nama dibalik: urutan sudut harus mengikuti waktu, bukan nama
        photo(target / f"IMG_{9 - i}.jpg", seed * 10 + i, f"2026:12:{day:02d} 08:00:0{i}", **options)
    return target


class IngestKameraTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source, self.archive = self.root / "sumber", self.root / "arsip"
        self.addCleanup(self.tmp.cleanup)

    def load(self, *folders):
        return ingest(folders, "Pemotret Uji", self.archive, self.root / "tidak_ada.csv", TODAY)

    def test_import_verify_build(self):
        folders = [folder(self.source, f"K2-00{n}", label, day, n * 10 + day)
                   for n in (1, 2, 3, 4) for day, label in ((1, "segar"), (5, "tidak_segar"), (9, "busuk"))]
        before = {p: digest(p) for f in folders for p in f.iterdir()}
        rows = self.load(*folders[:-1])  # buah ke-4 belum busuk
        self.assertEqual(len(rows), 44)
        first = [r for r in rows if r["sample_id"] == "K2-001" and r["label"] == "segar"]
        self.assertEqual([(r["sudut"], r["nama_asli"]) for r in first],
                         [("kartu", "IMG_9.jpg"), ("A_samping", "IMG_8.jpg"),
                          ("B_atas", "IMG_7.jpg"), ("C_putar", "IMG_6.jpg")])
        self.assertEqual((first[0]["model"], first[0]["waktu_ambil"]), ("iPhone Uji", "2026:12:01 08:00:00"))
        for source, value in before.items():
            self.assertEqual(digest(source), value)
        for row in rows:
            stored = self.archive / row["berkas"]
            self.assertEqual(digest(stored), row["sha256"])
            self.assertFalse(stored.stat().st_mode & 0o222)
        self.assertEqual(self.load(*folders[:-1]), [])  # impor ulang tidak menggandakan
        self.assertEqual(len(read_register(self.archive)), 44)
        self.assertEqual(verify(self.archive), [])

        out = build(self.archive, self.root / "dataset")
        df, meta = load_bundle(out / "bundle")
        self.assertEqual(df.label.value_counts().to_dict(), {"segar": 12, "tidak_segar": 12, "busuk": 9})
        self.assertIn("own:k2-004", set(df.group_id))  # buah belum lengkap tetap dipakai
        self.assertEqual(meta["provenance_counts"], {"original_camera_verified": 33})
        self.assertEqual({r["status_provenance"] for r in rows}, {"original_camera_verified"})
        self.assertEqual(df.groupby("group_id").split.nunique().max(), 1)
        self.assertFalse(any("kartu" in p for p in df.filepath))
        with Image.open(df.filepath.iloc[0]) as image:
            self.assertEqual((len(image.getexif()), max(image.size)), (0, 1120))
        self.assertEqual(build(self.archive, self.root / "dataset"), out)
        self.assertEqual(verify(self.archive), [])

        stored = self.archive / rows[0]["berkas"]
        stored.chmod(0o644)
        stored.write_bytes(b"diubah")
        self.assertIn("hash berubah", verify(self.archive)[0])
        with self.assertRaises(ValueError):
            build(self.archive, self.root / "dataset")

    def test_rejects_without_copying(self):
        good = folder(self.source, "K2-001", "segar", 3, 1)
        cases = {
            "tanpa metadata perangkat": dict(make="", model=""),
            "Software bukan versi iOS": dict(software="Editor Foto 1.0"),
            "di bawah 2000 px": dict(size=(1120, 840)),
        }
        for number, (message, options) in enumerate(cases.items(), 2):
            bad = folder(self.source, f"K2-00{number}", "segar", 3, number, **options)
            with self.assertRaisesRegex(ValueError, message):
                self.load(good, bad)
        with self.assertRaisesRegex(ValueError, "di luar rentang"):
            self.load(folder(self.source, "K2-007", "segar", 25, 7))  # sesudah TODAY
        shrunk = folder(self.source, "K2-009", "segar", 3, 11)
        exif = Image.Exif()
        exif[271], exif[272] = "Apple", "iPhone Uji"
        exif[0x8769] = {36867: "2026:12:03 08:00:00", 40962: 4032, 40963: 3024}
        noise(900, (1120, 840)).save(shrunk / "IMG_9.jpg", "JPEG", exif=exif)
        with self.assertRaisesRegex(ValueError, "di bawah 2000 px"):
            self.load(shrunk)
        undated = folder(self.source, "K2-008", "segar", 3, 8)
        photo(undated / "IMG_9.jpg", 800, "")
        with self.assertRaisesRegex(ValueError, "DateTimeOriginal"):
            self.load(undated)
        with self.assertRaisesRegex(ValueError, "tidak berurutan"):
            self.load(good, folder(self.source, "K2-001", "busuk", 2, 9))
        (good / "IMG_6.jpg").rename(self.root / "pindah.jpg")
        with self.assertRaisesRegex(ValueError, "berisi 3 foto"):
            self.load(good)
        self.assertFalse(self.archive.exists())

    def test_rejects_old_photo_and_relabel(self):
        good = folder(self.source, "K2-001", "segar", 3, 1)
        old = self.root / "lama.csv"
        old.write_text(f"sha256\n{digest(good / 'IMG_9.jpg')}\n")
        with self.assertRaisesRegex(ValueError, "foto lama"):
            ingest([good], "Pemotret Uji", self.archive, old, TODAY)
        self.load(good)
        renamed = good.rename(self.source / "K2-002_segar")
        with self.assertRaisesRegex(ValueError, "sudah tercatat"):
            self.load(renamed)

    def test_match_finds_resized_copy_only(self):
        reference = self.root / "acuan"
        photo(reference / "a.jpg", 1, "", size=(1120, 840))
        original = self.root / "asli.jpg"
        photo(original, 1, "2026:11:20 07:00:00", size=(4032, 3024))
        photo(self.root / "lain.jpg", 2, "", make="", model="")
        bundle = self.root / "ekspor.zip"
        with zipfile.ZipFile(bundle, "w") as archive:
            archive.write(original, "unggahan/asli.jpg")
            archive.write(self.root / "lain.jpg", "lain.jpg")
        found, counts = match([reference], [bundle])
        self.assertEqual(counts["diperiksa"], 2)
        self.assertEqual([(f["jenis"], f["model"]) for f in found], [("mirip", "iPhone Uji")])


if __name__ == "__main__":
    unittest.main()
