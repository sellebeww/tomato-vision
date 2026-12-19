import csv
import hashlib
import json
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

from src.integrity import audit_log, build, export, sign, verify
from src.provenance import STATUSES

HISTORICAL = "historical_owner_attested"
FIELDS = ["id", "sha256", "label", "status_provenance", "bukti_kamera", "file", "asal"]


class IntegrityTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.cleanup)
        self.root = Path(self.tmp.name, "proyek")
        self.raw = self.put("data/raw/own_208_segar.jpg", b"foto-a")
        self.put("data/kurasi_rumah/utama/segar/own_208_segar.jpg", b"foto-a")
        archive = self.root / "data/sumber/Z.zip"
        archive.parent.mkdir(parents=True)
        with zipfile.ZipFile(archive, "w") as handle:
            handle.writestr("fresh/x.jpg", b"foto-b")
        self.rows = [
            dict(id="own_208_segar", sha256=hashlib.sha256(b"foto-a").hexdigest(), label="segar",
                 status_provenance=HISTORICAL, bukti_kamera="tidak_ada", file="utama/segar/own_208_segar.jpg",
                 asal="data/raw/own_208_segar.jpg"),
            dict(id="d200_001_segar", sha256=hashlib.sha256(b"foto-b").hexdigest(), label="segar",
                 status_provenance=HISTORICAL, bukti_kamera="tidak_ada", file="", asal="Z.zip:fresh/x.jpg")]
        self.records(self.rows)
        self.put("docs/DATASET.md", b"isi dokumen")

    def cleanup(self):
        for path in Path(self.tmp.name).rglob("*"):
            path.chmod(0o755 if path.is_dir() else 0o644)
        self.tmp.cleanup()

    def put(self, name, data):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def records(self, rows):
        folder = self.root / "data/kurasi_rumah"
        (folder / "status").mkdir(parents=True, exist_ok=True)
        tables = {folder / "seleksi.csv": rows}
        tables.update({folder / "status" / f"{s}.csv": [r for r in rows if r["status_provenance"] == s]
                       for s in STATUSES})
        for path, chosen in tables.items():
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, FIELDS)
                writer.writeheader()
                writer.writerows(chosen)

    def assertDetected(self, text, **options):
        problems = verify(self.root, **options)[0]
        self.assertTrue(any(text in p for p in problems), f"{text!r} tidak ada dalam {problems}")

    def test_photo_changes_are_detected(self):
        build(self.root, "awal")
        self.assertEqual(verify(self.root)[:2], ([], "BELUM DITANDATANGANI"))
        self.raw.write_bytes(b"diganti")
        self.assertDetected("foto berubah atau diganti: data/raw/own_208_segar.jpg")
        self.raw.write_bytes(b"foto-a")
        moved = self.raw.rename(self.raw.with_name("own_999_busuk.jpg"))
        self.assertDetected("foto berganti nama: data/raw/own_208_segar.jpg -> data/raw/own_999_busuk.jpg")
        moved.unlink()
        self.assertDetected("foto hilang: data/raw/own_208_segar.jpg")
        self.raw.write_bytes(b"foto-a")
        self.put("data/raw/baru.jpg", b"baru")
        self.assertDetected("foto ditambahkan: data/raw/baru.jpg")
        (self.root / "data/raw/baru.jpg").unlink()
        with zipfile.ZipFile(self.root / "data/sumber/Z.zip", "w") as handle:
            handle.writestr("fresh/x.jpg", b"palsu")
        self.assertDetected("foto berubah atau diganti: data/sumber/Z.zip!fresh/x.jpg")

    def test_label_status_and_document_changes_are_detected(self):
        build(self.root, "awal")
        self.records([dict(self.rows[0], label="busuk"), self.rows[1]])
        self.assertDetected("label berubah: own_208_segar segar -> busuk")
        self.assertDetected("tidak sesuai namanya")
        with self.assertRaisesRegex(ValueError, "tidak sesuai namanya"):
            build(self.root, "coba segel label salah")
        self.records([dict(self.rows[0], status_provenance="original_camera_verified"), self.rows[1]])
        self.assertDetected("status_provenance berubah: own_208_segar")
        with self.assertRaisesRegex(ValueError, "tanpa bukti kamera"):
            build(self.root, "naikkan status tanpa bukti")
        self.records(self.rows)
        self.assertEqual(verify(self.root)[0], [])
        self.put("docs/DATASET.md", b"diubah diam-diam")
        self.assertDetected("dokumen berubah: docs/DATASET.md")
        self.put("data/annotations.csv", f"filepath,sha256,label\nx,{self.rows[0]['sha256']},busuk\n".encode())
        self.assertDetected("annotations.csv: label own_208_segar berbeda")
        self.put("data/arsip_dataset/labels.csv",
                 f"id,sha256,label,status_provenance\nown_208,{'0' * 64},busuk,{HISTORICAL}\n".encode())
        self.assertDetected("labels.csv tidak sinkron dengan seleksi.csv: own_208")

    def test_manifest_requires_reason_and_parent_and_keeps_history(self):
        build(self.root, "awal")
        with self.assertRaisesRegex(ValueError, "Alasan"):
            build(self.root, " ")
        self.assertEqual(build(self.root, "tanpa perubahan"), [])
        self.put("data/olahan/poles.jpg", b"hasil-olahan")
        with self.assertRaisesRegex(ValueError, "tanpa hubungan induk"):
            build(self.root, "tambah olahan")
        self.put("integrity/induk.csv",
                 f"lokasi,induk_sha256,proses\ndata/olahan/poles.jpg,{'0' * 64},crop\n".encode())
        with self.assertRaisesRegex(ValueError, "induk tidak dikenal"):
            build(self.root, "tambah olahan")
        self.put("integrity/induk.csv",
                 f"lokasi,induk_sha256,proses\ndata/olahan/poles.jpg,{self.rows[0]['sha256']},crop\n".encode())
        changes = build(self.root, "tambah olahan")
        self.assertIn(("data/olahan/poles.jpg", "ditambahkan"), [(c["berkas"], c["jenis"]) for c in changes])
        self.put("docs/DATASET.md", b"revisi")
        change, = build(self.root, "revisi dokumen")
        self.assertEqual((change["berkas"], change["jenis"]), ("docs/DATASET.md", "diubah"))
        self.assertNotEqual(change["sha_sebelum"], change["sha_sesudah"])
        entries, broken = audit_log(self.root)
        self.assertEqual(([e["alasan"] for e in entries], broken),
                         (["awal", "tambah olahan", "revisi dokumen"], []))
        self.assertEqual(len(list((self.root / "integrity/riwayat").glob("*.json"))), 2)
        self.assertEqual(verify(self.root)[0], [])

    def test_manifest_and_log_tampering_is_detected(self):
        build(self.root, "awal")
        log = self.root / "integrity/audit.jsonl"
        original = log.read_text()
        entry = json.loads(original)
        entry["alasan"] = "ditulis ulang"
        log.write_text(json.dumps(entry) + "\n")
        self.assertDetected("rantai log audit putus")
        log.write_text("")
        self.assertDetected("log audit tidak sama")
        log.write_text(original)
        table = self.root / "integrity/foto.csv"
        table.write_text(table.read_text().replace("segar", "busuk", 1))
        self.assertDetected("manifest foto.csv berubah")

    @unittest.skipUnless(shutil.which("ssh-keygen"), "butuh ssh-keygen")
    def test_signature_and_readonly_export(self):
        build(self.root, "awal")
        keys = [Path(self.tmp.name, name) for name in ("kunci_a", "kunci_b")]
        for key in keys:
            subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
        self.assertDetected("belum ditandatangani", require_signature=True)
        pinned = sign(self.root, keys[0])
        problems, note, _ = verify(self.root, pinned=pinned, require_signature=True)
        self.assertEqual(problems, [])
        self.assertTrue(note.startswith("sah"))
        with self.assertRaisesRegex(ValueError, "Kunci berbeda"):
            sign(self.root, keys[1])

        target, _ = export(self.root, Path(self.tmp.name, "arsip"))
        self.assertEqual(verify(target, pinned=pinned)[0], [])
        self.assertFalse((target / "data/raw/own_208_segar.jpg").stat().st_mode & 0o222)
        with self.assertRaisesRegex(ValueError, "tidak ditimpa"):
            export(self.root, Path(self.tmp.name, "arsip"))

        # penyerang membangun ulang manifest sesudah mengubah dokumen: tanda tangan lama tidak berlaku
        self.put("docs/DATASET.md", b"diubah lalu disegel ulang")
        build(self.root, "segel ulang")
        self.assertDetected("belum ditandatangani", pinned=pinned)
        old = next((self.root / "integrity/riwayat").glob("*.sig"))
        shutil.copy(old, self.root / "integrity/segel.json.sig")
        self.assertDetected("tanda tangan tidak cocok")
        (self.root / "integrity/segel.json.sig").unlink()
        (self.root / "integrity/penandatangan").unlink()
        sign(self.root, keys[1])
        self.assertDetected("ditandatangani kunci lain", pinned=pinned)
        seal = self.root / "integrity/segel.json"
        seal.write_text(seal.read_text() + " ")
        self.assertDetected("tanda tangan tidak cocok")


if __name__ == "__main__":
    unittest.main()
