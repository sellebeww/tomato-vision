"""Alur penuh 45 buah / 180 foto: impor -> dataset final -> studi -> berkas pengumpulan.

Seluruh foto di sini derau SINTETIS dengan EXIF buatan, hanya di folder sementara. Tes ini membuktikan
pipa dan gerbangnya bekerja; ia tidak menghasilkan angka penelitian apa pun.
"""
import csv
import importlib.util
import json
import shutil
import tempfile
import unittest
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd
from PIL import Image

from scripts.ingest_kamera import build, digest, ingest, progress, verify_research
from src.config import CLASS_NAMES, ExperimentConfig
from src.manifest import load_bundle, save_bundle
from tests.test_ingest_kamera import photo

TODAY = date(2026, 12, 20)
DOCUMENT_TOOLS = all(importlib.util.find_spec(m) for m in ("docx", "pptx", "nbformat", "nbclient"))
HEADINGS = ["Project of Week:", "Group Name and Class:", "Member (Name / NIM):", "Project Title", "Background",
            "Literature Study", "Data Acquisition", "Methodology", "Results", "Evaluation", "Deployment",
            "Analysis and Discussion", "References", "AI Tools used"]


def make_folders(source):
    """45 buah, 15 per kelas, empat foto; kelas diselang-seling menurut waktu."""
    folders = []
    for number in range(45):
        label = CLASS_NAMES[number % 3]
        folder = source / f"K2-{number + 1:03d}_{label}"
        for angle in range(4):
            photo(folder / f"IMG_{number:02d}{angle}.jpg", number * 4 + angle,
                  f"2026:12:03 {8 + number // 15:02d}:{number % 15:02d}:{angle * 10:02d}")
        folders.append(folder)
    return folders


def make_template(path):
    """Tiruan struktur template resmi: satu tabel satu kolom, tiap bagian punya sel berisi elipsis."""
    import docx
    document = docx.Document()
    table = document.add_table(rows=0, cols=1)
    for heading in HEADINGS:
        cell = table.add_row().cells[0]
        cell.text = heading
        if heading.startswith("Member"):
            cell.add_paragraph("", style="List Paragraph")
            cell.add_paragraph("…")
        else:
            table.add_row().cells[0].text = "…"
    document.save(path)


class CameraFlowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name).resolve()
        cls.archive, cls.datasets = cls.root / "data/asli_kamera", cls.root / "data/dataset_k2"
        cls.notes = cls.root / "catatan.csv"
        folders = make_folders(cls.root / "impor")
        ingest(folders[:6], "Pemotret Uji", cls.archive, cls.root / "tidak_ada.csv", TODAY)
        try:
            build(cls.archive, cls.datasets, final=True)
            cls.early_final = None
        except ValueError as error:
            cls.early_final = str(error)
        ingest(folders[6:], "Pemotret Uji", cls.archive, cls.root / "tidak_ada.csv", TODAY)
        cls.out = build(cls.archive, cls.datasets, final=True)

    @classmethod
    def tearDownClass(cls):
        for path in cls.root.rglob("*"):
            path.chmod(0o755 if path.is_dir() else 0o644)
        cls.temporary.cleanup()

    def test_target_and_fruit_groups(self):
        self.assertIn("buah 6 dari 45", self.early_final)
        state = progress(self.archive, self.notes)
        self.assertEqual((state["buah"], state["foto"], state["foto_model"], state["siap_final"]), (45, 180, 135, True))
        self.assertEqual(state["buah_per_kelas"], dict.fromkeys(CLASS_NAMES, 15))
        frame, meta = verify_research(self.out / "bundle", self.archive)
        self.assertEqual(len(frame), 135)
        self.assertEqual(frame.groupby("original_group_id").split.nunique().max(), 1)
        self.assertEqual(frame.groupby("original_group_id").size().unique().tolist(), [3])
        test = frame[frame.split == "test"]
        self.assertEqual(test.groupby("label").original_group_id.nunique().to_dict(), dict.fromkeys(CLASS_NAMES, 3))
        self.assertTrue(meta["final"])

    def test_confounds_are_reported(self):
        warnings = " ".join(progress(self.archive, self.notes)["peringatan"])
        self.assertIn("latar belum dicatat", warnings)
        self.assertNotIn("per blok", warnings)
        with self.notes.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["sample_id", "kondisi", "latar"])
            writer.writerows([f"K2-{n + 1:03d}", CLASS_NAMES[n % 3], f"latar-{n % 3}"] for n in range(45))
        try:
            self.assertIn("latar 'latar-0' hanya muncul pada kelas segar",
                          " ".join(progress(self.archive, self.notes)["peringatan"]))
        finally:
            self.notes.unlink()

    def test_default_folds_are_stratified_when_classes_alternate(self):
        # Urutan selang-seling (anjuran panduan) menggagalkan StratifiedGroupKFold(shuffle=True) sklearn 1.5.0.
        from src import cv_study
        protocol = cv_study.build_bundle_protocol(self.out / "bundle", self.root / "studi_5fold", self.archive)
        for counts in protocol["fold_counts"].values():
            self.assertTrue(all(6 <= counts[c] <= 9 for c in CLASS_NAMES), counts)  # 2-3 buah x 3 foto

    def test_final_split_is_frozen(self):
        self.assertEqual(build(self.archive, self.datasets, final=True), self.out)
        with self.assertRaisesRegex(ValueError, "sudah dibekukan"):
            build(self.archive, self.datasets, seed=7, final=True)

    def forged(self, change):
        """Bundle yang sah secara internal tetapi isinya diubah sesudah dibangun."""
        folder = self.root / f"palsu_{self.id().rsplit('.', 1)[-1]}_{change.__name__}"
        frame, meta = load_bundle(self.out / "bundle")
        settings = {k: v for k, v in meta.items()
                    if k not in {"fingerprint", "counts", "groups", "unique_images", "near_duplicate_merges"}}
        save_bundle(change(frame.copy()), settings, folder / "bundle")
        shutil.copyfile(self.out / "asal_turunan.csv", folder / "asal_turunan.csv")
        return folder / "bundle"

    def test_gate_rejects_relabel_swap_and_cherry_pick(self):
        def relabel(frame):
            index = frame.index[frame.split == "train"][0]
            other = CLASS_NAMES[(frame.label_idx[index] + 1) % 3]
            frame.loc[frame.original_group_id == frame.original_group_id[index], ["label", "label_idx"]] = \
                [other, CLASS_NAMES.index(other)]
            return frame

        def cherry_pick(frame):
            return frame.drop(frame.index[frame.split == "train"][0])

        def swapped_image(frame):
            index = frame.index[frame.split == "train"][0]
            fake = self.root / "pengganti.jpg"
            Image.new("RGB", (1120, 840), (200, 30, 30)).save(fake)
            old = frame.sha256[index]
            frame.loc[index, ["filepath", "sha256"]] = [str(fake), digest(fake)]
            lineage = self.out / "asal_turunan.csv"
            self.addCleanup(lineage.write_text, lineage.read_text())
            lineage.write_text(lineage.read_text().replace(old, digest(fake)))
            return frame

        for change, message in [(relabel, "label berbeda"), (cherry_pick, "disisihkan"),
                                (swapped_image, "tidak sama dengan berkas aslinya")]:
            with self.subTest(change.__name__):
                bundle = self.forged(change)
                with self.assertRaisesRegex(ValueError, message):
                    verify_research(bundle, self.archive)

    def test_camera_test_split_cannot_be_scored_outside_the_study(self):
        from src.evaluate import evaluate_run
        run = self.root / "run_tunggal"
        shutil.copytree(self.out / "bundle", run / "dataset")
        (run / "run.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "scored once"):
            evaluate_run(run)

    @unittest.skipUnless(DOCUMENT_TOOLS, "pasang requirements-submission.txt")
    def test_study_then_submission_files(self):
        from scripts.buat_pengumpulan import assemble, package
        from src import cv_study
        tiny = dict(image_size=32, epochs=2, patience=2, train_samples_per_class=8, threads=1)
        configs = {"baseline": ExperimentConfig(architecture="baseline", augment=False, **tiny),
                   "regularized": ExperimentConfig(architecture="regularized", **tiny)}
        study = self.root / "studi"
        protocol = cv_study.build_bundle_protocol(self.out / "bundle", study, self.archive, configs=configs,
                                                  seeds=[42, 43], folds=2)
        self.assertTrue(protocol["research_data"])
        frame = pd.read_csv(study / "frame.csv")
        self.assertEqual(frame.groupby("session_id").fold.nunique().max(), 1)
        self.assertEqual(set(frame[frame.role == "test"].fold), {-1})
        cv_study.sweep(list(configs), 2, study)
        rows = cv_study.summarize(study)
        self.assertTrue(all(r["complete"] for r in rows))
        cv_study.select(list(configs), root=study)
        cv_study.final(study, workers=2)
        result = cv_study.test_once(study)
        chosen = result["models"][result["selected"]]
        self.assertEqual((chosen["n_images"], chosen["per_group"]["n"]), (27, 9))
        self.assertEqual(set(result["references"]), {"mayoritas", "warna", "latar_saja"})
        with self.assertRaises(FileExistsError):
            cv_study.test_once(study)
        second = self.root / "studi_kedua"
        shutil.copytree(study, second)
        (second / "test_evaluation.json").unlink()
        with self.assertRaisesRegex(ValueError, "sudah pernah dinilai"):
            cv_study.test_once(second)

        template, identity = self.root / "template.docx", self.root / "identitas.json"
        make_template(template)
        identity.write_text(json.dumps(dict(judul="Judul Uji", tahap="Uji", kelas="XX", grup="Grup Uji",
                                            anggota=["Satu / 1", "Dua / 2", "Tiga / 3"], nomor_grup="Group 7",
                                            ai_tools=["Alat uji"])))
        output, sent = self.root / "pengumpulan", self.root / "submission_uji"
        made = assemble(study, output, identity, template, self.notes)
        self.assertIsNone(made["previous"])
        files = made["files"]
        if not made["pdf"]:
            with self.assertRaisesRegex(ValueError, "Buat PDF"):
                package(output, sent)
            (output / files["pdf"]).write_bytes(b"%PDF-1.4 pengganti uji")
        (output / files["slides_pdf"]).write_bytes(b"%PDF-1.4 pengganti uji")
        final, target = package(output, sent)
        self.assertEqual(final.name, "IS794-Deep Learning-XX-Group 7-Presentation Final.zip")
        wanted = {files[k] for k in ("slides", "slides_pdf", "notebook", "pdf", "dataset")}
        self.assertEqual({p.name for p in target.iterdir()}, wanted | {final.name})
        with zipfile.ZipFile(final) as archive:
            self.assertEqual(set(archive.namelist()), wanted)
        self.assertNotIn(str(self.root), (output / files["notebook"]).read_text())
        with zipfile.ZipFile(output / files["dataset"]) as archive:
            labels = pd.read_csv(archive.open("dataset/labels.csv"))
        self.assertEqual((len(labels), labels.fruit_id.nunique()), (135, 45))

        import docx
        report = docx.Document(output / files["docx"])
        text = "\n".join(c.text for r in report.tables[0].rows for c in r.cells)
        self.assertNotIn("…\n", text)
        self.assertIn("Tiga / 3", text)
        self.assertEqual(report.core_properties.author, "Grup Uji")
        self.assertNotIn("LATIHAN", text)

        again = assemble(study, output, identity, template, self.notes)
        self.assertTrue((again["previous"] / files["notebook"]).is_file())  # keluaran lama dicadangkan utuh
        with zipfile.ZipFile(output / files["dataset"], "a") as archive:
            archive.writestr("dataset/images/segar/asing.jpg", b"diubah")
        (output / files["pdf"]).write_bytes(b"%PDF-1.4 pengganti uji")
        with self.assertRaisesRegex(ValueError, "tidak cocok"):
            package(output, sent)

    @unittest.skipUnless(DOCUMENT_TOOLS, "pasang requirements-submission.txt")
    def test_rehearsal_study_cannot_become_a_submission(self):
        from scripts.buat_pengumpulan import ROOT_DIR, assemble, collect
        from src import cv_study
        study = self.root / "latihan"
        cv_study.build_bundle_protocol(self.out / "bundle", study, rehearsal=True, folds=2)
        with self.assertRaisesRegex(ValueError, "Hasil studi belum lengkap"):
            collect(study, rehearsal=False)
        with self.assertRaisesRegex(ValueError, "submission"):
            assemble(study, ROOT_DIR / "submission", rehearsal=True)


if __name__ == "__main__":
    unittest.main()
