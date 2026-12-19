"""Berkas pengumpulan IS794 dari studi yang sudah selesai: PPT, notebook, laporan PDF, dan dataset.

    python -m scripts.buat_pengumpulan susun --studi outputs/experiments/k2     # ke outputs/pengumpulan/
    (buat PDF dari DOCX bila LibreOffice tidak ada: buka di Word, Simpan Sebagai PDF di folder yang sama)
    python -m scripts.buat_pengumpulan kemas                                    # ke submission/

submission/ hanya berisi berkas yang dikumpulkan (PPT, PDF slide, notebook, laporan, dataset) dan ZIP-nya.
Semua angka dibaca dari artefak studi.
Tanpa --latihan, studi harus berasal dari dataset kamera final yang terverifikasi. Isi folder lama dipindahkan ke
cadangan, tidak ditimpa. Identitas kelompok, alat AI, dan analisis tambahan tim: tugas/identitas.json.
"""
import argparse
import copy
import csv
import hashlib
import inspect
import io
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path
from pprint import pformat

import numpy as np
import pandas as pd

from scripts.audit_dataset import audit
from scripts.ingest_kamera import NOTES, read_register, verify_research
from src.artifacts import atomic_json
from src.config import CLASS_NAMES, ROOT_DIR, resolve_path
from src.cv_study import ATTESTED, verify_attested
from src.manifest import load_bundle, sha256

OUTPUT = ROOT_DIR / "outputs/pengumpulan"
SUBMISSION = ROOT_DIR / "submission"
IDENTITY = ROOT_DIR / "tugas/identitas.json"
TEMPLATE = ROOT_DIR / "tugas/template/IS794_Gsl2026-2027__Project_Template.docx"
BANNER = "LATIHAN: BUKAN DATA PENELITIAN, BUKAN UNTUK DIKUMPULKAN"
TABLE_WIDTH = 5.9   # inci; sel isian template selebar sekitar 6,1 inci
MODEL_NAMES = {"baseline": "CNN dasar", "baseline_augmented": "CNN dasar + augmentasi", "regularized": "CNN residual"}
CONFIG_NAMES = {"baseline": "4 blok konvolusi, tanpa augmentasi", "baseline_augmented": "4 blok konvolusi, dengan augmentasi",
                "regularized": "Residual separable dengan regularisasi"}
REFERENCE_NAMES = {"mayoritas": "Tebakan proporsi kelas", "warna": "Regresi logistik fitur warna",
                   "latar_saja": "Regresi logistik bingkai tepi saja"}
SCENARIOS = {"darker": "Lebih gelap (x0,8)", "brighter": "Lebih terang (x1,2)", "blur": "Buram (Gaussian r=1)"}
CRITERIA = {"segar": "Kulit kencang dan utuh", "tidak_segar": "Keriput atau layu jelas, belum membusuk",
            "busuk": "Ada lesi pembusukan atau jamur yang jelas"}
NAVY, TOMATO, YELLOW = "1D2B44", "B83227", "F2C14E"
REFERENCES = [
    "Y. Shu, J. Zhang, Y. Wang, and Y. Wei, “Fruit Freshness Classification and Detection Based on the ResNet-101 Network and Non-Local Attention Mechanism,” Foods, vol. 14, art. 1987, 2025, doi: 10.3390/foods14111987.",
    "S. Demirel and O. Yildiz, “VisDist-Net: A New Lightweight Model for Fruit Freshness Classification,” Food Analytical Methods, vol. 18, no. 2, pp. 229–244, 2025, doi: 10.1007/s12161-024-02716-4.",
    "Y. A. Mokhtar and E. H. Seddik, “Real-time object detection and diagnosis of tomato quality using YOLO,” Robotics, Integration, Manufacturing and Control, vol. 2, no. 2, art. 1846, 2025, doi: 10.21622/RIMC.2025.02.2.1846.",
    "M. Mukhiddinov, A. Muminov, and J. Cho, “Improved Classification Approach for Fruits and Vegetables Freshness Based on Deep Learning,” Sensors, vol. 22, no. 21, art. 8192, 2022, doi: 10.3390/s22218192.",
    "C. Shorten and T. M. Khoshgoftaar, “A survey on Image Data Augmentation for Deep Learning,” Journal of Big Data, vol. 6, art. 60, 2019, doi: 10.1186/s40537-019-0197-0.",
    "A. Khan et al., “Tomato Maturity Recognition with Convolutional Transformers,” arXiv:2307.01530, 2023 (v2 2024, preprint).",
    "P. Ramos, R. Ramos, and N. Garcia, “Data Leakage in Visual Datasets,” arXiv:2508.17416, 2025 (preprint).",
    "Y. Wu and K. He, “Group Normalization,” in Proc. ECCV, 2018, pp. 3–19, doi: 10.1007/978-3-030-01261-8_1.",
    "F. Chollet, “Xception: Deep Learning with Depthwise Separable Convolutions,” in Proc. IEEE CVPR, 2017, pp. 1251–1258.",
    "K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image Recognition,” in Proc. IEEE CVPR, 2016, pp. 770–778, doi: 10.1109/CVPR.2016.90.",
    "D. P. Kingma and J. Ba, “Adam: A Method for Stochastic Optimization,” in Proc. ICLR, 2015.",
    "C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On Calibration of Modern Neural Networks,” in Proc. ICML, PMLR 70, 2017, pp. 1321–1330.",
    "S. Ioffe and C. Szegedy, “Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift,” in Proc. ICML, PMLR 37, 2015, pp. 448–456.",
    "M. P. Naeini, G. F. Cooper, and M. Hauskrecht, “Obtaining Well Calibrated Probabilities Using Bayesian Binning,” in Proc. AAAI Conf. Artif. Intell., vol. 29, no. 1, 2015, pp. 2901–2907, doi: 10.1609/aaai.v29i1.9602.",
]
RELATED = [
    ["[1]", "Shu dkk., Foods (2025)", "ResNet-101 dan Non-Local Attention", "Menekankan fitur tekstur halus. Backbone-nya jauh lebih besar daripada CNN kami"],
    ["[2]", "Demirel & Yildiz, Food Anal. Methods (2025)", "Distilasi vision transformer ke CNN ringan", "Contoh model ringan. Kami tidak memakai distilasi"],
    ["[3]", "Mokhtar & Seddik, RIMC (2025)", "YOLO untuk kualitas tomat", "Objeknya sama, tetapi tugasnya deteksi, sedangkan kami mengklasifikasi satu buah"],
    ["[4]", "Mukhiddinov dkk., Sensors (2022)", "YOLOv4 untuk kesegaran buah dan sayur", "Menunjukkan perlunya variasi latar dan pencahayaan"],
    ["[5]", "Shorten & Khoshgoftaar, J. Big Data (2019)", "Survei augmentasi citra", "Dasar augmentasi ringan yang hanya dipakai saat training"],
    ["[6]", "Khan dkk., arXiv (2023/2024, preprint)", "Convolutional transformer untuk kematangan tomat", "Arah model terbaru. Fokusnya kematangan, bukan kesegaran"],
    ["[7]", "Ramos dkk., arXiv (2025, preprint)", "Audit kebocoran pada dataset visual", "Alasan kami membagi data per buah"],
]


def pct(value):
    return f"{value * 100:.1f}".replace(".", ",") + "%"


def num(value):
    return f"{value:.3f}".replace(".", ",")


def spread(stat):
    return f"{num(stat['mean'])} ± {num(stat['std'])}"


def run_path(facts):
    run = Path(facts["run"])
    return (run.relative_to(ROOT_DIR) if run.is_relative_to(ROOT_DIR) else run).as_posix()


def model_name(name):
    return MODEL_NAMES.get(name, name)


def class_name(name):
    return name.replace("_", " ")


def file_names(identity):
    """Nama berkas mengikuti format tugas: IS794-Deep Learning-<kelas>-<kelompok>-..."""
    clean = lambda value: re.sub(r'[\\/:*?"<>|]+', "_", str(value)).strip(" ._")
    base = f"IS794-Deep Learning-{clean(identity['kelas'])}-{clean(identity.get('nomor_grup') or identity['grup'])}"
    return dict(slides=f"{base}-Presentation.pptx", docx=f"{base}-Report.docx", pdf=f"{base}-Report.pdf",
                slides_pdf=f"{base}-Presentation.pdf",
                notebook=f"{base}-Code.ipynb", dataset=f"{base}-Dataset.zip", zip=f"{base}-Presentation Final.zip")


PHOTO_HISTORY_NOTE = (
    "Menurut keterangan pemilik, foto sumber studi historis diolah dengan AI. "
    "Berkas kamera dan rincian pengolahan belum tersedia untuk pemeriksaan."
)


def condition_similarity(frame):
    """Porsi piksel yang nyaris sama antar kondisi satu buah, dibandingkan antar buah berbeda."""
    from PIL import Image
    load = lambda path: np.asarray(Image.open(resolve_path(path)).convert("RGB").resize((256, 256)), np.float32)
    same = lambda a, b: float((np.abs(a - b).max(-1) < 12).mean())
    fruits = [[load(p) for p in part.sort_values("label").filepath] for _, part in frame.groupby("group_id")
              if part.label.nunique() > 1]
    if len(fruits) < 2:
        return None
    within = [np.mean([same(images[0], other) for other in images[1:]]) for images in fruits]
    between = [same(a[0], b[0]) for a, b in zip(fruits, fruits[1:])]
    return dict(fruits=len(fruits), high=int(sum(w > .5 for w in within)), within=float(np.median(within)),
                between=float(np.median(between)))


def scored_before(frame, runs=ROOT_DIR / "outputs/experiments"):
    """Apakah foto uji studi ini pernah dinilai oleh eksperimen lain di proyek."""
    test = set(frame[frame.split == "test"].sha256)
    return any(test & set(pd.read_csv(p).get("sha256", [])) for p in Path(runs).glob("*/*/predictions_test.csv"))


def load_json(path):
    if not path.is_file():
        raise ValueError(f"Hasil studi belum lengkap: {path.name} tidak ada di {path.parent}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_identity(path, rehearsal):
    identity = load_json(Path(path))
    empty = [k for k in ("judul", "tahap", "kelas", "grup", "anggota", "ai_tools") if not identity.get(k)]
    if empty and not rehearsal:
        raise ValueError(f"Isi dulu di {path}: {', '.join(empty)}")
    return identity


# ------------------------------------------------------------------ fakta
def collect(study, rehearsal):
    study = resolve_path(study)
    protocol = load_json(study / "protocol.json")
    if protocol.get("study") != "k2":
        raise ValueError("Pengumpulan hanya dibuat dari studi dataset kamera (src.cv_study protocol --bundle)")
    selection, summary = load_json(study / "selection.json"), load_json(study / "cv_summary.json")
    test = load_json(study / "test_evaluation.json")
    name = selection["selected"]
    if test["selected"] != name or sorted(protocol["locked_test_sha256"]) != sorted(
            pd.read_csv(study / "frame.csv").query("role == 'test'").sha256):
        raise ValueError("Hasil test tidak cocok dengan seleksi atau protokol studi")
    attested = protocol.get("data_status") == ATTESTED
    if not rehearsal and not attested:
        if not (protocol.get("research_data") and test.get("research_data")):
            raise ValueError("Studi ini latihan (research_data=false); tidak boleh menjadi berkas pengumpulan")
        verify_research(protocol["bundle"], protocol["archive"])
    frame, meta = load_bundle(protocol["bundle"])
    if attested:
        verify_attested(frame, protocol["register"])
    if meta["fingerprint"] != protocol["dataset_fingerprint"]:
        raise ValueError("Dataset berubah sejak protokol studi dibekukan")
    seed = protocol["seeds"][0]
    run = study / "final" / f"seed{seed}"
    similarity = condition_similarity(frame) if attested else None
    return dict(attested=attested, similarity=similarity, reused_test=attested and scored_before(frame),
                study=study, protocol=protocol, selection=selection, name=name, seed=seed, run=run,
                run_meta=load_json(run / "run.json"), cv={r["name"]: r for r in summary["configs"] if r["complete"]},
                cv_references=summary["references"], test=test, result=test["models"][name], frame=frame, meta=meta)


# ------------------------------------------------------------------ dataset
def export_dataset(facts, folder):
    bundle = resolve_path(facts["protocol"]["bundle"])
    lineage, register = {}, {}
    if (bundle.parent / "asal_turunan.csv").is_file():
        with (bundle.parent / "asal_turunan.csv").open(newline="", encoding="utf-8") as handle:
            lineage = {r["sha256_turunan"]: r for r in csv.DictReader(handle)}
    if facts["protocol"].get("archive"):
        register = {r["sha256"]: r for r in read_register(facts["protocol"]["archive"])}
    roles = pd.read_csv(facts["study"] / "frame.csv").set_index("sha256")
    rows = []
    for row in facts["frame"].to_dict("records"):
        source = resolve_path(row["filepath"])
        relative = f"images/{row['label']}/{source.name}"
        target = folder / relative
        if target.exists():
            raise ValueError(f"Nama berkas dataset bentrok: {relative}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        origin = lineage.get(row["sha256"], {})
        camera = register.get(origin.get("sha256_asli"), {})
        rows.append(dict(file=relative, label=row["label"], fruit_id=row.get("original_group_id", row["group_id"]),
                         group_id=row["group_id"], angle=origin.get("sudut", ""),
                         role=roles.role[row["sha256"]], cv_fold=int(roles.fold[row["sha256"]]),
                         sha256=row["sha256"], sha256_original=origin.get("sha256_asli", ""),
                         device=camera.get("model", ""),
                         captured=camera.get("waktu_ambil", "")[:10].replace(":", "-"),
                         provenance=origin.get("status_provenance", row.get("provenance_status", ""))))
        if facts["attested"]:
            rows[-1]["provenance"] = ATTESTED
    labels = pd.DataFrame(rows)   # urutan studi dipertahankan agar notebook mengulang training yang sama
    labels.to_csv(folder / "labels.csv", index=False)
    table = pd.crosstab(labels.label, labels.role).to_string()
    about = ("Status: gambar historis, berkas asli belum terverifikasi. Menurut pemilik, foto sumber\n"
             "diambil dengan iPhone. Berkas asli dan EXIF tidak tersedia.\n"
             "**Bukti data primer perlu dilengkapi.** Dataset ini menyimpan gambar olahan untuk reproduksi eksperimen historis.\n"
             "`labels.csv`: satu baris per foto (ID buah, peran dev/test, fold, SHA-256, status asal).\n"
             if facts["attested"] else
             "`labels.csv`: satu baris per foto (ID buah, sudut, peran dev/test, fold, hash salinan dan hash berkas asli,\n"
             "perangkat, tanggal potret). Gambar adalah salinan JPEG sisi panjang 1120 px, sRGB, tanpa EXIF (termasuk GPS).\n"
             "Data primer dikumpulkan langsung oleh tim. Berkas asli kamera disimpan pemilik dan tidak disertakan.\n")
    (folder / "README.md").write_text(
        "# Dataset Tomato Vision\n\n"
        f"{len(labels)} foto dari {labels.fruit_id.nunique()} buah. Kelas: {', '.join(CLASS_NAMES)}.\n\n"
        + about + "Satu buah tidak pernah berada di lebih dari satu peran atau fold.\n\n```\n" + table + "\n```\n",
        encoding="utf-8")
    return labels


# ------------------------------------------------------------------ gambar
def research_steps(facts):
    steps = ["Foto kamera\n(kartu + 3 sudut)", "Impor dan cek\nEXIF, hash", "Audit data\nkebocoran, bias",
             "Kunci data uji\nper buah", "CV per buah\nbeberapa seed", "Pilih model\n(aturan awal)",
             "Latih ulang pada\ndevelopment", "Uji satu kali", "Analisis dan\npembanding", "Dipakai lewat\nCLI / app lokal"]
    if facts["attested"]:
        steps[:2] = ["Dataset foto\n3 kondisi per buah", "Cek hash\ndan label"]
    return steps


def result_figures(facts, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [model_name(n) for n in facts["cv"]] + [REFERENCE_NAMES[n] for n in facts["cv_references"]]
    scores = [facts["cv"][n]["macro_f1"]["mean"] for n in facts["cv"]] + \
             [r["macro_f1"] for r in facts["cv_references"].values()]
    errors = [facts["cv"][n]["macro_f1"]["std"] for n in facts["cv"]] + [0] * len(facts["cv_references"])
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.barh(names, scores, xerr=errors, capsize=2,
            color=["#" + (TOMATO if n == facts["name"] else NAVY) for n in facts["cv"]]
            + ["#b8bec8"] * len(facts["cv_references"]))
    for i, (score, error) in enumerate(zip(scores, errors)):
        ax.text(score + error + .015, i, num(score), va="center", fontsize=8)
    ax.set_xlim(0, 1.1)
    ax.invert_yaxis()
    ax.tick_params(labelsize=8)
    ax.set_xlabel("Macro-F1 cross-validation (data development)", fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "cv.png", dpi=220)
    plt.close(fig)

    seed = facts["seed"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
    for path in sorted((facts["study"] / "runs" / facts["name"]).glob(f"f*_s{seed}.json")):
        history = json.loads(path.read_text())["history"]
        epochs = range(1, len(history["loss"]) + 1)
        for ax, key in zip(axes, ("loss", "accuracy")):
            ax.plot(epochs, history[key], color="#" + NAVY, alpha=.55, lw=.9, label="Latih")
            ax.plot(epochs, history["val_" + key], color="#" + TOMATO, alpha=.75, lw=.9, label="Validasi")
    for ax, title in zip(axes, ("Loss", "Akurasi")):
        ax.set_xlabel("Epoch", fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=7)
        ax.xaxis.get_major_locator().set_params(integer=True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[:2], labels[:2], loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, .08, 1, 1))
    fig.savefig(output / "learning_curve.png", dpi=220)
    plt.close(fig)

    matrices = [("Per foto (jumlah semua seed)", facts["result"]["confusion_matrix_pooled"]),
                ("Per buah-kondisi (rata-rata seed)", facts["result"]["per_group"]["confusion_matrix"])]
    ticks = [class_name(c) for c in CLASS_NAMES]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0))
    for ax, (title, matrix) in zip(axes, matrices):
        matrix = np.array(matrix)
        ax.imshow(matrix, cmap="Blues", vmin=0)  # tanpa vmin, sel yang semuanya sama jadi putih berangka putih
        for i in range(3):
            for j in range(3):
                ax.text(j, i, int(matrix[i, j]), ha="center", va="center",
                        color="white" if matrix[i, j] > matrix.max() / 2 else "black")
        ax.set_xticks(range(3), ticks, fontsize=7)
        ax.set_yticks(range(3), ticks, fontsize=7)
        ax.set_xlabel("Prediksi", fontsize=8)
        ax.set_ylabel("Label", fontsize=8)
        ax.set_title(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "confusion.png", dpi=220)
    plt.close(fig)

    steps = research_steps(facts)
    fig, ax = plt.subplots(figsize=(6.4, 2.3))
    ax.axis("off")
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 2)
    for i, step in enumerate(steps):
        x, y = i % 5 + .5, 1.5 - i // 5
        color = "#" + (TOMATO if i == 7 else NAVY)
        ax.add_patch(plt.Rectangle((x - .43, y - .36), .86, .72, fc=color, ec="none"))
        ax.text(x, y + .2, str(i + 1), ha="center", va="center", fontsize=8, color="#" + YELLOW, weight="bold")
        ax.text(x, y - .09, step, ha="center", va="center", fontsize=6.3, color="white")
        if i % 5 < 4:
            ax.annotate("", xy=(x + .57, y), xytext=(x + .43, y), arrowprops=dict(arrowstyle="->", lw=.9))
    fig.tight_layout(pad=.2)
    fig.savefig(output / "kerangka.png", dpi=260)
    plt.close(fig)


# ------------------------------------------------------------------ narasi dari angka
def findings(facts, report):
    """Pernyataan analisis yang seluruhnya diturunkan dari angka studi."""
    result, name = facts["result"], facts["name"]
    chosen = model_name(name)
    colour, background = facts["test"]["references"]["warna"], facts["cv_references"]["latar_saja"]
    ranked = sorted(facts["cv"].values(), key=lambda r: -r["macro_f1"]["mean"])
    lines = []
    if len(ranked) > 1:
        gap = ranked[0]["macro_f1"]["mean"] - ranked[1]["macro_f1"]["mean"]
        noise = ranked[0]["macro_f1"]["std"]
        lines.append(
            f"Pada cross-validation, {model_name(ranked[0]['name'])} unggul {num(gap)} macro-F1 atas "
            f"{model_name(ranked[1]['name'])}. "
            + (f"Selisih ini tidak melebihi simpangan antar seed ({num(noise)}), jadi kami belum bisa menyatakan "
               "salah satunya lebih baik." if gap <= noise else
               f"Selisih ini lebih besar daripada simpangan antar seed ({num(noise)})."))
    difference = result["macro_f1"]["mean"] - colour["macro_f1"]
    lines.append(
        f"Di data uji, {chosen} memperoleh macro-F1 {num(result['macro_f1']['mean'])}, sedangkan regresi logistik "
        f"yang hanya memakai fitur warna memperoleh {num(colour['macro_f1'])}. " + (
            "Karena CNN tidak lebih baik daripada model warna yang sederhana, kami belum punya bukti bahwa CNN "
            "mempelajari tekstur atau bentuk kerusakan." if difference <= 0.02 else
            "CNN lebih tinggi daripada model warna, tetapi dengan data uji sekecil ini selisihnya perlu dibaca "
            "bersama interval kepercayaan."))
    shift = result["macro_f1"]["mean"] - facts["cv"][name]["macro_f1"]["mean"]
    if abs(shift) > 0.1:
        lines[-1] += (f" Macro-F1 data uji juga {'lebih tinggi' if shift > 0 else 'lebih rendah'} {num(abs(shift))} "
                      "daripada rata-rata cross-validation. Jarak sebesar itu menandakan hasil sangat bergantung pada "
                      "buah mana yang diuji.")
    warning = background["macro_f1"] > 0.55
    lines.append(
        "Kami juga melatih model yang hanya melihat bingkai tepi foto, tanpa bagian tengahnya. Model ini memperoleh "
        f"macro-F1 {num(background['macro_f1'])} pada cross-validation, sementara tebakan acak sekitar 0,33. " + (
            "Artinya latar atau pencahayaan ikut membedakan kelas, sehingga akurasi CNN kemungkinan terlalu "
            "optimistis." if warning else "Dari angka ini, latar saja tidak tampak cukup untuk menebak kelas."))
    train = facts["cv"][name]["stability"]["train_accuracy_mean"]
    held = facts["cv"][name]["accuracy"]["mean"]
    points = f"{(train - held) * 100:.1f}".replace(".", ",")
    lines.append(f"Rata-rata akurasi {chosen} adalah {pct(train)} pada data latih dan {pct(held)} pada data validasi "
                 f"(selisih {points} poin persentase). " + (
                     "Akurasi latih yang rendah menunjukkan underfitting: model belum mempelajari data latihnya."
                     if train < 0.6 else "Selisih tersebut menunjukkan overfitting." if train - held > 0.1 else
                     "Tidak terlihat jarak besar yang menandakan overfitting."))
    matrix = np.array(result["confusion_matrix_pooled"], float)
    recall = matrix.diagonal() / matrix.sum(1)
    worst = int(recall.argmin())
    if recall[worst] < 1:
        mistaken = matrix[worst].copy()
        mistaken[worst] = -1
        lines.append(f"Kelas yang paling sulit pada data uji adalah {class_name(CLASS_NAMES[worst])} (recall "
                     f"{pct(recall[worst])}). Kesalahannya paling sering berupa tebakan "
                     f"{class_name(CLASS_NAMES[int(mistaken.argmax())])}.")
    else:
        lines.append("Tidak ada kesalahan klasifikasi pada data uji. Karena jumlah buahnya kecil, hasil ini tidak "
                     "membuktikan bahwa model bebas dari kesalahan.")
    drops = {k: result["macro_f1"]["mean"] - v["macro_f1"]["mean"] for k, v in result["robustness"].items()}
    biggest = max(drops, key=drops.get)
    lines.append(f"Dari tiga gangguan yang dicoba, penurunan macro-F1 terbesar terjadi pada skenario "
                 f"{SCENARIOS[biggest].lower()}, yaitu {num(drops[biggest])}." if drops[biggest] > 0 else
                 "Perubahan pencahayaan dan blur ringan tidak menurunkan macro-F1 pada data uji ini.")
    group = result["per_group"]
    low, high = group["accuracy_wilson95"]
    lines.append(f"Data uji hanya berisi {group['n']} buah-kondisi yang independen, {group['correct']} di antaranya "
                 f"ditebak benar. Interval Wilson 95% untuk akurasinya membentang dari {pct(low)} sampai {pct(high)}, "
                 "sehingga angka tunggal di atas tidak boleh dibaca terlalu pasti.")
    if facts["attested"]:
        fruits = facts["frame"][facts["frame"].split == "test"].group_id.nunique()
        lines[-1] = (f"Data uji berisi {group['n']} foto dari hanya {fruits} buah, dan {group['correct']} di antaranya "
                     "ditebak benar memakai probabilitas rata-rata antar seed. Interval Wilson 95% membentang dari "
                     f"{pct(low)} sampai {pct(high)}. Karena foto dari buah yang sama saling berkaitan, interval itu "
                     "kemungkinan masih terlalu sempit.")
        lines.append("Perbedaan antarkondisi pada dataset ini kemungkinan terbentuk saat foto diolah. Skor model bisa "
                     "mencerminkan kemampuan mengenali jejak pengolahan, dan belum menunjukkan kemampuan mengenali "
                     "pembusukan alami.")
    lines += [f"Audit data juga mencatat: {w}." for w in report["warnings"]]
    return lines


def takeaways(facts):
    """Versi pendek temuan yang sama, untuk slide."""
    result, name = facts["result"], facts["name"]
    cnn = result["macro_f1"]["mean"]
    colour = facts["test"]["references"]["warna"]["macro_f1"]
    background = facts["cv_references"]["latar_saja"]["macro_f1"]
    train = facts["cv"][name]["stability"]["train_accuracy_mean"]
    held = facts["cv"][name]["accuracy"]["mean"]
    matrix = np.array(result["confusion_matrix_pooled"], float)
    recall = matrix.diagonal() / matrix.sum(1)
    worst = int(recall.argmin())
    drops = {k: cnn - v["macro_f1"]["mean"] for k, v in result["robustness"].items()}
    biggest = max(drops, key=drops.get)
    return {
        "warna": (f"{num(cnn)} vs {num(colour)}", "CNN dibanding model warna di data uji. " + (
            "CNN belum lebih baik." if cnn - colour <= 0.02 else "CNN lebih tinggi, tetapi data ujinya kecil.")),
        "latar": (num(background), "Macro-F1 model yang hanya melihat tepi foto. " + (
            "Latar ikut membocorkan kelas." if background > 0.55 else "Latar saja tidak cukup menebak kelas.")),
        "gap": (f"{pct(train)} / {pct(held)}", "Akurasi latih / validasi. " + (
            "Tanda underfitting." if train < 0.6 else "Tanda overfitting." if train - held > 0.1 else
            "Tidak ada jarak besar.")),
        "kelas": (f"Kelas tersulit: {class_name(CLASS_NAMES[worst])}, recall {pct(recall[worst])}"
                  if recall[worst] < 1 else "Tidak ada kesalahan pada data uji yang kecil ini"),
        "gangguan": (f"Penurunan terbesar: {SCENARIOS[biggest].lower()}, macro-F1 turun {num(drops[biggest])}"
                     if drops[biggest] > 0 else "Ketiga gangguan tidak menurunkan macro-F1"),
    }


def limitations(facts):
    protocol, group = facts["protocol"], facts["result"]["per_group"]
    if facts["attested"]:
        fruits = facts["frame"][facts["frame"].split == "test"].group_id.nunique()
        items = [f"data uji hanya {group['n']} foto dari {fruits} buah",
                 "berkas asli kamera dan rincian riwayat gambar tidak tersedia",
                 "latar dan posisi ketiga kondisi tiap buah nyaris sama, sehingga model dapat mempelajari jejak "
                 "pengolahan",
                 "label belum diperiksa penilai kedua"]
        return items + (["data uji yang sama pernah dinilai pada eksperimen sebelumnya"] if facts["reused_test"] else [])
    archive = protocol.get("archive")
    heic = archive and any(r["berkas"].lower().endswith((".heic", ".heif")) for r in read_register(archive))
    items = [f"data uji hanya {group['n']} buah-kondisi, sehingga interval kepercayaannya lebar",
             "label dibuat satu tim tanpa penilai independen", "variasi perangkat, lokasi, dan varietas masih terbatas",
             "asal foto didukung metadata kamera (EXIF) yang dapat dipalsukan dan bukan bukti kriptografis, sehingga "
             "berkas asli perlu tetap disimpan di iPhone pemotret"]
    return items if heic else items + ["impor HEIC belum diuji dengan foto asli iPhone"]


def sections(facts, report, identity, figures):
    protocol, result, name = facts["protocol"], facts["result"], facts["name"]
    notebook = file_names(identity)["notebook"]
    cv, test, meta = facts["cv"], facts["test"], facts["meta"]
    capture = report["capture"] or {}
    fruits = len(set(facts["frame"].get("original_group_id", facts["frame"].group_id)))
    photos = len(facts["frame"])
    seeds, folds = len(protocol["seeds"]), len(protocol["folds"])
    group = result["per_group"]
    background = [
        "Kondisi tomat cepat berubah setelah dipanen. Di pasar maupun di dapur, kesegarannya biasanya dinilai dengan "
        "melihat kulit buah. Cara ini bergantung pada siapa yang menilai sehingga sulit dibuat konsisten. Keriput, lesi "
        "pembusukan, dan jamur adalah pola yang terlihat, jadi model visi komputer berpeluang mempelajarinya.",
        "Ada dua pertanyaan yang kami kerjakan. Pertama, bisakah satu tomat dikelompokkan ke dalam tiga kondisi "
        "(segar, tidak segar, busuk) dari foto yang kami kumpulkan sendiri? Kedua, bagaimana menguji model pada data "
        "kecil tanpa membuat hasilnya tampak lebih baik daripada kenyataan? Pertanyaan kedua penting karena beberapa "
        "foto berasal dari buah yang sama dan latar foto dapat membocorkan jawaban [7].",
        "Tujuan proyek ini adalah membangun convolutional neural network yang dilatih dari bobot acak, "
        "membandingkannya dengan model yang lebih sederhana, lalu menyediakannya sebagai alat prediksi di komputer "
        f"lokal. Sebanyak {fruits} buah dipotret dari beberapa sudut ({photos} foto). Data dibagi per buah dan data uji "
        f"dikunci sejak awal. Kami membandingkan {len(cv)} konfigurasi CNN dengan cross-validation {folds} fold dan "
        f"{seeds} seed, memilih satu konfigurasi dengan aturan yang sudah ditetapkan, kemudian mengujinya satu kali.",
        f"Pada data uji, model terpilih memperoleh macro-F1 {num(result['macro_f1']['mean'])} dan menebak benar "
        f"{group['correct']} dari {group['n']} kelompok buah-kondisi setelah probabilitas digabungkan lintas seed "
        "dan sudut foto di tiap kelompok. "
        "Angka tersebut menggambarkan kinerja pada kumpulan gambar yang diuji. Model menilai kondisi visual permukaan.",
    ]
    if facts["attested"]:
        owner = identity.get("pemotret") or "pemilik dataset"
        background[1] = background[1].replace("dari foto yang kami kumpulkan sendiri", "dari gambar dataset historis")
        start = background[2].index("Sebanyak ")
        end = background[2].index("Data dibagi per buah")
        background[2] = (background[2][:start] + f"Dataset berisi {photos} foto dari {fruits} buah dalam tiga kondisi. "
                         f"Menurut pernyataan {owner}, foto sumber diambil dengan iPhone lalu diolah dengan AI. "
                         "Berkas asli dan rincian pengolahan belum tersedia untuk verifikasi. "
                         + background[2][end:])
        background[3] += " Karena foto sudah diolah, angka itu belum tentu berlaku pada foto kamera yang tidak diolah."
    words = len(" ".join(background).split())
    if not 100 <= words <= 500:
        raise ValueError(f"Background {words} kata, di luar 100-500")
    counts = report["counts"]
    count_rows = [[class_name(c), *(counts[s][c] for s in ("train", "val", "test")), sum(counts[s][c] for s in counts)]
                  for c in CLASS_NAMES]
    quality_rows = [[class_name(c), num(q["brightness"]), num(q["contrast"]),
                     f"{q['edge_variance']:.5f}".replace(".", ","), pct(q["tomato_color_fraction"])]
                    for c, q in report["quality_by_class_development"].items()]
    collection = (
        f"Data primer kami berasal dari pemotretan tim dengan {', '.join(capture['devices'])} pada {capture['first_date']} sampai "
        f"{capture['last_date']} ({capture['days']} hari pemotretan). Setiap buah diberi ID. Untuk setiap kondisi buah "
        "diambil empat foto, yaitu satu foto kartu identitas yang tidak dipakai model dan tiga foto dari samping, atas, "
        f"serta posisi diputar. Arsip berisi {capture['camera_files']} berkas asli dan {photos} foto di antaranya "
        "dipakai untuk model." if capture else
        f"{photos} foto dari {fruits} buah. Ringkasan akuisisi tidak tersedia pada mode latihan.")
    cv_rows = [[model_name(n), f"{r['parameters']:,}".replace(",", "."), spread(r["accuracy"]), spread(r["macro_f1"]),
                spread(r["loss"]), num(r["ece"]["mean"])] for n, r in cv.items()]
    cv_rows += [[REFERENCE_NAMES[n], "-", num(r["accuracy"]), num(r["macro_f1"]), num(r["loss"]), "-"]
                for n, r in facts["cv_references"].items()]
    config_rows = [[model_name(n), CONFIG_NAMES.get(n, c["architecture"]), str(c["learning_rate"]).replace(".", ","),
                    str(c["dropout"]).replace(".", ","), f"{c['epochs']} / {c['patience']}"]
                   for n, c in protocol["stage1_configs"].items()]
    test_rows = [[f"{model_name(name)} (terpilih)", spread(result["accuracy"]), spread(result["macro_f1"]),
                  spread(result["loss"])]]
    test_rows += [[model_name(n), spread(m["accuracy"]), spread(m["macro_f1"]), spread(m["loss"])]
                  for n, m in test["models"].items() if n != name]
    test_rows += [[REFERENCE_NAMES[n], num(r["accuracy"]), num(r["macro_f1"]), num(r["loss"])]
                  for n, r in test["references"].items()]
    matrix = np.array(result["confusion_matrix_pooled"], float)
    class_rows = [[class_name(c), pct(matrix[i, i] / matrix[:, i].sum()) if matrix[:, i].sum() else "-",
                   pct(matrix[i, i] / matrix[i].sum()), int(matrix[i].sum() / seeds)]
                  for i, c in enumerate(CLASS_NAMES)]
    robust_rows = [[SCENARIOS[k], spread(v["accuracy"]), spread(v["macro_f1"])] for k, v in result["robustness"].items()]
    interval = result["group_bootstrap"]["macro_f1_95_percent_interval"]
    selected = protocol["stage1_configs"][name]
    seconds = [json.loads(p.read_text())["elapsed_seconds"] for n in cv
               for p in sorted((facts["study"] / "runs" / n).glob("f*_s*.json"))]
    minutes = lambda value: f"{value / 60:.1f}".replace(".", ",")
    timing = (f"Seluruh {len(seconds)} run cross-validation memakan {minutes(sum(seconds))} menit waktu training "
              f"(rata-rata {minutes(sum(seconds) / len(seconds))} menit per run, sebagian dapat berjalan paralel). "
              f"Latih ulang model dengan seed {facts['seed']} memakan {minutes(facts['run_meta']['elapsed_seconds'])} "
              "menit.")
    merged = report["near_duplicate_merges"]
    team = identity.get("analisis_tim") or []

    content = {
        "Project of Week:": [("p", identity["tahap"])],
        "Group Name and Class:": [("p", f"{identity['grup']}, Class {identity['kelas']}")],
        "Project Title": [("p", identity["judul"])],
        "Background": [("p", t) for t in background],
        "Literature Study": [
            ("p", "Banyak penelitian klasifikasi kesegaran buah memakai CNN dengan transfer learning, mekanisme "
                  "atensi, distilasi, atau detektor objek. Angka kinerjanya tidak kami salin ke sini karena data, "
                  "kelas, dan protokol ujinya berbeda dengan proyek ini."),
            ("table", ["Ref.", "Karya", "Metode", "Kaitan dengan proyek ini"], RELATED),
            ("p", "Secara teknis, model kami memakai residual connection [10], depthwise separable convolution seperti "
                  "pada Xception [9], Group Normalization [8], Batch Normalization [13], dan optimizer Adam [11]. "
                  "Kalibrasi diukur dengan expected calibration error (ECE) [14] pada keyakinan kelas prediksi dengan "
                  "bin berlebar sama, mengikuti Guo dkk. [12]. Perhatian utama kami ada pada cara menguji model di data "
                  "kecil, yaitu membagi data per buah, menyediakan pembanding sederhana, memeriksa pengaruh latar, dan "
                  "memakai data uji hanya sekali.")],
        "Data Acquisition": [
            ("p", "1. Pengumpulan data. " + collection),
            ("p", "2. Kurasi dan label. Setiap buah diberi label satu kali saat foto diimpor, dengan kriteria segar "
                  "(kulit kencang dan utuh), tidak segar (keriput atau layu jelas tanpa pembusukan), dan busuk (lesi "
                  "pembusukan atau jamur yang jelas). Label berasal dari pengamatan visual tim dan tidak diuji di "
                  "laboratorium."),
            ("p", "3. Pembersihan dan kontrol mutu. Skrip impor menolak berkas tanpa metadata iPhone, berkas yang "
                  "pernah disunting, gambar di bawah 2000 px, gambar rusak, foto ganda, dan urutan waktu yang tidak "
                  "wajar. Hash SHA-256 setiap berkas asli dicatat. Kami juga memeriksa duplikat piksel dan kemiripan "
                  "dHash. " + (f"Hasilnya, {len(merged)} pasangan foto yang mirip digabung ke dalam satu grup."
                               if merged else "Tidak ditemukan pasangan foto mirip antar buah.")),
            ("p", "4. Pembagian data. Data dibagi per buah, sehingga semua foto dari satu buah selalu berada pada "
                  "bagian yang sama. Bagian train dan val kemudian digabung menjadi data development untuk "
                  "cross-validation, sedangkan test menjadi data uji."),
            ("table", ["Kelas", "Train", "Val", "Test", "Total"], count_rows),
            ("img", figures / "distribusi.png", "Distribusi foto per kelas dan bagian data."),
            ("img", figures / "contoh.png", "Contoh gambar dari data latih historis." if facts["attested"]
             else "Contoh foto data latih."),
            ("p", "5. EDA mutu foto. Tabel berikut berisi rata-rata per kelas dari buah di luar data uji."),
            ("table", ["Kelas", "Kecerahan", "Kontras", "Ketajaman", "Warna tomat"], quality_rows),
            ("img", figures / "kualitas.png", "Sebaran kecerahan, kontras, dan ketajaman per kelas."),
            ("p", "6. Transformasi. Salinan untuk training mengikuti orientasi EXIF, dikonversi ke profil warna sRGB, "
                  "diperkecil hingga sisi panjang 1120 px, dan dibersihkan dari EXIF. Sebelum masuk model, foto "
                  f"di-letterbox ke {selected['image_size']}x{selected['image_size']} (bilinear dengan padding abu-abu) "
                  "dan nilai piksel dinormalisasi ke rentang [0,1]. Augmentasi berupa flip, rotasi, translasi, zoom, "
                  "serta perubahan kontras dan kecerahan ringan hanya diterapkan pada data latih, dan hanya pada "
                  "konfigurasi yang memakainya. Setiap epoch mengambil contoh dalam jumlah seimbang per kelas. "
                  "Pengulangan foto ini tidak menambah data baru.")],
        "Methodology": [
            ("img", figures / "kerangka.png", "Kerangka penelitian."),
            ("table", ["Model", "Arsitektur", "LR", "Dropout", "Epoch / patience"], config_rows),
            ("p", "CNN dasar terdiri atas empat blok konvolusi (32, 64, 128, 256 filter) dengan BatchNorm, ReLU, dan "
                  "MaxPool, diikuti global average pooling, Dense 128, dan softmax. CNN residual diawali konvolusi 24 "
                  "kanal, lalu tiga blok residual separable convolution (48, 96, 160) dengan Group Normalization, "
                  "spatial dropout, dan regularisasi L2. Semua model dilatih dari bobot acak dengan Adam dan sparse "
                  "categorical cross-entropy."),
            ("p", f"Data uji ({sum(protocol['locked_test_counts'].values())} foto) dikunci saat dataset dibekukan. Buah "
                  f"sisanya dibagi ke dalam {folds} fold, dan satu buah tidak pernah muncul di dua fold. Setiap "
                  f"konfigurasi dilatih pada semua fold dengan {seeds} seed. Aturan pemilihan ditulis sebelum training: "
                  "ambil macro-F1 rata-rata tertinggi, dan jika selisihnya tidak melebihi satu simpangan baku, pilih "
                  "loss yang lebih rendah lalu parameter yang lebih sedikit. Model terpilih dilatih ulang pada seluruh "
                  "data development dengan jumlah epoch median dari cross-validation, kemudian diuji satu kali."),
            ("p", timing)],
        "Results": [
            ("p", "Tabel berikut merangkum cross-validation pada data development sebagai rata-rata ± simpangan antar "
                  f"seed (bagian No. 4 pada {notebook})."),
            ("table", ["Model", "Parameter", "Akurasi", "Macro-F1", "Loss", "ECE"], cv_rows),
            ("img", figures / "cv.png", "Macro-F1 cross-validation model dan pembanding."),
            ("img", figures / "learning_curve.png",
             f"Learning curve {model_name(name)} per fold (No. 5 pada notebook)."),
            ("p", f"Model yang terpilih adalah {model_name(name)}. Hasilnya pada data uji (No. 6 pada notebook):"),
            ("table", ["Model", "Akurasi", "Macro-F1", "Loss"], test_rows),
            ("img", figures / "confusion.png", "Confusion matrix data uji."),
            ("p", "Kode data, model, training, dan evaluasi ada di notebook (No. 1 sampai No. 7).")],
        "Evaluation": [
            ("p", "Kami mengukur akurasi, macro precision, recall, F1, confusion matrix, cross-entropy, dan ECE. Foto "
                  "dari buah yang sama saling berkaitan, jadi hasil juga dihitung per buah-kondisi dengan merata-ratakan "
                  "probabilitas dari tiga sudut."),
            ("table", ["Kelas", "Precision", "Recall", "Foto uji"], class_rows),
            ("p", f"Per buah-kondisi, model menebak benar {group['correct']} dari {group['n']} (akurasi "
                  f"{pct(group['accuracy'])}, macro-F1 {num(group['macro_f1'])}, interval Wilson 95% "
                  f"{pct(group['accuracy_wilson95'][0])} sampai {pct(group['accuracy_wilson95'][1])}). ECE per foto "
                  f"sebesar {num(result['ece']['mean'])}. "
                  + (f"Interval bootstrap per buah 95% untuk macro-F1 adalah {num(interval[0])} sampai "
                     f"{num(interval[1])}." if interval else "Interval bootstrap per buah tidak dapat dihitung.")),
            ("table", ["Gangguan pada data uji", "Akurasi", "Macro-F1"], robust_rows),
            ("p", "Perlu dicatat bahwa validasi tiap fold juga dipakai untuk early stopping, sehingga skor "
                  "cross-validation cenderung optimistis. Data uji tidak dipakai untuk memilih model, ambang, maupun "
                  "jumlah epoch.")],
        "Deployment": [
            ("p", "Model terpilih (seed pertama, ditentukan sebelum pengujian) dapat dijalankan di komputer lokal "
                  "dengan TensorFlow:"),
            ("code", f"python -m src.predict foto.jpg --run {run_path(facts)}\n"
                     f"python -m src.app --run {run_path(facts)}\n"
                     "# aplikasi terbuka di http://127.0.0.1:7860"),
            ("p", "Aplikasi menampilkan dugaan kelas, probabilitas, peringatan mutu foto, dan penanda bila hasil perlu "
                  "ditinjau. Model tidak dapat mengenali apakah objek pada foto adalah tomat dan tidak menilai keamanan "
                  "pangan. Demo web publik proyek ini masih memakai model lama, sehingga tidak mewakili hasil pada "
                  "laporan ini.")],
        "Analysis and Discussion": [("p", t) for t in findings(facts, report) + team] + [
            ("p", "Angka pada karya [1] sampai [4] tidak bisa dibandingkan langsung dengan angka kami karena tugas, "
                  "data, dan backbone-nya berbeda. Perbandingan yang setara dalam proyek ini hanya terhadap pembanding "
                  "sederhana pada fold dan data uji yang sama."),
            ("p", "Keterbatasan penelitian ini: " + "; ".join(limitations(facts)) + "."),
            ("p", "Untuk pengembangan berikutnya, kami menyarankan menambah buah dari lokasi, varietas, dan perangkat "
                  "yang berbeda, mengukur kesepakatan antar penilai, serta mencoba transfer learning sebagai studi "
                  "terpisah dengan data uji baru.")],
        "References": [("p", f"[{i}] {r}") for i, r in enumerate(REFERENCES, 1)],
        "AI Tools used": [("bullets", identity["ai_tools"])],
    }
    if facts["attested"]:
        owner = identity.get("pemotret") or "pemilik dataset"
        alike = facts["similarity"]
        data = content["Data Acquisition"]
        data[0] = ("p", f"1. Pengumpulan data. Menurut pernyataan {owner}, foto sumber diambil dengan iPhone. "
                        "Berkas asli kamera dan metadata EXIF tidak tersedia, sehingga perangkat, tanggal "
                        "pemotretan, dan riwayat gambar belum dapat diverifikasi. "
                        f"Dataset berisi {photos} gambar dalam {fruits} grup dengan tiga kondisi per grup. "
                        "Dokumentasi primer masih perlu dilengkapi.")
        data[1] = ("p", "2. Kurasi dan label. Setiap foto memiliki satu label dengan kriteria segar (kulit kencang dan "
                        "utuh), tidak segar (keriput atau layu jelas tanpa pembusukan), dan busuk (lesi pembusukan atau "
                        "jamur yang jelas). Label mengikuti susunan berkas dataset dan disetujui pemilik, belum diperiksa "
                        "penilai kedua, dan tidak diuji di laboratorium.")
        text = ("3. Pembersihan dan kontrol mutu. Hash SHA-256 setiap foto diperiksa saat dataset disiapkan. Kami juga "
                "memeriksa duplikat piksel dan kemiripan dHash. "
                + (f"Sebanyak {len(merged)} pasangan foto yang mirip digabung ke dalam satu grup." if merged else
                   "Tidak ditemukan pasangan foto mirip antar buah."))
        if alike:
            text += (f" Perbandingan piksel antar kondisi menunjukkan bahwa pada {alike['high']} dari {alike['fruits']} "
                     f"buah lebih dari separuh piksel nyaris sama (median {pct(alike['within'])}, sedangkan antar buah "
                     f"berbeda {pct(alike['between'])}). Latar, bayangan, dan posisi buah praktis tidak berubah, sehingga "
                     "perbedaan antarkondisi kemungkinan besar terbentuk saat pengolahan foto, bukan dari pemotretan "
                     "pada waktu yang berbeda.")
        data[2] = ("p", text)
        data[-1] = ("p", "6. Transformasi. Foto dipakai apa adanya (sisi panjang paling besar 1120 px, tanpa EXIF). "
                         "Sebelum masuk model, foto diubah ke RGB dan di-letterbox ke "
                         f"{selected['image_size']}x{selected['image_size']} (bilinear dengan padding abu-abu), lalu nilai "
                         "piksel dinormalisasi ke rentang [0,1]. Augmentasi berupa flip, rotasi, translasi, zoom, serta "
                         "perubahan kontras dan kecerahan ringan hanya diterapkan pada data latih, dan hanya pada "
                         "konfigurasi yang memakainya. Setiap epoch mengambil contoh dalam jumlah seimbang per kelas.")
        evaluation = content["Evaluation"]
        evaluation[0] = ("p", "Kami mengukur akurasi, macro precision, recall, F1, confusion matrix, cross-entropy, dan "
                              "ECE. Setiap buah hanya punya satu foto per kondisi, dan tiga foto dari satu buah saling "
                              "berkaitan.")
        content["Analysis and Discussion"][-1] = (
            "p", "Untuk pengembangan berikutnya, kami menyarankan menguji model pada foto kamera yang tidak diolah, "
                 "menambah variasi lokasi dan varietas, mengukur kesepakatan antar penilai, serta mencoba transfer "
                 "learning sebagai studi terpisah.")
        content["AI Tools used"] = [("bullets", [PHOTO_HISTORY_NOTE, *identity["ai_tools"]])]
    return content


def sign(document, author):
    """Ganti metadata bawaan template atau pustaka (nama pembuat templat, komentar generator)."""
    properties = document.core_properties
    properties.author = properties.last_modified_by = author or "Tomato Vision"
    properties.comments, properties.title = "", "Tomato Vision"


# ------------------------------------------------------------------ DOCX pada template resmi
def center_letterhead(document):
    """Kop: logo tetap di kiri, kolom kosong selebar sama di kanan, dan tabelnya di tengah halaman."""
    from docx.oxml.ns import qn
    from docx.shared import Twips
    for table in document.sections[0].header.tables:
        tbl = table._tbl
        grid = tbl.tblGrid.gridCol_lst
        if len(grid) != 2:
            continue
        total, side = int(sum(g.w for g in grid)), int(Twips(1200))
        extra = tbl.tblGrid.makeelement(qn("w:gridCol"), {})
        tbl.tblGrid.append(extra)
        widths = [side, total - 2 * side, side]
        for column, width in zip([*grid, extra], widths):
            column.w = width
        for row in tbl.tr_lst:
            logo, title = row.tc_lst
            blank = copy.deepcopy(logo)
            for child in blank.p_lst:
                blank.remove(child)
            blank.append(blank.makeelement(qn("w:p"), {}))
            row.append(blank)
            for cell, width in zip((logo, title, blank), widths):
                cell.width = width
        properties = tbl.tblPr
        for old in properties.findall(qn("w:tblInd")) + properties.findall(qn("w:jc")):
            properties.remove(old)
        middle = properties.makeelement(qn("w:jc"), {qn("w:val"): "center"})
        properties.insert_element_before(middle, "w:tblCellSpacing", "w:tblBorders", "w:shd", "w:tblLayout",
                                         "w:tblCellMar", "w:tblLook")


def fill_template(template, content, members, target, banner=None, author=None):
    import docx
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt
    from docx.text.paragraph import Paragraph

    document = docx.Document(template)
    cells = [row.cells[0] for row in document.tables[0].rows]

    def find(heading):
        for start, cell in enumerate(cells):
            if cell.text.strip().startswith(heading):
                for candidate in cells[start:]:
                    for paragraph in candidate.paragraphs:
                        if paragraph.text.strip() == "…":
                            return candidate, paragraph
        raise ValueError(f"Template tidak memuat bagian '{heading}'")

    # Semua tempat isian dicari sebelum diisi, supaya teks yang ditulis tidak dikira judul bagian.
    places = {heading: find(heading) for heading in [*content, "Member"]}

    def paragraph(cell, text, size=10, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, font=None):
        p = cell.add_paragraph()
        p.alignment = align
        p.paragraph_format.space_after = Pt(4)
        run = p.add_run(text)
        run.font.size, run.italic = Pt(size), italic
        if font:
            run.font.name = font
        return p

    def keep_row(row, with_next=True):
        row._tr.get_or_add_trPr().append(row._tr.makeelement(qn("w:cantSplit"), {}))
        if with_next:
            for each in row.cells:
                for p in each.paragraphs:
                    p.paragraph_format.keep_with_next = True

    def cell_margins(tbl, top, bottom):
        margins = tbl.tblPr.makeelement(qn("w:tblCellMar"), {})
        for edge, twips in (("top", top), ("left", 80), ("bottom", bottom), ("right", 80)):
            margins.append(margins.makeelement(qn(f"w:{edge}"), {qn("w:w"): str(twips), qn("w:type"): "dxa"}))
        tbl.tblPr.insert_element_before(margins, "w:tblLook", "w:tblCaption", "w:tblDescription", "w:tblPrChange")

    def table(cell, headers, rows):
        made = cell.add_table(rows=1, cols=len(headers))
        for r, values in enumerate([headers, *rows]):
            target_cells = made.rows[0].cells if r == 0 else made.add_row().cells
            for target_cell, value in zip(target_cells, values):
                target_cell.text = str(value)
                spacing = target_cell.paragraphs[0].paragraph_format
                spacing.space_before = spacing.space_after = Pt(0)
                spacing.line_spacing = 1.0
                for run in target_cell.paragraphs[0].runs:
                    run.font.size, run.bold = Pt(8), r == 0
        # Lebar kolom mengikuti panjang isi, totalnya lebih sempit daripada sel induk supaya tidak melewati garis.
        weights = [min(max(max(len(str(v)) for v in column), 8), 32) for column in zip(headers, *rows)]
        made.autofit = False
        for column, grid, weight in zip(made.columns, made._tbl.tblGrid.gridCol_lst, weights):
            grid.w = width = int(Inches(TABLE_WIDTH) * weight / sum(weights))
            for each in column.cells:
                each.width = width
        properties = made._tbl.tblPr
        total = properties.find(qn("w:tblW"))
        total.set(qn("w:type"), "dxa")
        total.set(qn("w:w"), str(int(TABLE_WIDTH * 1440)))
        indent = properties.makeelement(qn("w:tblInd"), {qn("w:w"): "80", qn("w:type"): "dxa"})
        borders = properties.makeelement(qn("w:tblBorders"), {})
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            borders.append(borders.makeelement(qn(f"w:{edge}"), {qn("w:val"): "single", qn("w:sz"): "4",
                                                                 qn("w:color"): "808080"}))
        after = ("w:shd", "w:tblLayout", "w:tblCellMar", "w:tblLook")
        properties.insert_element_before(indent, "w:tblBorders", *after)
        properties.insert_element_before(borders, *after)
        cell_margins(made._tbl, 0, 0)
        cell.paragraphs[-1].paragraph_format.space_after = Pt(0)   # paragraf wajib sesudah tabel dibuat tipis
        cell.paragraphs[-1].paragraph_format.line_spacing = Pt(8)
        for row in made.rows:  # tabel kecil tidak terpotong antar halaman
            keep_row(row, with_next=row._tr is not made.rows[-1]._tr)

    cell_margins(document.tables[0]._tbl, 60, 60)   # teks tidak menempel pada garis sel

    # Baris judul dan petunjuk template tidak terpotong dan ikut ke halaman isinya.
    filled = [each._tc for each, _ in places.values()]
    for row in document.tables[0].rows:
        if row.cells[0]._tc not in filled:
            keep_row(row)

    member_cell, member_mark = places.pop("Member")
    numbered = [p for p in member_cell.paragraphs if p.style.name == "List Paragraph"]
    if not numbered:
        raise ValueError("Template tidak memuat daftar anggota")
    while len(numbered) < len(members):
        clone = copy.deepcopy(numbered[-1]._p)
        numbered[-1]._p.addnext(clone)
        numbered.append(Paragraph(clone, numbered[-1]._parent))
    for i, p in enumerate(numbered):
        if i < len(members):
            p.add_run(members[i])
        else:
            p._p.getparent().remove(p._p)
    member_mark._p.getparent().remove(member_mark._p)

    figure = 0
    for heading, blocks in content.items():
        cell, mark = places[heading]
        mark._p.getparent().remove(mark._p)
        if banner and heading == "Project of Week:":
            paragraph(cell, banner, 12).runs[0].bold = True
        for block in blocks:
            if block[0] == "p":
                paragraph(cell, block[1], 9 if heading == "References" else 10)
            elif block[0] == "bullets":
                for item in block[1]:
                    paragraph(cell, "• " + item, align=WD_ALIGN_PARAGRAPH.LEFT)
            elif block[0] == "code":
                paragraph(cell, block[1], 8, align=WD_ALIGN_PARAGRAPH.LEFT, font="Courier New")
            elif block[0] == "table":
                table(cell, block[1], block[2])
            else:
                figure += 1
                p = cell.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.keep_with_next = True
                p.add_run().add_picture(str(block[1]), width=Inches(5.1))
                paragraph(cell, f"Gambar {figure}. {block[2]}", 8, True, WD_ALIGN_PARAGRAPH.CENTER)
        if not cell.paragraphs:   # sel Word wajib diakhiri paragraf
            cell.add_paragraph()
        for p in cell.paragraphs:   # baris kosong bawaan template dibuang
            before, after = p._p.getprevious(), p._p.getnext()
            if (not p.text.strip() and not p._p.xpath(".//w:drawing") and before.tag != qn("w:tbl")
                    and (after is not None or before.tag == qn("w:p"))):
                p._p.getparent().remove(p._p)
    left = [p.text for c in cells for p in c.paragraphs if p.text.strip() == "…"]
    if left:
        raise ValueError(f"Masih ada {len(left)} bagian template yang kosong")
    center_letterhead(document)
    sign(document, author)
    document.save(target)


# ------------------------------------------------------------------ notebook
def source_of(*functions):
    """Kode asli proyek disalin ke notebook; impor antar modul dibuang karena semuanya ada di satu berkas."""
    text = "\n\n".join(inspect.getsource(f).rstrip() for f in functions)
    return re.sub(r"(?m)^[ \t]*from src[.\w]* import .*\n", "", text)


def build_notebook(facts, dataset_zip, target, banner=None):
    """Notebook yang berdiri sendiri: hanya butuh ZIP dataset di folder yang sama."""
    import nbformat
    from nbclient import NotebookClient
    from src import config, cv_study, evaluate, model, preprocessing, quality, train

    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    protocol, name, seed = facts["protocol"], facts["name"], facts["seed"]
    settings = protocol["stage1_configs"][name]
    plan = load_json(facts["study"] / "final_plan.json")[name]
    recorded = facts["result"]["per_seed"][0]
    rows = [{"model": model_name(n), "akurasi": r["accuracy"]["mean"], "macro_f1": r["macro_f1"]["mean"],
             "std_macro_f1": r["macro_f1"]["std"], "loss": r["loss"]["mean"]} for n, r in facts["cv"].items()]
    rows += [{"model": REFERENCE_NAMES[n], "akurasi": r["accuracy"], "macro_f1": r["macro_f1"], "loss": r["loss"]}
             for n, r in facts["cv_references"].items()]
    history = [{k: json.loads(p.read_text())["history"][k] for k in ("loss", "accuracy", "val_loss", "val_accuracy")}
               for p in sorted((facts["study"] / "runs" / name).glob(f"f*_s{seed}.json"))]
    literal = lambda value: json.dumps(value)   # angka dan teks saja, sah sebagai literal Python
    wrapped = lambda value: pformat(value, width=100, compact=True, sort_dicts=False)   # sel tidak melebar
    requirements = (ROOT_DIR / "requirements.txt").read_text(encoding="utf-8").strip()
    provenance = (
        "**Eksperimen historis.** Menurut pemilik, foto sumber "
        "diambil dengan iPhone. Berkas kamera tidak tersedia dan bukti data primer perlu dilengkapi.\n\n"
        if facts["attested"] else ""
    )

    cells = [
        md("# Tomato Vision: klasifikasi kesegaran tomat\n\n" + (f"**{banner}**\n\n" if banner else "") + provenance +
           f"Letakkan `{dataset_zip.name}` di folder yang sama dengan notebook ini, lalu jalankan semua sel.\n\n"
           f"Dependensi:\n```\n{requirements}\n```"),
        code("import hashlib, io, json, math, zipfile\nfrom dataclasses import asdict, dataclass\n"
             "from pathlib import Path\n\nimport matplotlib.pyplot as plt\nimport numpy as np\nimport pandas as pd\n"
             "import tensorflow as tf\nfrom PIL import Image, ImageCms, ImageFilter, ImageOps\n"
             "from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss\n\n"
             f"DATASET_ZIP = Path({literal(dataset_zip.name)})\n"
             "with zipfile.ZipFile(DATASET_ZIP) as archive:\n    archive.extractall('.')\n"
             "DATA = Path('dataset')"),
        code(f"CLASS_NAMES = {config.CLASS_NAMES}\nNUM_CLASSES = 3\nIMAGE_SIZE = (128, 128)\nBATCH_SIZE = 16\n"
             "RANDOM_SEED = 42\nLEARNING_RATE = 0.001\nImage.MAX_IMAGE_PIXELS = 25_000_000\n"
             "resolve_path = Path\n\n" + source_of(config.ExperimentConfig)),
        md("## No. 1: Dataset dan EDA"),
        code("data = pd.read_csv(DATA / 'labels.csv')\n"
             "for row in data.itertuples():\n"
             "    assert hashlib.sha256((DATA / row.file).read_bytes()).hexdigest() == row.sha256, row.file\n"
             "assert data.groupby('fruit_id').role.nunique().max() == 1, 'buah bocor antara development dan uji'\n"
             "assert data[data.role == 'dev'].groupby('fruit_id').cv_fold.nunique().max() == 1, 'buah bocor antar fold'\n"
             "print(len(data), 'foto,', data.fruit_id.nunique(), 'buah')\n"
             "display(pd.crosstab(data.label, data.role, margins=True))\n"
             "display(data.groupby(['label', 'role']).fruit_id.nunique().unstack())"),
        md("## No. 2: Preprocessing"),
        code(source_of(preprocessing.upright_srgb, preprocessing.load_image, preprocessing.make_augmentation,
                       preprocessing.array_dataset, preprocessing.balanced_indices)),
        code("fig, axes = plt.subplots(3, 4, figsize=(10, 7))\n"
             "for row, label in zip(axes, CLASS_NAMES):\n"
             "    pool = data[(data.label == label) & (data.role == 'dev')].drop_duplicates('fruit_id')\n"
             "    for ax, item in zip(row, pool.head(4).itertuples()):\n"
             "        ax.imshow(load_image(DATA / item.file)); ax.set_title(f'{label} {item.fruit_id}', fontsize=8)\n"
             "    for ax in row: ax.axis('off')\nplt.tight_layout(); plt.show()"),
        code(f"SHARPNESS_MIN = {quality.SHARPNESS_MIN}\nTOMATO_COLOR_MIN = {quality.TOMATO_COLOR_MIN}\n"
             "PAD_VALUE = np.float32(127 / 255)\n\n"
             + source_of(quality.content_sharpness, quality.tomato_color_fraction, quality.assess_quality)),
        code("dev_rows = data[data.role == 'dev']\n"
             "measured = pd.DataFrame([assess_quality(load_image(DATA / f)) for f in dev_rows.file])\n"
             "measured['label'] = dev_rows.label.to_numpy()\n"
             "columns = ['brightness', 'contrast', 'edge_variance', 'tomato_color_fraction']\n"
             "display(measured.groupby('label')[columns].mean())\n"
             "measured.boxplot(column=columns[:3], by='label', figsize=(10, 3.5), layout=(1, 3)); plt.show()"),
        md("## No. 3: Model"),
        code(source_of(model.build_model)),
        code(f"config = ExperimentConfig(**{wrapped(settings)})\nprint('Model terpilih:', {literal(model_name(name))})\n"
             "build_model(config=config).summary()"),
        md("## No. 4: Training dan cross-validation\n\nTabel di bawah adalah hasil studi lengkap "
           f"({len(protocol['folds'])} fold, {len(protocol['seeds'])} seed). Ubah `JALANKAN_CV = True` untuk mengulang "
           "satu seed pada model terpilih; ini memakan waktu lama."),
        code(source_of(train.fit_loop, evaluate.predict_batches, evaluate.metrics)),
        code(f"cv_table = pd.DataFrame({wrapped(rows)})\ndisplay(cv_table)"),
        code(source_of(cv_study.set_seed) + "\n\n"
             "def to_arrays(rows):\n"
             "    images = np.stack([np.rint(load_image(DATA / f, config.image_size) * 255).astype(np.uint8) for f in rows.file])\n"
             "    return images.astype('float32') / 255, rows.label.map(CLASS_NAMES.index).to_numpy()\n\n"
             "dev = data[data.role == 'dev']\nx_dev, y_dev = to_arrays(dev)\n\n"
             "JALANKAN_CV = False\nif JALANKAN_CV:\n"
             "    for fold in sorted(dev.cv_fold.unique()):\n"
             "        held = (dev.cv_fold == fold).to_numpy()\n"
             "        set_seed(config)\n        candidate = build_model(config=config)\n"
             "        fit_loop(candidate, x_dev[~held], y_dev[~held], config, validation=(x_dev[held], y_dev[held]),\n"
             "                 label=f'fold {fold}')\n"
             "        print(metrics(y_dev[held], predict_batches(candidate, x_dev[held]))['macro_f1'])"),
        md("## No. 5: Learning curve (dari studi)"),
        code(f"history = {wrapped(history)}\n"
             "fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))\n"
             "for run in history:\n"
             "    for ax, key in zip(axes, ('loss', 'accuracy')):\n"
             "        ax.plot(run[key], color='navy', alpha=.5); ax.plot(run['val_' + key], color='firebrick', alpha=.6)\n"
             "        ax.set(title=key, xlabel='epoch')\n"
             "plt.show()"),
        md("## No. 6: Latih model akhir dan evaluasi data uji\n\nJumlah epoch dan jadwal learning rate diambil dari "
           "cross-validation. Data uji tidak ikut dipakai saat training."),
        code(f"EPOCHS = {plan['epochs']}\nLR_TRAJECTORY = {wrapped(plan['lr_trajectory'])}\n"
             "set_seed(config)\nfinal_model = build_model(config=config)\n"
             "fit_loop(final_model, x_dev, y_dev, config, lr_trajectory=LR_TRAJECTORY, fixed_epochs=EPOCHS, label='akhir')\n"
             "final_model.save('tomato_model.keras')"),
        code("test_rows = data[data.role == 'test'].reset_index(drop=True)\nx_test, y_test = to_arrays(test_rows)\n"
             "probs = predict_batches(final_model, x_test)\nscore = metrics(y_test, probs)\n"
             f"studi = {{'akurasi': {recorded['accuracy']}, 'macro_f1': {recorded['macro_f1']}}}\n"
             "display(pd.DataFrame({'notebook ini': {'akurasi': score['accuracy'], 'macro_f1': score['macro_f1']},\n"
             f"                      'studi (seed {seed})': studi}}))\n"
             "display(pd.DataFrame(score['report']).T)\n"
             "display(pd.DataFrame(score['confusion_matrix'], index=CLASS_NAMES, columns=CLASS_NAMES))"),
        md("## No. 7: Uji gangguan dan analisis kesalahan"),
        code("blur = np.stack([np.asarray(Image.fromarray((im * 255).astype('uint8')).filter(ImageFilter.GaussianBlur(1)),\n"
             "                            dtype=np.float32) / 255 for im in x_test])\n"
             "scenarios = {'lebih gelap': np.clip(x_test * .8, 0, 1), 'lebih terang': np.clip(x_test * 1.2, 0, 1), 'buram': blur}\n"
             "display(pd.DataFrame({k: {m: metrics(y_test, predict_batches(final_model, v))[m] for m in ('accuracy', 'macro_f1')}\n"
             "                      for k, v in scenarios.items()}).T)"),
        code("test_rows['prediksi'] = [CLASS_NAMES[i] for i in probs.argmax(1)]\ntest_rows['keyakinan'] = probs.max(1)\n"
             "wrong = test_rows[test_rows.prediksi != test_rows.label]\n"
             "display(wrong[['file', 'label', 'prediksi', 'keyakinan']])\n"
             "for item in wrong.head(6).itertuples():\n"
             "    plt.figure(figsize=(2.5, 2.5)); plt.imshow(load_image(DATA / item.file)); plt.axis('off')\n"
             "    plt.title(f'{item.label} -> {item.prediksi}', fontsize=9); plt.show()"),
    ]
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    # Dijalankan di folder kosong yang hanya berisi ZIP dataset: bukti notebook tidak bergantung pada kode proyek.
    with tempfile.TemporaryDirectory() as folder:
        shutil.copyfile(dataset_zip, Path(folder) / dataset_zip.name)
        NotebookClient(notebook, timeout=3600, kernel_name="python3", resources={"metadata": {"path": folder}}).execute()
    nbformat.write(notebook, target)


def convert_pdf(docx_path):
    office = shutil.which("soffice") or shutil.which("libreoffice")
    bundled = Path("/Applications/LibreOffice.app/Contents/MacOS/soffice")
    office = office or (str(bundled) if bundled.exists() else None)
    if not office:
        return False
    subprocess.run([office, "--headless", "--convert-to", "pdf", "--outdir", str(docx_path.parent), str(docx_path)],
                   check=True, capture_output=True, timeout=300)
    return docx_path.with_suffix(".pdf").is_file()


def backup(path):
    if path.exists():
        kept = path.with_name(f"{path.name}.cadangan_{datetime.now():%Y%m%d_%H%M%S_%f}")
        path.rename(kept)
        return kept


def write_zip(target, folder, paths):
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(folder).as_posix())
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"ZIP rusak: {target.name}")


def assemble(study, output=OUTPUT, identity=IDENTITY, template=TEMPLATE, notes=NOTES, rehearsal=False):
    """Bangun semua berkas di folder sementara; folder keluaran lama baru dipindahkan bila semuanya berhasil."""
    output, template = resolve_path(output), resolve_path(template)
    if rehearsal and output.resolve().is_relative_to(SUBMISSION):
        raise ValueError("Hasil latihan tidak boleh ditulis ke folder submission/")
    if not template.is_file():
        raise ValueError(f"Template resmi tidak ditemukan: {template} (salin dari dosen, atau pakai --templat)")
    identity = load_identity(identity, rehearsal)
    files = file_names(identity)
    facts = collect(study, rehearsal)
    if facts["attested"] and output.resolve().is_relative_to(SUBMISSION):
        raise ValueError("Eksperimen historis memakai folder peninjauan di luar submission/")
    staging = output.with_name(output.name + ".sedang_disusun")
    if staging.exists():
        shutil.rmtree(staging)   # hanya sisa penyusunan gagal sebelumnya
    figures = staging / "gambar"
    figures.mkdir(parents=True)
    banner = BANNER if rehearsal else None
    report = audit(facts["protocol"]["bundle"], figures, facts["protocol"].get("archive") or staging, notes,
                   rehearsal=rehearsal or facts["attested"])
    result_figures(facts, figures)
    export_dataset(facts, staging / "dataset")
    write_zip(staging / files["dataset"], staging,
              sorted(p for p in (staging / "dataset").rglob("*") if p.is_file()))
    build_notebook(facts, staging / files["dataset"], staging / files["notebook"], banner)
    content = sections(facts, report, identity, figures)
    fill_template(template, content, identity["anggota"], staging / files["docx"], banner, identity["grup"])
    from scripts.slide_pengumpulan import build_slides
    slides = build_slides(facts, report, content, identity, figures, staging / files["slides"], banner)
    pdf = convert_pdf(staging / files["docx"])
    atomic_json(staging / "status.json", dict(
        dibuat=datetime.now().astimezone().isoformat(timespec="seconds"),
        research_data=not (rehearsal or facts["attested"]),
        data_status=ATTESTED if facts["attested"] else "latihan" if rehearsal else "original_camera_verified",
        berkas=files, studi=facts["study"].name, selected=facts["name"],
        dataset_fingerprint=facts["meta"]["fingerprint"], slides=slides, peringatan=report["warnings"]))
    previous = backup(output)
    staging.rename(output)
    return dict(output=output, pdf=pdf, previous=previous, warnings=report["warnings"], files=files)


def package(output=OUTPUT, target=None):
    """Periksa berkas, lalu isi folder pengumpulan dengan PPT, notebook, PDF, dataset, dan ZIP semuanya."""
    import nbformat
    output = resolve_path(output)
    status = load_json(output / "status.json")
    files = status["berkas"]
    target = resolve_path(target) if target else SUBMISSION if status["research_data"] else output / "paket"
    if not status["research_data"] and target.resolve().is_relative_to(SUBMISSION):
        raise ValueError("Paket latihan atau historis memakai folder peninjauan di luar submission/")
    document, pdf = output / files["docx"], output / files["pdf"]
    needed = [output / files[k] for k in ("slides", "notebook", "pdf", "dataset")]
    problems = [f"tidak ada: {p.name}" for p in [document, *needed] if not p.is_file()]
    if problems:
        hint = (f"\nBuat PDF: buka {document.name} di Word, Simpan Sebagai PDF di folder yang sama."
                if not pdf.is_file() else "")
        raise ValueError("\n".join(problems) + hint)
    if pdf.read_bytes()[:5] != b"%PDF-":
        raise ValueError(f"{pdf.name} bukan berkas PDF")
    if pdf.stat().st_mtime < document.stat().st_mtime:
        raise ValueError("PDF lebih lama daripada DOCX; ekspor ulang PDF dari DOCX terbaru")
    slides_pdf = output / files["slides_pdf"]   # opsional; bila ada harus sesuai PPT terbaru
    if slides_pdf.is_file():
        if slides_pdf.read_bytes()[:5] != b"%PDF-" or slides_pdf.stat().st_mtime < (output / files["slides"]).stat().st_mtime:
            raise ValueError(f"{slides_pdf.name} rusak atau lebih lama daripada PPT; ekspor ulang dari PowerPoint")
        needed.insert(1, slides_pdf)
    if (output / "README.md").is_file():
        needed.append(output / "README.md")
    notebook = nbformat.read(output / files["notebook"], as_version=4)
    nbformat.validate(notebook)
    code = [c for c in notebook.cells if c.cell_type == "code"]
    if any(c.execution_count is None or any(o.output_type == "error" for o in c.outputs) for c in code):
        raise ValueError("Notebook belum dijalankan penuh atau memuat error")
    with zipfile.ZipFile(output / files["dataset"]) as archive:
        rows = list(csv.DictReader(io.StringIO(archive.read("dataset/labels.csv").decode("utf-8"))))
        names = set(archive.namelist())
        listed = {f"dataset/{r['file']}": r["sha256"] for r in rows}
        wrong = [n for n, digest in listed.items()
                 if n not in names or hashlib.sha256(archive.read(n)).hexdigest() != digest]
        wrong += [n for n in names if n.startswith("dataset/images/") and n not in listed]
    if wrong:
        raise ValueError(f"Dataset tidak cocok dengan labels.csv: {wrong[:5]}")
    staging = target.with_name(target.name + ".sedang_dikemas")
    if staging.exists():
        shutil.rmtree(staging)   # hanya sisa pengemasan gagal sebelumnya
    staging.mkdir(parents=True)
    copies = [Path(shutil.copyfile(p, staging / p.name)) for p in needed]
    write_zip(staging / files["zip"], staging, copies)
    if target.exists() and any(target.iterdir()):
        kept = (ROOT_DIR / "outputs/cadangan" if target == SUBMISSION else target.parent) \
            / f"{target.name}.cadangan_{datetime.now():%Y%m%d_%H%M%S_%f}"
        kept.parent.mkdir(parents=True, exist_ok=True)
        target.rename(kept)
    elif target.exists():
        target.rmdir()
    staging.rename(target)
    return target / files["zip"], target


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("susun")
    make.add_argument("--studi", required=True)
    make.add_argument("--identitas", default=IDENTITY)
    make.add_argument("--templat", default=TEMPLATE)
    make.add_argument("--keluaran", default=OUTPUT)
    make.add_argument("--latihan", action="store_true")
    pack = commands.add_parser("kemas")
    pack.add_argument("--keluaran", default=OUTPUT)
    pack.add_argument("--tujuan", help="folder hasil kemasan (bawaan: submission/)")
    args = parser.parse_args()
    try:
        if args.command == "susun":
            made = assemble(args.studi, args.keluaran, args.identitas, args.templat, rehearsal=args.latihan)
            if made["previous"]:
                print(f"Keluaran lama dipindahkan ke {made['previous']}")
            print(f"Berkas disusun di {made['output']}")
            for warning in made["warnings"]:
                print(f"PERINGATAN DATA: {warning}")
            print("PDF dibuat." if made["pdf"] else
                  f"PDF belum ada: buka {made['files']['docx']} di Word, periksa tata letak, Simpan Sebagai PDF di folder itu.")
            print("Sesudah diperiksa: python -m scripts.buat_pengumpulan kemas")
        else:
            final, target = package(args.keluaran, args.tujuan)
            print(f"Berkas pengumpulan di {target}\nUnggah: {final.name}")
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        raise SystemExit(str(error))


if __name__ == "__main__":
    main()
