"""Berkas pengumpulan IS794 (revisi) untuk studi perbandingan model: laporan, slide, notebook, dataset, poster.

    python -m scripts.pengumpulan_perbandingan susun    # ke outputs/pengumpulan_perbandingan/ (lama dicadangkan)
    python -m scripts.pengumpulan_perbandingan kemas    # ke submission/ (isi lama dihapus, kecuali poster_sumber/ dan README.md)

Semua angka dibaca dari artefak studi (outputs/experiments/perbandingan_model/, site/data/perbandingan.json,
models/release/) dan dari notebook yang dijalankan ulang di folder kosong. Laporan diisi ke template dosen di folder
sementara lalu diekspor ke PDF lewat Microsoft Word; slide lewat PowerPoint (AppleScript). Tidak ada DOCX yang disimpan.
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

from src.artifacts import atomic_json
from src.config import CLASS_NAMES, ROOT_DIR, resolve_path

STUDY = ROOT_DIR / "outputs/experiments/perbandingan_model"
FRAME = ROOT_DIR / "outputs/experiments/foto_lama/frame.csv"
RELEASE = ROOT_DIR / "models/release/mobilenet_v2_lr"
SITE = ROOT_DIR / "site/data/perbandingan.json"
EXTERNAL = ROOT_DIR / "data/eksternal"
POSTER = ROOT_DIR / "submission/poster_sumber"
OUTPUT = ROOT_DIR / "outputs/pengumpulan_perbandingan"
SUBMISSION = ROOT_DIR / "submission"
DEMO_URL = "https://sellebeww.github.io/tomato-vision/"
KEEP_IN_SUBMISSION = {"poster_sumber", "README.md"}   # sumber poster dan catatan status tidak ikut dicadangkan

BACKBONES = {"mobilenet_v2": "MobileNetV2", "efficientnet_b0": "EfficientNetB0", "resnet50": "ResNet50",
             "densenet121": "DenseNet121", "convnext_tiny": "ConvNeXt-Tiny"}
HEADS = {"regresi_logistik": "regresi logistik", "svm_rbf": "SVM RBF"}
OTHER_NAMES = {"regresi_logistik": "Regresi logistik (warna)", "svm_rbf": "SVM RBF (warna)", "knn_7": "kNN k=7 (warna)",
               "naive_bayes": "Naive Bayes (warna)", "lda": "LDA (warna)", "random_forest": "Random Forest (warna)",
               "extra_trees": "Extra Trees (warna)", "hist_gradient_boosting": "Gradient Boosting (warna)",
               "cnn_baseline": "CNN dari nol, tanpa augmentasi, momentum BN 0,99", "cnn_baseline_augmented": "CNN dari nol + augmentasi",
               "cnn_regularized": "CNN dari nol, teregularisasi", "mayoritas": "Tebak kelas terbanyak",
               "latar_saja": "Hanya melihat latar (tepi foto)"}
FAMILIES = {"acuan": "acuan", "klasik": "klasik", "transfer": "transfer learning", "cnn_dari_nol": "CNN dari nol"}
FAMILY_COLORS = {"acuan": "#B7C2BB", "klasik": "#E9A32B", "transfer": "#2F6B4F", "cnn_dari_nol": "#1D2B44"}
DEMO_NAME = "MobileNetV2 + regresi logistik + data eksternal"


# ------------------------------------------------------------------ bantuan laporan (dipindah dari penyusun CNN lama)
IDENTITY = ROOT_DIR / "tugas/identitas.json"


TEMPLATE = ROOT_DIR / "tugas/template/IS794_Gsl2026-2027__Project_Template.docx"


TABLE_WIDTH = 5.9   # inci; sel isian template selebar sekitar 6,1 inci


CRITERIA = {"segar": "Kulit kencang dan utuh", "tidak_segar": "Keriput atau layu jelas, belum membusuk",
            "busuk": "Ada lesi pembusukan atau jamur yang jelas"}


NAVY, TOMATO, YELLOW = "1D2B44", "B83227", "F2C14E"


def pct(value):
    return f"{value * 100:.1f}".replace(".", ",") + "%"


def num(value):
    return f"{value:.3f}".replace(".", ",")


def class_name(name):
    return name.replace("_", " ")


def file_names(identity):
    """Nama berkas mengikuti format tugas: IS794-Deep Learning-<kelas>-<kelompok>-..."""
    clean = lambda value: re.sub(r'[\\/:*?"<>|]+', "_", str(value)).strip(" ._")
    base = f"IS794-Deep Learning-{clean(identity['kelas'])}-{clean(identity.get('nomor_grup') or identity['grup'])}"
    return dict(slides=f"{base}-Presentation.pptx", docx=f"{base}-Report.docx", pdf=f"{base}-Report.pdf",
                slides_pdf=f"{base}-Presentation.pdf",
                notebook=f"{base}-Code.ipynb", dataset=f"{base}-Dataset.zip", zip=f"{base}-Presentation Final.zip")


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


def sign(document, author):
    """Ganti metadata bawaan template atau pustaka (nama pembuat templat, komentar generator)."""
    properties = document.core_properties
    properties.author = properties.last_modified_by = author or "Tomato Vision"
    properties.comments, properties.title = "", "Tomato Vision"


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
    from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from PIL import Image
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
        layout = p.paragraph_format
        layout.space_before, layout.space_after, layout.line_spacing = Pt(0), Pt(4), 1.0
        if "http" in text:   # rata kanan-kiri merenggangkan baris yang memuat URL panjang
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        run = p.add_run(text)
        run.font.size, run.italic = Pt(size), italic
        run.font.name = font or "Calibri"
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
                target_cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                if r == 0:
                    shade = target_cell._tc.get_or_add_tcPr()
                    shade.append(shade.makeelement(qn("w:shd"), {qn("w:val"): "clear", qn("w:fill"): "DEEAF6"}))
                if re.fullmatch(r"[-+−≥≤ ]*[\d.,%]+( – [\d.,]+)?|-", str(value)):
                    target_cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in target_cell.paragraphs[0].runs:
                    run.font.name, run.font.size, run.bold = "Calibri", Pt(9), r == 0
        # Lebar kolom mengikuti panjang isi, totalnya lebih sempit daripada sel induk supaya tidak melewati garis.
        # lebar khusus untuk dua tabel teks panjang, supaya barisnya pendek dan tabel tidak terbelah halaman
        weights = {"Ref.": [6, 24, 22, 38], "Sumber": [34, 30, 17, 19]}.get(headers[0]) or [
            min(max(max(len(str(v)) for v in column), 10), 32) for column in zip(headers, *rows)]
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
        cell_margins(made._tbl, *((0, 0) if headers[0] in ("Ref.", "Sumber") else (15, 15)))
        cell.paragraphs[-1].paragraph_format.space_after = Pt(0)   # paragraf wajib sesudah tabel dibuat tipis
        cell.paragraphs[-1].paragraph_format.line_spacing = Pt(8)
        head = made.rows[0]._tr.get_or_add_trPr()
        head.append(head.makeelement(qn("w:tblHeader"), {}))   # judul kolom diulang bila tabel pindah halaman
        for row in made.rows:  # tabel kecil tidak terpotong antar halaman
            keep_row(row, with_next=row._tr is not made.rows[-1]._tr)

    for height in document.tables[0]._tbl.xpath(".//w:trHeight"):   # tinggi baris bawaan membuat ruang kosong
        height.getparent().remove(height)
    cell_margins(document.tables[0]._tbl, 80, 80)   # teks tidak menempel pada garis sel

    # Baris judul dan petunjuk template tidak terpotong dan ikut ke halaman isinya.
    filled = [each._tc for each, _ in places.values()]
    for row in document.tables[0].rows:
        if row.cells[0]._tc not in filled:
            keep_row(row)

    for cell in cells:   # teks bawaan template: satu font dan ukuran
        for p in cell.paragraphs:
            for run in p.runs:
                run.font.name, run.font.size = "Calibri", Pt(11 if run.bold else 10)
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
            run = p.add_run(members[i])
            run.font.name, run.font.size = "Calibri", Pt(10)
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
                if heading == "References":
                    layout = paragraph(cell, block[1], align=WD_ALIGN_PARAGRAPH.LEFT).paragraph_format
                    layout.left_indent, layout.first_line_indent = Inches(.32), Inches(-.32)
                else:
                    paragraph(cell, block[1])
            elif block[0] == "bullets":
                for item in block[1]:
                    layout = paragraph(cell, "•\t" + item, align=WD_ALIGN_PARAGRAPH.LEFT).paragraph_format
                    layout.left_indent, layout.first_line_indent = Inches(.22), Inches(-.22)
            elif block[0] == "code":
                paragraph(cell, block[1], 8, align=WD_ALIGN_PARAGRAPH.LEFT, font="Courier New")
            elif block[0] == "table":
                table(cell, block[1], block[2])
            else:
                figure += 1
                p = cell.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.keep_with_next = True
                p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(4), Pt(3)
                with Image.open(block[1]) as image:   # gambar tinggi diperkecil agar tidak memakan satu halaman
                    width = min(5.6, 2.8 * image.width / image.height)
                p.add_run().add_picture(str(block[1]), width=Inches(width))
                paragraph(cell, f"Gambar {figure}. {block[2]}", 9, True, WD_ALIGN_PARAGRAPH.CENTER)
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
    for tail in document.paragraphs[::-1]:
        if tail.text.strip():
            break
        tail.paragraph_format.space_before = tail.paragraph_format.space_after = Pt(0)
        tail.paragraph_format.line_spacing = Pt(1)
        mark = tail._p.get_or_add_pPr()
        size = mark.makeelement(qn("w:rPr"), {})
        size.append(size.makeelement(qn("w:sz"), {qn("w:val"): "2"}))
        mark.append(size)
    center_letterhead(document)
    sign(document, author)
    document.save(target)


def source_of(*functions):
    """Kode asli proyek disalin ke notebook; impor antar modul dibuang karena semuanya ada di satu berkas."""
    text = "\n\n".join(inspect.getsource(f).rstrip() for f in functions)
    return re.sub(r"(?m)^[ \t]*from src[.\w]* import .*\n", "", text)


def write_zip(target, folder, paths):
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(folder).as_posix())
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"ZIP rusak: {target.name}")



REFERENCES = [
    "Y. Shu, J. Zhang, Y. Wang, and Y. Wei, “Fruit Freshness Classification and Detection Based on the ResNet-101 Network and Non-Local Attention Mechanism,” Foods, vol. 14, art. 1987, 2025, doi: 10.3390/foods14111987.",
    "S. Demirel and O. Yildiz, “VisDist-Net: A New Lightweight Model for Fruit Freshness Classification,” Food Analytical Methods, vol. 18, no. 2, pp. 229–244, 2025, doi: 10.1007/s12161-024-02716-4.",
    "Y. A. Mokhtar and E. H. Seddik, “Real-time object detection and diagnosis of tomato quality using YOLO,” Robotics, Integration, Manufacturing and Control, vol. 2, no. 2, art. 1846, 2025, doi: 10.21622/RIMC.2025.02.2.1846.",
    "M. Mukhiddinov, A. Muminov, and J. Cho, “Improved Classification Approach for Fruits and Vegetables Freshness Based on Deep Learning,” Sensors, vol. 22, no. 21, art. 8192, 2022, doi: 10.3390/s22218192.",
    "A. Khan et al., “Tomato Maturity Recognition with Convolutional Transformers,” arXiv:2307.01530, 2023 (v2 2024, preprint).",
    "P. Ramos, R. Ramos, and N. Garcia, “Data Leakage in Visual Datasets,” arXiv:2508.17416, 2025 (preprint).",
    "J. Yosinski, J. Clune, Y. Bengio, and H. Lipson, “How transferable are features in deep neural networks?,” in Proc. NeurIPS, 2014, pp. 3320–3328.",
    "J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, “ImageNet: A Large-Scale Hierarchical Image Database,” in Proc. IEEE CVPR, 2009, pp. 248–255.",
    "M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, “MobileNetV2: Inverted Residuals and Linear Bottlenecks,” in Proc. IEEE CVPR, 2018, pp. 4510–4520.",
    "M. Tan and Q. V. Le, “EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks,” in Proc. ICML, PMLR 97, 2019, pp. 6105–6114.",
    "K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image Recognition,” in Proc. IEEE CVPR, 2016, pp. 770–778, doi: 10.1109/CVPR.2016.90.",
    "G. Huang, Z. Liu, L. van der Maaten, and K. Q. Weinberger, “Densely Connected Convolutional Networks,” in Proc. IEEE CVPR, 2017, pp. 4700–4708.",
    "Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell, and S. Xie, “A ConvNet for the 2020s,” in Proc. IEEE/CVF CVPR, 2022, pp. 11976–11986.",
    "C. Shorten and T. M. Khoshgoftaar, “A survey on Image Data Augmentation for Deep Learning,” Journal of Big Data, vol. 6, art. 60, 2019, doi: 10.1186/s40537-019-0197-0.",
    "R. Jin and Z. Ghahramani, “Learning with Multiple Labels,” in Advances in Neural Information Processing Systems 15 (NIPS), 2002.",
    "M. D. Zeiler and R. Fergus, “Visualizing and Understanding Convolutional Networks,” in Proc. ECCV, 2014, pp. 818–833.",
    "J. Zhang, S. A. Bargal, Z. Lin, J. Brandt, X. Shen, and S. Sclaroff, “Top-Down Neural Attention by Excitation Backprop,” International Journal of Computer Vision, vol. 126, pp. 1084–1102, 2018.",
    "C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On Calibration of Modern Neural Networks,” in Proc. ICML, PMLR 70, 2017, pp. 1321–1330.",
    "T. Khatun, A. Razzak, Md. S. Islam, and M. S. Uddin, “An extensive real-world in field tomato image dataset involving maturity classification and recognition of fresh and defect tomatoes,” Data in Brief, vol. 51, art. 109688, 2023. Dataset: Mendeley Data V1, doi: 10.17632/s42kpg8h37.1 (CC BY 4.0).",
    "P. Karkooti, “Unified Tomato Detection and Ripeness Dataset,” Hugging Face Datasets (ParsaVictor/tomato-ripeness-detection), 2026, gabungan enam dataset Roboflow Universe (CC BY 4.0).",
    "andrewmvd, “Tomato Detection,” Kaggle, foto rumah kaca dari Wang dkk., “SWMD-YOLO,” Agronomy, vol. 15, art. 1593, 2025 (CC0); dibaca lewat cermin Hugging Face Project-AgML.",
    "F. Chollet, Deep Learning with Python, 2nd ed. Shelter Island, NY: Manning Publications, 2021.",
    "D. P. Kingma and J. Ba, “Adam: A Method for Stochastic Optimization,” in Proc. ICLR, 2015.",
    "S. Ioffe and C. Szegedy, “Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate "
    "Shift,” in Proc. ICML, PMLR 37, 2015, pp. 448–456.",
    "N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, and R. Salakhutdinov, “Dropout: A Simple Way to Prevent "
    "Neural Networks from Overfitting,” Journal of Machine Learning Research, vol. 15, pp. 1929–1958, 2014.",
    "F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” Journal of Machine Learning Research, vol. 12, "
    "pp. 2825–2830, 2011.",
]
GITHUB_URL = "https://github.com/sellebeww/tomato-vision"
# satu sumber untuk sel No. 3b notebook dan potongan kode di laporan
BUILD_CNN = (
    "def build_cnn(augment, seed=42):\n"
    "    L = tf.keras.layers\n"
    "    inputs = L.Input((128, 128, 3), name='rgb_0_sampai_1')\n"
    "    x = inputs\n"
    "    if augment:   # hanya aktif saat training=True\n"
    "        x = tf.keras.Sequential([\n"
    "            L.RandomFlip('horizontal', seed=seed),\n"
    "            L.RandomRotation(0.06, fill_mode='reflect', seed=seed + 1),\n"
    "            L.RandomTranslation(0.07, 0.07, fill_mode='reflect', seed=seed + 2),\n"
    "            L.RandomZoom((-0.12, 0.08), seed=seed + 3),\n"
    "            L.RandomContrast(0.12, seed=seed + 4),\n"
    "            L.RandomBrightness(0.08, value_range=(0, 1), seed=seed + 5),\n"
    "        ], name='augmentasi')(x)\n"
    "    for i, filters in enumerate((32, 64, 128, 256)):\n"
    "        x = L.Conv2D(filters, 3, padding='same', name=f'blok{i + 1}_conv')(x)\n"
    "        x = L.BatchNormalization(momentum=0.9, name=f'blok{i + 1}_bn')(x)\n"
    "        x = L.Activation('relu', name=f'blok{i + 1}_relu')(x)\n"
    "        x = L.MaxPooling2D(name=f'blok{i + 1}_pool')(x)\n"
    "    x = L.GlobalAveragePooling2D()(x)\n"
    "    x = L.Dense(128, activation='relu')(x)\n"
    "    x = L.Dropout(0.5)(x)\n"
    "    outputs = L.Dense(3, activation='softmax', name='peluang_kelas')(x)\n"
    "    model = tf.keras.Model(inputs, outputs, name='cnn_dari_nol')\n"
    "    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),\n"
    "                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])\n"
    "    return model")
# sumber tempat kode dipelajari (instruksi UAS Lab no. 7)
CODE_SOURCES = [
    "F. Chollet, “Image classification from scratch,” Keras code examples, https://keras.io/examples/vision/"
    "image_classification_from_scratch/ (pola Conv2D–BatchNorm–ReLU–pooling, augmentasi sebagai lapisan model).",
    "F. Chollet, “Transfer learning & fine-tuning,” Keras developer guides, https://keras.io/guides/transfer_learning/ "
    "(backbone ImageNet beku dengan include_top=False).",
    "Dokumentasi scikit-learn: StratifiedGroupKFold, LogisticRegression, dan classification_report, "
    "https://scikit-learn.org/stable/ [26].",
    "Chollet (2021) [22], bab 8–9: CNN untuk citra kecil, augmentasi, dan dropout.",
]
RELATED = [
    ["[1]", "Shu dkk., Foods (2025)", "ResNet-101 dan Non-Local Attention", "Backbone besar yang dilatih ulang; kami memakai backbone beku agar cocok untuk 300 foto"],
    ["[2]", "Demirel & Yildiz, Food Anal. Methods (2025)", "Distilasi ke CNN ringan", "Contoh model ringan; kami memilih MobileNetV2 agar berjalan di browser"],
    ["[3]", "Mokhtar & Seddik, RIMC (2025)", "YOLO untuk kualitas tomat", "Tugasnya deteksi; kami mengklasifikasi satu buah per foto"],
    ["[4]", "Mukhiddinov dkk., Sensors (2022)", "YOLOv4 kesegaran buah dan sayur", "Perlunya variasi latar; dasar uji ke sumber foto lain"],
    ["[19]", "Khatun dkk., Data in Brief (2023)", "Dataset tomat lapangan: kematangan, segar, dan cacat",
     "Sumber foto pihak lain; labelnya tidak sama dengan tiga kelas kami, jadi dipetakan ke himpunan kelas"],
    ["[5]", "Khan dkk., arXiv (2023/2024)", "Convolutional transformer kematangan tomat", "Fokus kematangan, bukan kesegaran; label kematangan kami pakai hanya sebagai “sehat”"],
    ["[6]", "Ramos dkk., arXiv (2025)", "Audit kebocoran dataset visual", "Alasan membagi data per buah dan memeriksa model latar"],
]


# ------------------------------------------------------------------ nama
def model_label(name):
    if "+" in name:
        backbone, head = name.split("+")
        return f"{BACKBONES[backbone]} + {HEADS[head]}"
    return OTHER_NAMES.get(name, name)


def ci(pair):
    return f"{num(pair[0])} – {num(pair[1])}" if pair else "-"


# ------------------------------------------------------------------ fakta
def load_frame():
    frame = pd.read_csv(FRAME)
    frame["group_id"] = frame.session_id
    return frame


def demo_oof(frame, cross):
    """Prediksi out-of-fold resep model demo pada 300 foto sendiri (sama dengan lintas_sumber.own_cv, tetapi
    probabilitasnya disimpan). Hasilnya wajib sama dengan cv_macro_f1 yang tercatat."""
    from src.evaluate import group_bootstrap, metrics
    from src.lintas_sumber import PartialHead, assemble, load_sources
    from src.perbandingan_model import FOLDS, REPEATS, folds_for
    winner = cross["varian"][cross["pemenang"]]
    data = load_sources()
    own, labels = np.load(STUDY / "fitur.npz")["mobilenet_v2"], frame.label_idx.to_numpy()
    ext_x, ext_a, ext_w = assemble(own[:0], labels[:0], tuple(winner["sumber"]), data, winner["bobot"])
    per_repeat = []
    for repeat in range(REPEATS):
        fold, probs = folds_for(frame, repeat), np.zeros((len(labels), 3))
        for k in range(FOLDS):
            test = fold == k
            x = np.vstack([own[~test], ext_x])
            a = np.vstack([np.eye(3, dtype=bool)[labels[~test]], ext_a])
            w = np.concatenate([np.ones((~test).sum()), ext_w])
            probs[test] = PartialHead().fit(x, a, w).predict_proba(own[test])
        per_repeat.append(probs)
    scores = [metrics(labels, p) for p in per_repeat]
    macro = float(np.mean([s["macro_f1"] for s in scores]))
    if abs(macro - winner["cv_macro_f1"]) > 1e-9:
        raise ValueError(f"OOF model demo {macro} tidak sama dengan lintas_sumber.json {winner['cv_macro_f1']}")
    report = {c: {m: float(np.mean([s["report"][c][m] for s in scores])) for m in ("precision", "recall", "f1-score")}
              for c in CLASS_NAMES}
    return dict(macro_f1=macro, sd=winner["cv_sd_fold"], accuracy=float(np.mean([s["accuracy"] for s in scores])),
                loss=float(np.mean([s["loss"] for s in scores])),
                ece=float(np.mean([s["expected_calibration_error"] for s in scores])),
                confusion=np.sum([s["confusion_matrix"] for s in scores], 0).tolist(), report=report,
                ci=group_bootstrap(frame, np.mean(per_repeat, 0))["macro_f1_95_percent_interval"],
                repeats=REPEATS, folds=FOLDS)


def collect():
    comparison = load_json(STUDY / "perbandingan_model.json")
    cross = load_json(STUDY / "lintas_sumber.json")
    if "kembaran_khatun" not in cross:
        raise ValueError("Jalankan dulu: python -m src.lintas_sumber kembaran")
    frame = load_frame()
    for path in frame.filepath:
        if not resolve_path(path).is_file():
            raise ValueError(f"Foto dataset tidak ada: {path}")
    info = load_json(ROOT_DIR / "site/model_info.json")
    return dict(comparison=comparison, cross=cross, external=load_json(STUDY / "uji_eksternal.json"),
                focus=load_json(STUDY / "peta_fokus.json"), site=load_json(SITE), run=load_json(RELEASE / "run.json"),
                model_info=next(m for m in info["models"] if m["id"] == info["default"]), frame=frame,
                demo=demo_oof(frame, cross), similarity=condition_similarity(frame))


# ------------------------------------------------------------------ dataset
def export_dataset(facts, folder):
    rows = []
    for row in facts["frame"].itertuples():
        source = resolve_path(row.filepath)
        relative = f"images/{row.label}/{source.name}"
        target = folder / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != row.sha256:
            raise ValueError(f"Hash foto berubah: {row.filepath}")
        rows.append(dict(file=relative, label=row.label, fruit_id=row.group_id, sha256=row.sha256,
                         status_asal="historical_owner_attested"))
    labels = pd.DataFrame(rows)   # urutan studi dipertahankan; fold dibentuk dari ID buah yang sama
    labels.to_csv(folder / "labels.csv", index=False)
    external = folder / "eksternal"
    external.mkdir()
    shutil.copyfile(EXTERNAL / "khatun_2023/manifest.csv", external / "khatun_manifest.csv")
    for name in ("khatun_2023", "parsavictor_unified", "deteksi_cc0"):
        shutil.copyfile(EXTERNAL / name / "README_sumber.md", external / f"README_{name}.md")
    n, ext = facts["cross"]["n_latih"], facts["external"]
    with (external / "sumber.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "lisensi", "tautan", "dipakai_untuk", "n_latih", "n_uji"])
        writer.writerow(["Unified Tomato Detection and Ripeness Dataset (Karkooti 2026)", "CC BY 4.0",
                         "https://huggingface.co/datasets/ParsaVictor/tomato-ripeness-detection",
                         "latih + uji crop busuk", n["pv"], ext["n_gambar"]])
        writer.writerow(["Khatun dkk. 2023, kualitas (Fresh/Rotten)", "CC BY 4.0", "https://doi.org/10.17632/s42kpg8h37.1",
                         "latih + uji foto meja", n["kq"], ext["khatun"]["kualitas"]["n"]])
        writer.writerow(["Khatun dkk. 2023, kematangan (Immature/Mature)", "CC BY 4.0",
                         "https://doi.org/10.17632/s42kpg8h37.1", "latih + uji tomat kebun sehat", n["km"],
                         ext["khatun"]["kematangan"]["n"]])
        writer.writerow(["Tomato Detection (Kaggle andrewmvd; Wang dkk. 2025)", "CC0",
                         "https://www.kaggle.com/datasets/andrewmvd/tomato-detection", "hanya uji peta fokus", 0,
                         facts["focus"]["n_gambar"]])
    (folder / "README.md").write_text(
        "# Dataset Tomato Vision\n\n"
        f"`images/`: {len(labels)} foto dari {labels.fruit_id.nunique()} buah, tiga kondisi per buah "
        f"({', '.join(CLASS_NAMES)}). `labels.csv`: berkas, label, ID buah, SHA-256, status asal.\n\n"
        "Status asal: menurut pemilik, foto sumber diambil dengan iPhone lalu diolah dengan AI. Berkas kamera dan rincian "
        "pengolahan belum tersedia, jadi foto ini **belum terverifikasi sebagai data primer**.\n\n"
        "`eksternal/`: daftar dataset publik yang ikut melatih dan menguji model (lisensi, tautan, jumlah) serta manifest "
        "SHA-256 foto Khatun dkk. Gambar eksternal tidak disertakan karena ukurannya (sekitar 1 GB); unduh dari tautannya. "
        "Gambar eksternal bukan foto tim.\n\nFold validasi silang dibentuk per buah di notebook (`folds_for`).\n",
        encoding="utf-8")
    return labels


# ------------------------------------------------------------------ gambar
def figures(facts, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageOps
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 8})
    fonts = Path("/Applications/Microsoft Word.app/Contents/Resources/DFonts")
    if (fonts / "Calibri.ttf").is_file():
        from matplotlib import font_manager
        for name in ("Calibri.ttf", "Calibrib.ttf"):
            font_manager.fontManager.addfont(str(fonts / name))
        plt.rcParams["font.family"] = "Calibri"
    results, demo = facts["comparison"]["results"], facts["demo"]

    rows = list(results.items())
    names = [model_label(n) for n, _ in rows] + [DEMO_NAME]
    scores = [r["macro_f1"] for _, r in rows] + [demo["macro_f1"]]
    bounds = [r["macro_f1_ci95_group_bootstrap"] or [r["macro_f1"]] * 2 for _, r in rows] + [demo["ci"]]
    lows = [s - b[0] for s, b in zip(scores, bounds)]
    highs = [b[1] - s for s, b in zip(scores, bounds)]
    colors = [FAMILY_COLORS[r["family"]] for _, r in rows] + ["#" + TOMATO]
    order = np.argsort(scores)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.barh([names[i] for i in order], [scores[i] for i in order],
            xerr=[[lows[i] for i in order], [highs[i] for i in order]], capsize=1.5,
            color=[colors[i] for i in order], error_kw={"lw": .6})
    for y, i in enumerate(order):
        ax.text(scores[i] + highs[i] + .01, y, num(scores[i]), va="center", fontsize=6.5)
    ax.set_xlim(0, 1)
    ax.tick_params(labelsize=6.5)
    ax.set_xlabel("Macro-F1 validasi silang per buah (selang 95% bootstrap per buah)")
    from matplotlib.patches import Patch
    keys = [Patch(color=color, label=FAMILIES[family]) for family, color in FAMILY_COLORS.items()]
    ax.legend(handles=[*keys, Patch(color="#" + TOMATO, label="model demo")], fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(output / "perbandingan.png", dpi=220)
    plt.close(fig)

    tests = facts["site"]["lintas_sumber"]
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    width = .26
    for j, (key, label, color) in enumerate([("hanya_foto_sendiri", "hanya 300 foto sendiri", "#B7C2BB"),
                                             ("sumber_baru", "sumber baru (dilatih tanpa sumber itu)", "#E9A32B"),
                                             ("model_akhir", "model demo (semua sumber)", "#" + TOMATO)]):
        values = [t[key] for t in tests]
        ax.bar(np.arange(len(tests)) + (j - 1) * width, values, width, label=label, color=color)
        for i, v in enumerate(values):
            ax.text(i + (j - 1) * width, v + .015, f"{v * 100:.0f}", ha="center", fontsize=6.5)
    ax.set_xticks(range(len(tests)), [f"{t['uji']}\n(n={t['n']})" for t in tests], fontsize=6.5)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("skor (%)")
    ax.set_yticks([0, .25, .5, .75, 1], ["0", "25", "50", "75", "100"])
    ax.legend(fontsize=6.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.14))
    fig.tight_layout()
    fig.savefig(output / "lintas_sumber.png", dpi=220)
    plt.close(fig)

    matrix = np.array(demo["confusion"])
    ticks = [class_name(c) for c in CLASS_NAMES]
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ax.imshow(matrix, cmap="Greens", vmin=0)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, int(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    ax.set_xticks(range(3), ticks)
    ax.set_yticks(range(3), ticks)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Label")
    ax.set_title(f"Jumlah {demo['repeats']} pengacakan ({matrix.sum()} prediksi)", fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "confusion.png", dpi=220)
    plt.close(fig)

    steps = ["300 foto sendiri\n100 buah × 3", "Cek hash, label,\nkemiripan", "Fold per buah\n5 lipatan × 3",
             "21 model:\nklasik, CNN, TL", "Aturan pilih\n(tertulis awal)", "+ 3 dataset publik\nlabel himpunan",
             "Uji lintas sumber\n& sumber baru", "Peta fokus\n895 foto CC0", "Kalibrasi &\nperlu tinjauan",
             "Demo web\n(browser)"]
    fig, ax = plt.subplots(figsize=(6.4, 2.3))
    ax.axis("off")
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 2)
    for i, step in enumerate(steps):
        x, y = i % 5 + .5, 1.5 - i // 5
        ax.add_patch(plt.Rectangle((x - .43, y - .36), .86, .72, fc="#" + (TOMATO if i in (4, 6) else NAVY), ec="none"))
        ax.text(x, y + .2, str(i + 1), ha="center", va="center", fontsize=8, color="#" + YELLOW, weight="bold")
        ax.text(x, y - .09, step, ha="center", va="center", fontsize=6.2, color="white")
        if i % 5 < 4:
            ax.annotate("", xy=(x + .57, y), xytext=(x + .43, y), arrowprops=dict(arrowstyle="->", lw=.9))
    fig.tight_layout(pad=.2)
    fig.savefig(output / "kerangka.png", dpi=260)
    plt.close(fig)

    frame = facts["frame"]
    fig, axes = plt.subplots(3, 5, figsize=(6.4, 4.0))
    for c, group in enumerate(sorted(frame.group_id.unique())[::20][:5]):
        for r, label in enumerate(CLASS_NAMES):
            path = frame[(frame.group_id == group) & (frame.label == label)].filepath.iloc[0]
            axes[r, c].imshow(ImageOps.fit(Image.open(resolve_path(path)).convert("RGB"), (300, 300)))
            axes[r, c].set_xticks([]), axes[r, c].set_yticks([])
            if c == 0:
                axes[r, c].set_ylabel(class_name(label), fontsize=8)
            if r == 0:
                axes[r, c].set_title(group.split(":")[-1], fontsize=7)
    fig.tight_layout(pad=.3)
    fig.savefig(output / "contoh.png", dpi=200)
    plt.close(fig)


def focus_examples(facts, output):
    """Peta fokus (occlusion 5x5) model demo pada satu buah dalam tiga kondisi, sama dengan tombol di situs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import tensorflow as tf
    from src.peta_fokus import focus_drops
    from src.preprocessing import load_image
    frame = facts["frame"]
    group = sorted(frame.group_id.unique())[40]
    paths = [frame[(frame.group_id == group) & (frame.label == c)].filepath.iloc[0] for c in CLASS_NAMES]
    tensors = np.stack([load_image(p, 224) for p in paths])
    model = tf.keras.models.load_model(RELEASE / "model.keras", compile=False)
    drops, targets, bases = focus_drops(model, tensors, facts["run"]["temperature"])
    cell = int(np.ceil(224 / drops.shape[1]))
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.5))
    for ax, image, drop, target, base, label in zip(axes, tensors, drops, targets, bases, CLASS_NAMES):
        ax.imshow(image)
        ax.imshow(np.kron(np.clip(drop, 0, None), np.ones((cell, cell)))[:224, :224], cmap="inferno", alpha=.45)
        ax.set_title(f"label {class_name(label)}\nprediksi {class_name(CLASS_NAMES[target])} ({pct(base)})", fontsize=7)
        ax.axis("off")
    for i, (image, drop) in enumerate(zip(tensors, drops)):
        heat = np.kron(np.clip(drop, 0, None), np.ones((cell, cell)))[:224, :224]
        heat = plt.get_cmap("inferno")(heat / max(float(heat.max()), 1e-9))[..., :3]
        blend = np.clip(image / (255 if image.max() > 1 else 1) * .55 + heat * .45, 0, 1)
        plt.imsave(output / f"fokus_{i}.png", blend[28:196])
    fig.tight_layout(pad=.3)
    fig.savefig(output / "peta_fokus.png", dpi=220, bbox_inches="tight", pad_inches=.05)
    plt.close(fig)
    return [dict(label=label, prediksi=CLASS_NAMES[t], peluang=float(b), path=str(resolve_path(p)))
            for label, t, b, p in zip(CLASS_NAMES, targets, bases, paths)]


# ------------------------------------------------------------------ notebook
def build_notebook(facts, dataset_zip, target):
    """Notebook yang berdiri sendiri (hanya butuh ZIP dataset dan internet sekali untuk bobot ImageNet)."""
    import nbformat
    from nbclient import NotebookClient
    from src import baselines, evaluate, perbandingan_model, preprocessing, quality

    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    results = facts["comparison"]["results"]
    recorded = [{"model": model_label(n), "keluarga": FAMILIES[r["family"]], "macro_f1": round(r["macro_f1"], 4),
                 "sd_fold": round(r["macro_f1_sd_fold"], 4), "akurasi": round(r["accuracy"], 4),
                 "log_loss": round(r["log_loss"], 4), "pengacakan": r["n_repeats"]}
                for n, r in sorted(results.items(), key=lambda kv: -kv[1]["macro_f1"])]
    recorded.insert(0, {"model": DEMO_NAME, "keluarga": "transfer learning + data eksternal",
                        "macro_f1": round(facts["demo"]["macro_f1"], 4), "sd_fold": round(facts["demo"]["sd"], 4),
                        "akurasi": round(facts["demo"]["accuracy"], 4), "log_loss": round(facts["demo"]["loss"], 4),
                        "pengacakan": facts["demo"]["repeats"]})
    cross_rows = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()}
                  for t in facts["site"]["lintas_sumber"]]
    wrapped = lambda value: pformat(value, width=110, compact=True, sort_dicts=False)
    keep = {n: round(results[n]["macro_f1"], 4) for n in ("mayoritas", "latar_saja", "random_forest",
                                                           "regresi_logistik", "mobilenet_v2+regresi_logistik")}
    requirements = (ROOT_DIR / "requirements.txt").read_text(encoding="utf-8").strip()

    cells = [
        md("# Tomato Vision: perbandingan model klasifikasi kesegaran tomat\n\n"
           "**Status data.** Menurut pemilik, 300 foto sumber diambil dengan iPhone lalu diolah dengan AI. Berkas kamera "
           "belum tersedia, jadi skor di sini adalah bukti eksperimen, bukan hasil pada data primer terverifikasi.\n\n"
           f"Letakkan `{dataset_zip.name}` di folder yang sama dengan notebook ini, lalu jalankan semua sel. Bobot "
           "ImageNet MobileNetV2 diunduh sekali (sekitar 9 MB). CPU cukup.\n\n"
           f"Dependensi:\n```\n{requirements}\n```"),
        code("import hashlib, io, json, zipfile\nfrom pathlib import Path\n\nimport matplotlib.pyplot as plt\n"
             "import numpy as np\nimport pandas as pd\nimport tensorflow as tf\n"
             "from PIL import Image, ImageCms, ImageFilter, ImageOps\n"
             "from sklearn.ensemble import RandomForestClassifier\nfrom sklearn.linear_model import LogisticRegression\n"
             "from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss\n"
             "from sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\n\n"
             f"DATASET_ZIP = Path({json.dumps(dataset_zip.name)})\n"
             "with zipfile.ZipFile(DATASET_ZIP) as archive:\n    archive.extractall('.')\nDATA = Path('dataset')\n"
             f"CLASS_NAMES = {CLASS_NAMES}\nIMAGE_SIZE = (128, 128)\nImage.MAX_IMAGE_PIXELS = 25_000_000\n"
             "resolve_path = Path\ntf.keras.utils.set_random_seed(42)"),
        md("## No. 1: Dataset dan EDA\n\nHash setiap foto dicek terhadap `labels.csv`. Setiap buah punya tiga foto "
           "(satu per kondisi), dan ketiganya selalu berada di fold yang sama."),
        code("data = pd.read_csv(DATA / 'labels.csv')\n"
             "for row in data.itertuples():\n"
             "    assert hashlib.sha256((DATA / row.file).read_bytes()).hexdigest() == row.sha256, row.file\n"
             "data['label_idx'] = data.label.map(CLASS_NAMES.index)\ndata['group_id'] = data.fruit_id\n"
             "print(len(data), 'foto,', data.fruit_id.nunique(), 'buah')\n"
             "display(data.label.value_counts().rename('foto'))\n"
             "display(pd.read_csv(DATA / 'eksternal' / 'sumber.csv'))"),
        code(source_of(preprocessing.upright_srgb, preprocessing.load_image)),
        code("fig, axes = plt.subplots(3, 5, figsize=(11, 7))\n"
             "for row, label in zip(axes, CLASS_NAMES):\n"
             "    for ax, item in zip(row, data[data.label == label].iloc[::20].itertuples()):\n"
             "        ax.imshow(load_image(DATA / item.file)); ax.set_title(f'{label} {item.fruit_id}', fontsize=8)\n"
             "    for ax in row: ax.axis('off')\nplt.tight_layout(); plt.show()"),
        code(f"SHARPNESS_MIN = {quality.SHARPNESS_MIN}\nTOMATO_COLOR_MIN = {quality.TOMATO_COLOR_MIN}\n"
             "PAD_VALUE = np.float32(127 / 255)\n\n"
             + source_of(quality.content_sharpness, quality.tomato_color_fraction, quality.assess_quality)),
        code("small = np.stack([np.rint(load_image(DATA / f, 128) * 255).astype(np.uint8) for f in data.file])\n"
             "measured = pd.DataFrame([assess_quality(x.astype(np.float32) / 255) for x in small])\n"
             "measured['label'] = data.label.to_numpy()\n"
             "columns = ['brightness', 'contrast', 'edge_variance', 'tomato_color_fraction']\n"
             "quality_table = measured.groupby('label')[columns].mean().reindex(CLASS_NAMES)\ndisplay(quality_table)\n"
             "measured.boxplot(column=columns[:3], by='label', figsize=(11, 3.5), layout=(1, 3)); plt.show()"),
        md("## No. 2: Preprocessing dan fitur\n\nFoto di-letterbox ke 224 px (padding abu-abu) untuk backbone, atau 128 px "
           "untuk fitur warna dan tepi model klasik. MobileNetV2 memakai skala piksel [-1, 1]. Backbone **beku**: "
           "tidak ada bobot ImageNet yang diubah, hanya kepala klasifikasi yang dilatih."),
        code("PADDING = 127\nBORDER = 0.12\n\n" + source_of(baselines.color_features, perbandingan_model.gradient_features)),
        code("big = np.stack([load_image(DATA / f, 224) for f in data.file]) * 255\n"
             "backbone = tf.keras.applications.MobileNetV2(include_top=False, pooling='avg', weights='imagenet',\n"
             "                                             input_shape=(224, 224, 3))\n"
             "def embed(images):\n"
             "    return np.concatenate([backbone.predict(images[i:i + 32] / 127.5 - 1, verbose=0)\n"
             "                           for i in range(0, len(images), 32)])\n"
             "features = {'warna': np.hstack([color_features(small), gradient_features(small)]), 'mobilenet_v2': embed(big)}\n"
             "{k: v.shape for k, v in features.items()}"),
        md("## No. 3: Model\n\nKepala klasifikasi di atas fitur beku adalah regresi logistik (C=0,05). Pembanding: "
           "Random Forest dan regresi logistik pada fitur warna, model yang hanya melihat tepi foto, dan tebakan kelas "
           "terbanyak. Hiperparameter ditulis sebelum dijalankan; tidak ada tuning pada CV."),
        code("MODELS = {\n"
             "    'random_forest': ('warna', lambda: RandomForestClassifier(300, random_state=0, n_jobs=2)),\n"
             "    'regresi_logistik': ('warna', lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000))),\n"
             "    'mobilenet_v2+regresi_logistik': ('mobilenet_v2', lambda: make_pipeline(StandardScaler(),\n"
             "                                                                        LogisticRegression(C=0.05, max_iter=3000))),\n"
             "}\nprint('Backbone:', f'{backbone.count_params():,}', 'parameter beku; kepala:',\n"
             "      features['mobilenet_v2'].shape[1] * 3 + 3, 'parameter dilatih')"),
        md("## No. 3b: Desain CNN dari nol\n\n"
           "Input 128×128×3 (piksel 0–1); label berupa bilangan bulat 0 = segar, 1 = tidak segar, 2 = busuk. "
           "Empat blok **Conv2D 3×3 → BatchNormalization → ReLU → MaxPooling** dengan filter 32, 64, 128, 256: "
           "kernel 3×3 menangkap tekstur kecil (keriput, bintik jamur), jumlah filter digandakan saat resolusi "
           "dipotong setengah, BatchNormalization menstabilkan training, dan ReLU menghindari gradien yang hilang. "
           "**GlobalAveragePooling** mengganti Flatten agar parameter tetap sedikit (300 foto mudah overfit). "
           "**Dense 128 ReLU + Dropout 0,5** lalu **Dense 3 softmax** memberi peluang tiga kelas yang saling "
           "eksklusif. Loss **sparse categorical cross-entropy** (label bilangan bulat), optimizer **Adam** "
           "(learning rate 0,001), batch 16, maksimal 40 epoch. Augmentasi ditaruh sebagai lapisan model, jadi hanya "
           "aktif saat training."),
        code(BUILD_CNN + "\n\nbuild_cnn(augment=True).summary()"),
        md("## No. 4: Training dan validasi silang per buah\n\n5 lipatan × 3 pengacakan. Satu buah (tiga fotonya) selalu "
           "berada di satu fold. Hasil notebook dibandingkan dengan tabel studi lengkap."),
        code("FOLDS = 5\n\n" + source_of(evaluate.metrics, evaluate.group_bootstrap, perbandingan_model.folds_for,
                                         perbandingan_model.oof_probabilities, perbandingan_model.majority_probs)),
        code("labels = data.label_idx.to_numpy()\nfolds = [folds_for(data, r) for r in range(3)]\n"
             "border = color_features(small, 'border')\n"
             "oof = {'mayoritas': [majority_probs(labels, f) for f in folds],\n"
             "       'latar_saja': [oof_probabilities(border, labels, f, MODELS['regresi_logistik'][1]) for f in folds]}\n"
             "for name, (feature, factory) in MODELS.items():\n"
             "    oof[name] = [oof_probabilities(features[feature], labels, f, factory) for f in folds]\n"
             "notebook_scores = {n: float(np.mean([metrics(labels, p)['macro_f1'] for p in ps])) for n, ps in oof.items()}\n"
             f"study_scores = {wrapped(keep)}\n"
             "display(pd.DataFrame({'notebook ini': notebook_scores, 'studi': study_scores}).round(4))\n"
             "assert all(abs(notebook_scores[n] - study_scores[n]) < 0.02 for n in study_scores), 'hasil berbeda dari studi'"),
        code(f"study_table = pd.DataFrame({wrapped(recorded)})\ndisplay(study_table)"),
        md("## No. 4b: Training CNN dan optimasi (sebelum vs sesudah)\n\n"
           "Dua CNN dengan arsitektur yang sama dilatih pada fold pertama (240 foto latih dari 80 buah, 60 foto "
           "validasi dari 20 buah lain). Satu-satunya beda adalah augmentasi: **sebelum** tanpa augmentasi, "
           "**sesudah** dengan augmentasi. Keduanya memakai momentum BatchNormalization 0,9, dropout 0,5, **early "
           "stopping** (patience 10, bobot terbaik dikembalikan), dan learning rate dibagi dua bila val_loss tidak "
           "turun 3 epoch. Ini ilustrasi satu fold; angka validasi silang lengkap ada di tabel optimasi laporan. "
           "Catatan: early stopping memakai fold validasi yang sama dengan penilaian, jadi skor CNN sedikit optimistis."),
        code("fold = folds[0]\ntrain, val = fold != 0, fold == 0\nx_cnn = small.astype('float32') / 255\n"
             "histories, cnn_scores = {}, {}\n"
             "for name, augment in [('sebelum (tanpa augmentasi)', False), ('sesudah (augmentasi)', True)]:\n"
             "    tf.keras.utils.set_random_seed(42)\n"
             "    model = build_cnn(augment)\n"
             "    callbacks = [tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),\n"
             "                 tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)]\n"
             "    history = model.fit(x_cnn[train], labels[train], validation_data=(x_cnn[val], labels[val]),\n"
             "                        epochs=40, batch_size=16, shuffle=True, callbacks=callbacks, verbose=0)\n"
             "    histories[name] = {k: [float(v) for v in vs] for k, vs in history.history.items()}\n"
             "    score_cnn = metrics(labels[val], model.predict(x_cnn[val], verbose=0))\n"
             "    cnn_scores[name] = {'epoch_dijalankan': len(history.history['loss']),\n"
             "                        'epoch_terbaik': int(np.argmin(history.history['val_loss'])) + 1,\n"
             "                        'macro_f1': score_cnn['macro_f1'], 'akurasi': score_cnn['accuracy'],\n"
             "                        'log_loss': score_cnn['loss'],\n"
             "                        'val_loss_epoch_terakhir': history.history['val_loss'][-1],\n"
             "                        'val_loss_terbaik': min(history.history['val_loss'])}\n"
             "display(pd.DataFrame(cnn_scores).T.round(3))"),
        code("fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))\n"
             "for name, h in histories.items():\n"
             "    for ax, key in zip(axes, ['loss', 'accuracy']):\n"
             "        line, = ax.plot(range(1, len(h[key]) + 1), h[key], label=f'{name}: latih')\n"
             "        ax.plot(range(1, len(h[key]) + 1), h['val_' + key], '--', color=line.get_color(),\n"
             "                label=f'{name}: validasi')\n"
             "axes[0].set_title('Loss (sparse categorical cross-entropy)'); axes[1].set_title('Akurasi')\n"
             "for ax in axes:\n    ax.set_xlabel('epoch'); ax.grid(alpha=.3)\n"
             "axes[1].legend(fontsize=7)\nplt.tight_layout(); plt.savefig('kurva_cnn.png', dpi=200); plt.show()"),
        md("## No. 5: Evaluasi model transfer learning\n\nConfusion matrix dan laporan per kelas dari prediksi "
           "out-of-fold pengacakan pertama; selang macro-F1 dari bootstrap per buah."),
        code("probs = oof['mobilenet_v2+regresi_logistik'][0]\nscore = metrics(labels, probs)\n"
             "display(pd.DataFrame(score['report']).T.round(3))\n"
             "display(pd.DataFrame(score['confusion_matrix'], index=CLASS_NAMES, columns=CLASS_NAMES))\n"
             "boot = group_bootstrap(data, np.mean(oof['mobilenet_v2+regresi_logistik'], 0))\n"
             "print('macro-F1', round(score['macro_f1'], 3), 'selang 95% bootstrap per buah',\n"
             "      np.round(boot['macro_f1_95_percent_interval'], 3))\n"
             "print('ECE', round(score['expected_calibration_error'], 3))"),
        md("## No. 6: Uji gangguan\n\nFoto uji tiap fold digelapkan (×0,8), diterangkan (×1,2), atau diburamkan "
           "(Gaussian r=1). Kepala dilatih pada foto bersih fold latih, lalu dinilai pada foto uji yang diganggu."),
        code("blurred = np.stack([np.asarray(Image.fromarray(np.rint(x).astype('uint8')).filter(ImageFilter.GaussianBlur(1)),\n"
             "                               np.float32) for x in big])\n"
             "scenarios = {'lebih gelap': np.clip(big * .8, 0, 255), 'lebih terang': np.clip(big * 1.2, 0, 255),\n"
             "             'buram': blurred}\n"
             "factory = MODELS['mobilenet_v2+regresi_logistik'][1]\n"
             "robust = {'tanpa gangguan': notebook_scores['mobilenet_v2+regresi_logistik']}\n"
             "for name, images in scenarios.items():\n"
             "    shifted, scores = embed(images), []\n"
             "    for fold in folds:\n"
             "        p = np.zeros((len(labels), 3))\n"
             "        for k in range(FOLDS):\n"
             "            test = fold == k\n"
             "            model = factory().fit(features['mobilenet_v2'][~test], labels[~test])\n"
             "            p[np.ix_(test, model.classes_)] = model.predict_proba(shifted[test])\n"
             "        scores.append(metrics(labels, p)['macro_f1'])\n"
             "    robust[name] = float(np.mean(scores))\n"
             "display(pd.Series(robust, name='macro-F1').round(3))"),
        md("## No. 7: Sumber foto lain, peta fokus, dan model akhir\n\nGambar eksternal tidak ada di ZIP (sekitar 1 GB); "
           "angka di bawah dicatat dari studi lengkap (`src/lintas_sumber.py`, `src/uji_eksternal.py`). Model demo memakai "
           "300 foto ini ditambah 3.104 gambar publik berlabel himpunan (bobot 0,3, EM). Sel terakhir melatih kepala "
           "pada 300 foto saja."),
        code(f"display(pd.DataFrame({wrapped(cross_rows)}))\n"
             f"print('Peta fokus pada {facts['focus']['n_gambar']} foto rumah kaca: sel terpenting di dalam tomat pada',\n"
             f"      {round(facts['focus']['hit_rate'], 3)}, 'foto; tebakan acak', {round(facts['focus']['peluang_acak'], 3)})"),
        code("final = factory().fit(features['mobilenet_v2'], labels)\n"
             "Path('hasil_notebook.json').write_text(json.dumps({'cv': notebook_scores, 'gangguan': robust, 'cnn': cnn_scores,\n"
             "    'kualitas': quality_table.to_dict('index'), 'per_kelas': {c: score['report'][c] for c in CLASS_NAMES}}, indent=1))\n"
             "print('kepala akhir dilatih pada', len(labels), 'foto; kelas:', [CLASS_NAMES[c] for c in final.classes_])"),
    ]
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    with tempfile.TemporaryDirectory() as folder:   # folder kosong: bukti notebook tidak bergantung pada kode proyek
        shutil.copyfile(dataset_zip, Path(folder) / dataset_zip.name)
        NotebookClient(notebook, timeout=3600, kernel_name="python3", resources={"metadata": {"path": folder}}).execute()
        results = json.loads((Path(folder) / "hasil_notebook.json").read_text())
        shutil.copyfile(Path(folder) / "kurva_cnn.png", target.parent / "gambar" / "kurva_cnn.png")
    nbformat.write(notebook, target)
    return results


# ------------------------------------------------------------------ narasi
def short_facts(facts, notebook):
    results, demo, cross, site = facts["comparison"]["results"], facts["demo"], facts["cross"], facts["site"]
    selection = facts["comparison"]["selection"]
    robust = notebook["gangguan"]
    worst = min((k for k in robust if k != "tanpa gangguan"), key=robust.get)
    return dict(
        n_models=len([r for r in results.values() if r["family"] != "acuan"]),
        top=results[selection["highest_macro_f1"]], top_name=model_label(selection["highest_macro_f1"]),
        chosen=results[selection["model"]], tie=len(selection["tied_within_one_sd"]),
        cnn_aug=results["cnn_baseline_augmented"], cnn_plain=results["cnn_baseline"], cnn_reg=results["cnn_regularized"],
        cnn_bn=facts["comparison"]["ablasi"]["cnn_baseline_bn09"],
        classic=max((r for r in results.values() if r["family"] == "klasik"), key=lambda r: r["macro_f1"]),
        background=results["latar_saja"], majority=results["mayoritas"],
        tests={t["uji"]: t for t in site["lintas_sumber"]}, twins=cross["kembaran_khatun"]["ambang"],
        robust=robust, worst=worst, drop=robust["tanpa gangguan"] - robust[worst],
        own=cross["varian"]["sendiri"], winner=cross["varian"][cross["pemenang"]], loo=cross["tanpa_satu_sumber"],
        demo=demo, review=facts["run"]["review_threshold"], temperature=facts["run"]["temperature"],
        focus=facts["focus"], n_external=site["n_eksternal"], similarity=facts["similarity"])


def limitations(s):
    return [
        "asal 300 foto sendiri belum terverifikasi (berkas kamera tidak ada), jadi skor adalah bukti eksperimen",
        f"tiga foto satu buah sangat mirip (median {pct(s['similarity']['within'])} piksel nyaris sama), sehingga model "
        "bisa menangkap jejak pengolahan gambar, bukan pembusukan",
        "hanya 100 buah dan tidak ada uji terkunci yang bersih; selisih di bawah satu simpangan baku bukan bukti peringkat",
        "kelas tidak segar hanya punya contoh pasti dari foto sendiri; label dataset publik dipetakan sebagai asumsi",
        "dataset Khatun tidak punya ID buah, jadi blok 12 foto dipakai sebagai kelompok (uji kembaran menunjukkan efeknya kecil)",
        "early stopping CNN memakai fold validasi yang juga dipakai untuk menilai, sehingga skor CNN sedikit optimistis",
        "label belum diperiksa penilai kedua dan model belum siap produksi",
    ]


def dots(text):
    """Pemisah ribuan gaya Indonesia untuk angka yang ditulis dengan format {:,}."""
    return text.replace(",", ".")


def sections(facts, identity, figure, notebook, focus):
    s = short_facts(facts, notebook)
    gain, sd = s["cnn_aug"]["macro_f1"] - s["cnn_bn"]["macro_f1"], s["cnn_aug"]["macro_f1_sd_fold"]
    s["aug_note"] = (f"{'+' if gain >= 0 else '−'}{num(abs(gain))}, " +
                     ("di bawah satu simpangan baku" if abs(gain) < sd else "lebih dari satu simpangan baku"))
    nb = file_names(identity)["notebook"]
    demo, tests = s["demo"], s["tests"]
    table = tests["Foto meja dari pihak lain"]
    kebun, roboflow = tests["Tomat kebun yang sehat"], tests["Crop tomat busuk dari Roboflow"]
    background = [
        "Orang menilai kesegaran tomat dengan melihat kulitnya, baik di pasar maupun di dapur. Cara ini cepat, tetapi "
        "hasilnya bisa berbeda antar penilai. Keriput, lesi pembusukan, dan jamur terlihat di permukaan buah, sehingga "
        "model visi komputer berpeluang mempelajarinya dari foto.",
        "Versi awal proyek ini hanya menguji satu keluarga model, yaitu CNN yang dilatih dari nol. Pada proyek akhir ini "
        "kami mencari keluarga model yang paling baik untuk membedakan tomat segar, tidak segar, dan busuk. Datanya 300 "
        "foto dari 100 buah, masing-masing dalam tiga kondisi, dan semua foto dari satu buah selalu masuk fold yang sama. "
        "Kami juga memeriksa apakah hasilnya bertahan pada foto tomat dari sumber lain.",
        f"Ada {s['n_models']} model dari tiga keluarga yang kami bandingkan: model klasik pada fitur warna dan tepi, CNN "
        "dengan bobot awal acak, dan transfer learning dengan backbone ImageNet beku. Model yang terpilih adalah "
        "MobileNetV2, yang skornya seri dengan model tertinggi. Data latihnya kemudian kami tambah dengan "
        + dots(f"{s['n_external']:,}") + " gambar dari tiga dataset publik berlisensi CC BY 4.0. Label gambar tambahan itu "
        "dilatih sebagai himpunan kelas, lalu model diuji pada foto dari sumber lain yang tidak ikut dilatih.",
        f"Transfer learning mendapat hasil terbaik dengan macro-F1 sampai {num(s['top']['macro_f1'])}. CNN dari nol paling "
        f"tinggi {num(s['cnn_aug']['macro_f1'])}, sedangkan model klasik {num(s['classic']['macro_f1'])}. Model demo "
        f"(MobileNetV2 + data eksternal, macro-F1 {num(demo['macro_f1'])}) berjalan langsung di browser. Yang dinilai model "
        "hanya kondisi permukaan buah; hasilnya tidak bisa dipakai untuk menyimpulkan keamanan pangan.",
    ]
    words = len(" ".join(background).split())
    if not 100 <= words <= 500:
        raise ValueError(f"Background {words} kata, di luar 100-500")
    quality = notebook["kualitas"]
    quality_rows = [[class_name(c), num(quality[c]["brightness"]), num(quality[c]["contrast"]),
                     f"{quality[c]['edge_variance']:.5f}".replace(".", ","), pct(quality[c]["tomato_color_fraction"])]
                    for c in CLASS_NAMES]
    n_train, ext = facts["cross"]["n_latih"], facts["external"]
    sources = [["Foto sendiri (100 buah)", "milik tim (asal belum terverifikasi)", "300 (semua, CV per buah)", "-"],
               ["Crop Roboflow, ParsaVictor [20]", "CC BY 4.0", dots(f"{n_train['pv']:,}"), dots(f"{ext['n_gambar']:,}")],
               ["Foto meja Fresh/Rotten, Khatun dkk. [19]", "CC BY 4.0", dots(f"{n_train['kq']:,}"),
                str(ext["khatun"]["kualitas"]["n"])],
               ["Tomat kebun Immature/Mature, Khatun dkk. [19]", "CC BY 4.0", str(n_train["km"]),
                str(ext["khatun"]["kematangan"]["n"])],
               ["Tomat rumah kaca berkotak [21]", "CC0", "0", f"{facts['focus']['n_gambar']} (hanya peta fokus)"]]
    label_rows = [["Roboflow", "raw, half_ripe, ripe", "{segar}"], ["Roboflow", "rotten", "{busuk}"],
                  ["Khatun kualitas", "Fresh", "{segar}"], ["Khatun kualitas", "Rotten", "{tidak segar, busuk}"],
                  ["Khatun kematangan", "Immature, Mature", "{segar} (buah sehat)"]]
    families = [["Acuan", "Tebak kelas terbanyak; regresi logistik pada tepi foto saja", "2"],
                ["Klasik", "Regresi logistik, SVM RBF, kNN, Naive Bayes, LDA, Random Forest, Extra Trees, Gradient "
                           "Boosting pada fitur warna dan tepi", "8"],
                ["CNN dari nol", "4 blok konvolusi (dengan/tanpa augmentasi) dan CNN residual teregularisasi, 128 px, "
                                 "bobot acak", "3"],
                ["Transfer learning", "MobileNetV2, EfficientNetB0, ResNet50, DenseNet121, ConvNeXt-Tiny (beku, 224 px) "
                                      "+ regresi logistik atau SVM RBF", "10"]]
    results = facts["comparison"]["results"]
    ranked = sorted(results.items(), key=lambda kv: -kv[1]["macro_f1"])
    result_rows = [[DEMO_NAME + " (demo)", "transfer + eksternal", num(demo["macro_f1"]), ci(demo["ci"]),
                    num(demo["accuracy"]), num(demo["loss"])]]
    result_rows += [[model_label(n), FAMILIES[r["family"]], num(r["macro_f1"]), ci(r["macro_f1_ci95_group_bootstrap"]),
                     num(r["accuracy"]), num(r["log_loss"])] for n, r in ranked]
    class_rows = [[class_name(c), num(demo["report"][c]["precision"]), num(demo["report"][c]["recall"]),
                   num(demo["report"][c]["f1-score"])] for c in CLASS_NAMES]
    base = s["robust"]["tanpa gangguan"]
    robust_rows = [[k, num(v), "-" if k == "tanpa gangguan" else ("+" if v >= base else "−") + num(abs(v - base))]
                   for k, v in s["robust"].items()]
    cross_rows = [[t["uji"], t["ukuran"], dots(f"{t['n']:,}"), pct(t["hanya_foto_sendiri"]), pct(t["sumber_baru"]),
                   pct(t["model_akhir"])] for t in facts["site"]["lintas_sumber"]]
    twin_rows = [["semua" if k == "semua" else f"≥ {k.replace('.', ',')}", str(v["kq_n"]), pct(v["kq_akurasi_seimbang"]),
                  str(v["km_n"]), pct(v["km_tidak_dituduh_rusak"])] for k, v in s["twins"].items()]
    focus_note = "; ".join(f"{class_name(f['label'])} → {class_name(f['prediksi'])} ({pct(f['peluang'])})" for f in focus)
    cnn_params = dots(f"{s['cnn_aug']['parameters']:,}")
    layer_rows = [
        ["Input", "128×128×3, piksel 0–1", "Cukup untuk keriput dan bercak, ringan dilatih di CPU"],
        ["Augmentasi (hanya training)", "flip, rotasi ±6%, geser ±7%, zoom, kontras, kecerahan",
         "Menambah variasi posisi dan cahaya dari 240 foto latih per fold [14]"],
        ["Blok 1–4", "Conv2D 3×3 (32, 64, 128, 256 filter) → BatchNorm → ReLU → MaxPool 2×2",
         "Kernel kecil untuk tekstur; filter digandakan saat resolusi dipotong; BatchNorm [24] menstabilkan; ReLU "
         "menghindari gradien hilang"],
        ["GlobalAveragePooling", "256 nilai", "Pengganti Flatten agar parameter sedikit (data kecil mudah overfit)"],
        ["Dense + Dropout", "128 neuron ReLU, Dropout 0,5", "Menggabungkan fitur; dropout [25] mengurangi hafalan"],
        ["Output", "Dense 3, softmax", "Peluang tiga kelas yang saling eksklusif"],
        ["Compile", "Adam [23] lr 0,001; sparse categorical cross-entropy; metrik akurasi",
         "Adam stabil tanpa banyak tuning; loss cocok untuk label bilangan bulat satu kelas"],
        ["Training", "batch 16, maks. 40 epoch, early stopping patience 10, lr dibagi dua bila val_loss diam 3 epoch",
         "Batch kecil cocok untuk data kecil; berhenti sebelum overfit dan memakai bobot terbaik"],
    ]
    cnn_nb = notebook["cnn"]
    before, after = cnn_nb["sebelum (tanpa augmentasi)"], cnn_nb["sesudah (augmentasi)"]
    cnn_nb_rows = [[name, str(v["epoch_dijalankan"]), str(v["epoch_terbaik"]), num(v["macro_f1"]), num(v["akurasi"]),
                    num(v["log_loss"])] for name, v in cnn_nb.items()]
    transfer = results["mobilenet_v2+regresi_logistik"]
    optimization_rows = [
        ["Momentum BatchNorm 0,9 (bawaan Keras 0,99)", "Satu epoch hanya ±15 batch; dengan 0,99 statistik BatchNorm "
         "untuk validasi tertinggal dari bobot", f"CNN tanpa augmentasi, momentum 0,99: {num(s['cnn_plain']['macro_f1'])}",
         f"momentum 0,9: {num(s['cnn_bn']['macro_f1'])}"],
        ["Augmentasi data", "Data kecil; variasi posisi dan cahaya diharapkan mengurangi hafalan foto latih",
         f"CNN momentum 0,9 tanpa augmentasi {num(s['cnn_bn']['macro_f1'])}",
         f"+ augmentasi {num(s['cnn_aug']['macro_f1'])} ({s['aug_note']})"],
        ["Dropout 0,5, early stopping, lr plateau", "Dipakai di semua CNN untuk menahan overfit dan memilih epoch "
         "terbaik", f"bobot epoch terakhir ({after['epoch_dijalankan']}): val_loss "
         f"{num(after['val_loss_epoch_terakhir'])}", f"bobot terbaik (epoch {after['epoch_terbaik']}): val_loss "
         f"{num(after['val_loss_terbaik'])} (No. 4b, fold pertama)"],
        ["Regularisasi lebih kuat (residual, L2, SpatialDropout, GroupNorm)", "Dicoba untuk menekan overfit lebih jauh",
         f"CNN + augmentasi {num(s['cnn_aug']['macro_f1'])}", f"teregularisasi {num(s['cnn_reg']['macro_f1'])} (lebih buruk)"],
        ["Transfer learning (MobileNetV2 beku)", "Fitur ImageNet sudah jadi; hanya 3.843 parameter yang dilatih",
         f"CNN + augmentasi {num(s['cnn_aug']['macro_f1'])}", f"MobileNetV2 + regresi logistik {num(transfer['macro_f1'])}"],
        ["Data eksternal + label himpunan", "Agar tidak gagal pada foto dari sumber lain",
         f"tomat kebun sehat lolos {pct(kebun['hanya_foto_sendiri'])}", f"{pct(kebun['model_akhir'])} (foto sendiri "
         f"{num(s['own']['cv_macro_f1'])} → {num(s['winner']['cv_macro_f1'])})"],
    ]
    info, fx = facts["model_info"], s["focus"]
    team = identity.get("analisis_tim") or []

    content = {
        "Project of Week:": [("p", identity["tahap"])],
        "Group Name and Class:": [("p", f"{identity['grup']}, Class {identity['kelas']}")],
        "Project Title": [("p", identity["judul"])],
        "Background": [("p", t) for t in background],
        "Literature Study": [
            ("p", "Penelitian kesegaran buah umumnya memakai CNN besar, transfer learning, atensi, distilasi, atau detektor "
                  "objek. Kami tidak menyalin angka kinerjanya karena data, kelas, dan protokol ujinya berbeda dengan proyek ini."),
            ("table", ["Ref.", "Karya", "Metode", "Kaitan dengan proyek ini"], RELATED),
            ("p", "Fitur dari jaringan yang dilatih pada ImageNet [8] dapat dipindahkan ke tugas lain [7]. Lima backbone "
                  "yang kami bekukan adalah MobileNetV2 [9], EfficientNetB0 [10], ResNet50 [11], DenseNet121 [12], dan "
                  "ConvNeXt-Tiny [13]. Untuk CNN dari nol kami memakai augmentasi ringan [14]. Sebagian label dari dataset "
                  "lain hanya menyebut sekumpulan kelas yang mungkin, jadi kami melatihnya sebagai label parsial dengan EM "
                  "[15]. Peta fokus dibuat dengan occlusion [16] lalu dinilai dengan pointing game [17], dan probabilitas "
                  "model dikalibrasi dengan temperature scaling [18].")],
        "Data Acquisition": [
            ("p", "1. Pengumpulan data. Data utama berisi 300 foto dari 100 buah, masing-masing dalam tiga kondisi. Foto "
                  "sumber diambil dengan iPhone lalu diolah "
                  "dengan AI. Berkas kamera dan EXIF tidak tersedia, sehingga statusnya belum terverifikasi sebagai data "
                  "primer. Kami menambahkan " + dots(f"{s['n_external']:,}") + " gambar latih dari tiga dataset publik, yang "
                  "juga berfungsi sebagai pembanding. Kaggle tidak dapat diunduh tanpa kredensial, jadi semuanya dibaca "
                  "dari cermin Hugging Face. Gambar eksternal ini tidak kami hitung sebagai foto tim."),
            ("table", ["Sumber", "Lisensi", "Gambar latih", "Gambar uji"], sources),
            ("p", "2. Kurasi dan label. Foto sendiri diberi label segar bila kulitnya kencang dan utuh, tidak segar bila "
                  "jelas keriput atau layu tanpa pembusukan, dan busuk bila ada lesi pembusukan atau jamur yang jelas. "
                  "Dataset publik memakai skala label yang berbeda, sehingga tiap labelnya dipetakan ke himpunan kelas yang "
                  "sah. Setelah gambarnya dilihat, “Rotten” pada dataset Khatun ternyata mencampur tomat keriput dan "
                  "berjamur. Label itu kami petakan ke {tidak segar, busuk}."),
            ("table", ["Dataset", "Label asli", "Himpunan kelas"], label_rows),
            ("p", "3. Pembersihan dan kontrol mutu. Setiap foto dicek dengan hash SHA-256. Foto satu buah dalam kondisi "
                  f"berbeda ternyata sangat mirip: pada {s['similarity']['high']} dari {s['similarity']['fruits']} buah, lebih "
                  f"dari separuh pikselnya nyaris sama (median {pct(s['similarity']['within'])}, antar buah "
                  f"{pct(s['similarity']['between'])}). Foto kualitas Khatun dipotong otomatis ke area warna tomat dengan "
                  "heuristik HSV. Dataset Khatun tidak memiliki ID buah, jadi 12 foto berurutan kami anggap satu kelompok, "
                  "dan 30% kelompok tidak pernah ikut latih."),
            ("img", figure / "contoh.png", "Contoh foto sendiri: tiap kolom satu buah dalam tiga kondisi."),
            ("p", f"4. EDA mutu foto (No. 1 pada {nb}). Rata-rata per kelas pada 300 foto:"),
            ("table", ["Kelas", "Kecerahan", "Kontras", "Ketajaman", "Warna tomat"], quality_rows),
            ("p", "5. Transformasi. Orientasi foto diperbaiki menurut EXIF dan warnanya dikonversi ke sRGB. Foto lalu "
                  "di-letterbox dengan padding abu-abu ke 224×224 untuk backbone, atau 128×128 untuk CNN dan fitur klasik. "
                  "MobileNetV2 menerima piksel berskala [-1, 1]. Augmentasi hanya dipakai pada data latih CNN dari nol.")],
        "Methodology": [
            ("p", "Semua model dari empat kelompok berikut diuji pada data dan fold yang sama:"),
            ("table", ["Keluarga", "Model", "Jumlah"], families),
            ("p", f"Validasi silang dilakukan per buah dengan {demo['folds']} lipatan × {demo['repeats']} pengacakan, dan satu buah "
                  "selalu di satu fold. Tidak ada uji terkunci yang bersih, karena 45 foto uji lama sudah pernah dinilai pada "
                  "versi sebelumnya. Hiperparameter ditulis di kode sebelum dijalankan, tanpa tuning pada CV. Model dipilih "
                  "dari macro-F1 tertinggi. Bila selisihnya kurang dari satu simpangan baku antar fold, kami mengambil yang "
                  "log loss-nya lebih rendah, lalu yang parameternya lebih sedikit. CNN dari nol hanya memakai satu "
                  "pengacakan karena lambat dilatih."),
            ("img", figure / "kerangka.png", "Kerangka penelitian."),
            ("p", f"Desain jaringan CNN dari nol ({cnn_params} parameter, No. 3b pada {nb}). Dengan 300 foto, jaringan "
                  "sengaja kami buat dangkal (empat blok) dengan sedikit parameter. Pilihan desain dan alasannya sebagai berikut:"),
            ("table", ["Bagian", "Pilihan", "Alasan"], layer_rows),
            ("p", f"Kode pembangun CNN (No. 3b pada {nb}):"),
            ("code", BUILD_CNN),
            ("p", "Penjelasan kode: (1) Input menerima foto 128×128 piksel dengan tiga kanal warna yang sudah diskalakan ke "
                  "0–1. (2) Bila augment=True, enam lapisan acak (cermin, putar, geser, zoom, kontras, kecerahan) ditaruh "
                  "di depan jaringan. Keras hanya menjalankannya saat training, jadi foto validasi tidak diubah. "
                  "(3) Perulangan for membuat empat blok yang sama. Di tiap blok, Conv2D 3×3 dengan padding='same' menjaga "
                  "ukuran gambar, BatchNormalization menormalkan keluaran per batch, ReLU membuang nilai negatif, dan "
                  "MaxPooling2D memotong ukuran gambar setengah. Ukurannya turun 128 → 64 → 32 → 16 → 8, sementara filter "
                  "bertambah 32 → 256. Momentum BatchNorm kami ubah dari 0,99 (bawaan Keras) ke 0,9 karena satu epoch hanya "
                  "berisi sekitar 15 batch. Dengan 0,99, rata-rata yang dipakai saat validasi terlalu lambat mengikuti "
                  "bobot yang berubah. (4) GlobalAveragePooling2D merata-rata tiap peta fitur 8×8 menjadi satu angka, "
                  "sehingga ada 256 nilai yang kemudian digabungkan oleh Dense 128 dan Dropout 0,5. (5) Dense 3 softmax "
                  "memberi tiga peluang yang jumlahnya 1. (6) compile memasang Adam dengan learning rate 0,001. Loss-nya "
                  "sparse categorical cross-entropy karena label disimpan sebagai bilangan bulat 0, 1, 2, bukan one-hot."),
            ("p", "Desain transfer learning. Kami memakai MobileNetV2 [9] yang sudah dilatih pada ImageNet, tanpa lapisan "
                  "atasnya (include_top=False). Bobotnya dibekukan karena 300 foto terlalu sedikit untuk mengubah 2,2 juta "
                  "bobot tanpa overfit. Keluaran global average pooling (1.280 nilai) masuk ke regresi logistik multinomial "
                  "dengan regularisasi L2 (C = 0,05). Secara matematis kepala ini sama dengan satu lapisan Dense 3 softmax "
                  "yang dilatih dengan cross-entropy, dan parameternya hanya 3.843. Pada model demo, kepala itu disimpan "
                  "sebagai lapisan Dense softmax di Keras supaya seluruh model bisa diekspor ke browser. MobileNetV2 kami "
                  "pilih karena ringan (depthwise separable convolution) dan skornya seri dengan backbone yang lebih besar."),
            ("p", "Langkah implementasi (urutan sel notebook): (1) ekstrak ZIP dan cek hash SHA-256 setiap foto terhadap "
                  "labels.csv; (2) muat foto, perbaiki orientasi EXIF, ubah ke sRGB, letterbox ke 128 px atau 224 px; "
                  "(3) representasi input berupa tensor N×H×W×3 float, output berupa label bilangan bulat 0–2 dan "
                  "probabilitas softmax tiga kelas; (4) bagi data dengan StratifiedGroupKFold per buah, sehingga tiga "
                  "foto satu buah tidak pernah terpisah antara latih dan validasi; (5) bangun dan compile model; "
                  "(6) latih dengan model.fit (batch 16, early stopping) atau fit regresi logistik pada fitur beku; "
                  "(7) prediksi fold validasi, gabungkan menjadi prediksi out-of-fold, lalu hitung metrik."),
            ("code", "model = build_cnn(augment=True)              # No. 3b: arsitektur + compile\n"
                     "callbacks = [EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),\n"
                     "             ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)]\n"
                     "history = model.fit(x[train], y[train], validation_data=(x[val], y[val]),\n"
                     "                    epochs=40, batch_size=16, callbacks=callbacks)\n"
                     "probs = model.predict(x[val])                 # peluang softmax 3 kelas"),
            ("p", f"Seluruh kode, data label, dan riwayat proyek tersedia di GitHub: {GITHUB_URL}. Sumber tempat kode "
                  "dipelajari: " + "; ".join(c.rstrip(".") for c in CODE_SOURCES) + "."),
            ("p", "Untuk data eksternal, kami menetapkan enam kombinasi sumber dan dua bobot (0,1 dan 0,3 per gambar) sebelum "
                  "percobaan dijalankan. Kombinasi yang membuat macro-F1 foto sendiri turun lebih dari satu simpangan baku "
                  "langsung gugur. Dari yang tersisa, kami mengambil rerata tertinggi dari tiga angka uji pada gambar yang "
                  "tidak ikut latih. Label himpunan dilatih dengan EM: bobot tiap gambar dibagi ke kelas yang sah sesuai "
                  "peluang model saat itu. Pada uji “sumber baru”, resep pemenang dilatih tanpa satu sumber, lalu dinilai "
                  "pada sumber yang ditinggalkan itu."),
            ("p", f"Model demo dikalibrasi dengan suhu {num(s['temperature'])} dari prediksi out-of-fold. Foto dengan keyakinan "
                  f"di bawah ambang {num(s['review']['threshold'])} ditandai “perlu tinjauan”. Ambang ini menerima "
                  f"{pct(s['review']['coverage'])} foto, dengan akurasi {pct(s['review']['accepted_accuracy'])} pada foto yang "
                  "diterima. Peta fokus dibuat dengan menutup sel 5×5 satu per satu dan mengukur turunnya peluang kelas "
                  "yang ditebak.")],
        "Results": [
            ("p", f"Macro-F1 validasi silang per buah untuk semua model (No. 4 pada {nb}):"),
            ("table", ["Model", "Keluarga", "Macro-F1", "Selang 95%", "Akurasi", "Log loss"], result_rows),
            ("img", figure / "perbandingan.png", "Macro-F1 semua model dengan selang 95% bootstrap per buah."),
            ("p", f"Kurva training dan validasi CNN dari nol pada fold pertama (No. 4b pada {nb}), sebelum dan sesudah "
                  "optimasi:"),
            ("img", figure / "kurva_cnn.png", "Loss dan akurasi latih (garis penuh) serta validasi (garis putus) per epoch."),
            ("table", ["CNN (fold pertama)", "Epoch dijalankan", "Epoch terbaik", "Macro-F1", "Akurasi", "Log loss"],
             cnn_nb_rows),
            ("p", "Notebook menghitung ulang lima model dari ZIP dataset (tebak kelas terbanyak, latar saja, Random Forest, "
                  "regresi logistik warna, MobileNetV2 + regresi logistik) dan memeriksa bahwa selisihnya dengan tabel di "
                  "atas kurang dari 0,02. Untuk MobileNetV2 + regresi logistik hasilnya "
                  f"{num(notebook['cv']['mobilenet_v2+regresi_logistik'])}. Gambar berikut memuat prediksi out-of-fold model "
                  "demo pada 300 foto sendiri:"),
            ("img", figure / "confusion.png", "Confusion matrix model demo pada foto sendiri (out-of-fold)."),
            ("p", "Uji ke sumber foto lain, pada gambar yang tidak ikut latih:"),
            ("table", ["Uji", "Ukuran", "n", "Hanya foto sendiri", "Sumber baru", "Model demo"], cross_rows),
            ("img", figure / "lintas_sumber.png", "Hasil uji ke sumber foto lain."),
            ("img", figure / "peta_fokus.png", f"Peta fokus model demo pada satu buah ({focus_note}).")],
        "Evaluation": [
            ("p", "Metrik yang dipakai adalah akurasi, macro precision, recall, F1, log loss, dan ECE. Untuk foto dari sumber "
                  "lain kami memakai akurasi seimbang, karena jumlah kedua kelasnya tidak seimbang, dan porsi tomat sehat "
                  "yang tidak dituduh rusak."),
            ("table", ["Kelas", "Precision", "Recall", "F1"], class_rows),
            ("p", f"Model demo mencapai macro-F1 {num(demo['macro_f1'])} ± {num(demo['sd'])} (simpangan antar fold) dengan selang 95% "
                  f"{ci(demo['ci'])}. ECE-nya {num(demo['ece'])} sebelum kalibrasi suhu."),
            ("table", ["Gangguan pada foto uji (No. 6)", "Macro-F1", "Perubahan"], robust_rows),
            ("p", f"Kami menguji peta fokus pada {fx['n_gambar']} foto rumah kaca CC0 (" + dots(f"{fx['n_kotak']:,}") + " kotak). "
                  f"Titik fokusnya jatuh di dalam tomat pada {pct(fx['hit_rate'])} foto (selang 95% "
                  f"{pct(fx['hit_rate_ci95'][0])}–{pct(fx['hit_rate_ci95'][1])}), sedangkan tebakan acak "
                  f"{pct(fx['peluang_acak'])}."),
            ("p", "Pembagian blok Khatun juga kami uji kepekaannya. Foto uji yang punya kembaran mirip di data latih (kosinus "
                  "fitur MobileNetV2 di atas ambang) dibuang, lalu model demo dinilai ulang."),
            ("table", ["Ambang kosinus", "Foto meja n", "Akurasi seimbang", "Tomat kebun n", "Tidak dituduh rusak"],
             twin_rows),
            ("p", "Tabel berikut memuat teknik optimasi yang kami terapkan. Kecuali disebut lain, angkanya macro-F1 validasi "
                  "silang per buah:"),
            ("table", ["Teknik", "Kapan dan mengapa", "Sebelum", "Sesudah"], optimization_rows),
            ("p", "Perubahan yang paling berpengaruh pada CNN dari nol adalah momentum BatchNorm. Dengan 0,99, rata-rata "
                  "BatchNorm yang dipakai saat validasi hanya bergeser 1% per batch, padahal satu epoch berisi sekitar 15 "
                  "batch. Rata-rata itu tertinggal dari bobot yang terus berubah, dan saat validasi model menebak satu kelas "
                  f"saja (macro-F1 {num(s['cnn_plain']['macro_f1'])}). Dengan 0,9 skornya naik ke {num(s['cnn_bn']['macro_f1'])}, "
                  f"lalu menjadi {num(s['cnn_aug']['macro_f1'])} setelah ditambah augmentasi ({s['aug_note']}). Kami semula "
                  "mengira augmentasi yang paling menolong, tetapi menurut ablasi ini sebagian besar kenaikan berasal dari "
                  "momentum."),
            ("p", f"Pada fold pertama (keduanya momentum 0,9), augmentasi tidak menaikkan skor: macro-F1 CNN tanpa augmentasi "
                  f"{num(before['macro_f1'])}, sedangkan dengan augmentasi {num(after['macro_f1'])}. Kurvanya tetap berbeda. "
                  "Tanpa augmentasi, loss latih terus turun jauh di bawah loss validasi karena model mulai menghafal foto "
                  "latih. Dengan augmentasi, kedua garis berimpit. Jadi augmentasi menahan overfitting, tetapi pada data ini "
                  "tidak membuat model lebih tepat. Early stopping memantau loss validasi, dan model akhirnya memakai "
                  "bobot dari epoch terbaik.")],
        "Deployment": [
            ("p", "Model demo (MobileNetV2 beku + regresi logistik, " + dots(f"{info['parameters']:,}") + " parameter, bobot "
                  f"{num(info['weights_mb']).rstrip('0').rstrip(',')} MB) diekspor dari Keras ke JavaScript dan berjalan di "
                  f"browser tanpa mengunggah foto: {DEMO_URL}. Selisih keluaran JavaScript dan Keras di bawah 1e-5. Pengguna "
                  "mendapat dugaan kelas beserta probabilitasnya, indeks kesegaran 0–100 (100 × (P segar + ½ P tidak "
                  "segar)), peta fokus, dan penanda perlu tinjauan."),
            ("code", "python -m src.predict foto.jpg      # model yang sama dengan demo web\n"
                     "python -m src.app                    # aplikasi lokal, http://127.0.0.1:7860"),
            ("p", "Model tidak bisa mengenali apakah objek pada foto memang tomat dan tidak menilai keamanan pangan. Karena "
                  "itu statusnya ditandai production_ready: false.")],
        "Analysis and Discussion": [("p", t) for t in [
            "Transfer learning dengan backbone beku mendapat skor lebih tinggi daripada keluarga lain. Model teratasnya "
            f"berselisih kurang dari satu simpangan baku ({s['tie']} model seri), sehingga urutannya belum bisa dianggap "
            "peringkat. Di antara yang seri, kami memilih MobileNetV2 karena log loss-nya terendah dan paling ringan "
            "dijalankan di browser.",
            f"CNN dari nol sangat peka terhadap satu pengaturan kecil. Dengan momentum BatchNorm bawaan Keras (0,99) "
            f"skornya {num(s['cnn_plain']['macro_f1'])}, di bawah tebakan acak 0,333, sedangkan dengan 0,9 skornya "
            f"{num(s['cnn_bn']['macro_f1'])}. Augmentasi hanya menambah sedikit ({num(s['cnn_aug']['macro_f1'])}, "
            f"{s['aug_note']}), dan regularisasi yang lebih kuat menurunkannya ke {num(s['cnn_reg']['macro_f1'])}. Dugaan "
            "kami, ini karena latar dan posisi tiga foto satu buah nyaris sama. Yang membedakan kelas adalah kulit buah, "
            "sedangkan augmentasi hanya mengubah posisi dan cahaya. Dengan 300 foto, fitur ImageNet yang sudah jadi masih "
            "lebih baik daripada fitur yang dipelajari dari bobot acak.",
            f"Skor model klasik paling tinggi {num(s['classic']['macro_f1'])}. Model yang hanya melihat tepi foto mendapat "
            f"{num(s['background']['macro_f1'])}, dekat dengan tebakan acak, jadi latar foto tampaknya tidak membocorkan kelas.",
            f"Model yang dilatih dari 300 foto sendiri cukup baik pada foto meja pihak lain ({pct(table['hanya_foto_sendiri'])} "
            f"akurasi seimbang). Pada foto kebun hasilnya jauh lebih lemah: hanya {pct(kebun['hanya_foto_sendiri'])} tomat "
            f"sehat yang tidak dituduh rusak. Akurasi seimbang pada crop busuk Roboflow juga hanya "
            f"{pct(roboflow['hanya_foto_sendiri'])}. Setelah semua sumber ikut dilatih, ketiga angka itu menjadi "
            f"{pct(table['model_akhir'])}, {pct(kebun['model_akhir'])}, dan {pct(roboflow['model_akhir'])}. Macro-F1 foto "
            f"sendiri turun dari {num(s['own']['cv_macro_f1'])} ke {num(s['winner']['cv_macro_f1'])}, masih dalam satu "
            "simpangan baku.",
            "Angka model demo itu berasal dari sumber yang ikut dilatih. Ketika sumbernya benar-benar baru, akurasi seimbang "
            f"crop busuk Roboflow hanya {pct(roboflow['sumber_baru'])}. Model belum bisa diandalkan pada jenis foto yang "
            "belum pernah dilihatnya.",
            f"Peta fokus hanya sedikit lebih baik daripada tebakan acak ({pct(fx['hit_rate'])} dibanding "
            f"{pct(fx['peluang_acak'])}). Kami menampilkannya sebagai alat telaah; peta ini belum membuktikan bahwa model "
            "memahami tomat.",
            f"Dari tiga gangguan yang diuji, {s['worst']} paling merusak hasil (macro-F1 turun {num(s['drop'])}).",
        ] + team] + [
            ("p", "Kekuatan utama studi ini ada pada cara menilainya. Karena pembagian data dilakukan per buah, foto kembar tidak "
                  "bocor ke data validasi. Sebanyak 21 model dan dua acuan dibandingkan dengan aturan yang ditulis sebelum "
                  "percobaan dijalankan. Model demo juga diuji pada tiga sumber foto lain, dikalibrasi, dan menandai foto "
                  "yang perlu ditinjau manusia. Ukurannya cukup kecil untuk berjalan di ponsel tanpa server."),
            ("p", "Di pasar atau gudang, model seperti ini dapat dipakai sebagai penyaring awal. Foto dengan keyakinan tinggi "
                  f"({pct(s['review']['coverage'])} foto, akurasi {pct(s['review']['accepted_accuracy'])}) langsung disortir, dan "
                  "sisanya diperiksa orang. Kesalahan yang paling merugikan adalah tomat busuk yang lolos sebagai segar. Pada "
                  "model demo, kelas busuk punya precision dan recall tertinggi, tetapi segar dan tidak segar masih sering "
                  "tertukar. Model ini belum layak menggantikan penilai manusia."),
            ("p", "Keterbatasan: " + " ".join(x[0].upper() + x[1:] + "." for x in limitations(s))),
            ("p", "Untuk tahap berikutnya, kami perlu memotret ulang dengan berkas kamera asli dan penilai kedua, lalu menambah "
                  "buah dari lokasi dan varietas lain. Setelah datanya cukup, beberapa blok atas backbone bisa di-fine-tune, "
                  "dan data untuk early stopping dipisahkan dari data penilaian (nested CV). Kelas “bukan tomat” juga perlu "
                  "ditambahkan. Model yang baru tetap harus diuji pada sumber foto yang belum pernah dilihatnya.")],
        "References": [("p", f"[{i}] {r}") for i, r in enumerate(REFERENCES, 1)],
        "AI Tools used": [("bullets", ["Menurut keterangan pemilik, 300 foto sumber diolah dengan AI; berkas kamera dan "
                                       "rincian pengolahan belum tersedia.", *identity["ai_tools"]])],
    }
    return content, s


# ------------------------------------------------------------------ PDF lewat Microsoft Office
def office_pdf(source):
    """DOCX -> PDF dengan Word, PPTX -> PDF dengan PowerPoint. Mengembalikan path PDF atau None bila gagal.

    Office di macOS ber-sandbox: tanpa dialog izin ia hanya boleh membaca/menulis di folder kontainernya,
    jadi berkas disalin ke sana, diekspor, lalu PDF-nya disalin balik."""
    target = source.with_suffix(".pdf")
    word = source.suffix == ".docx"
    box = Path.home() / "Library/Containers" / ("com.microsoft.Word" if word else "com.microsoft.Powerpoint") / "Data"
    if not box.is_dir():
        print(f"PDF {source.name} gagal: folder kontainer Office tidak ada ({box})")
        return None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")   # nama unik: Office memulihkan jendela lama bernama sama
    inside, pdf = box / f"tv_ekspor_{stamp}{source.suffix}", box / f"tv_ekspor_{stamp}.pdf"
    pdf.unlink(missing_ok=True)
    shutil.copyfile(source, inside)
    if word:
        # "open" lewat AppleScript diblokir sandbox Word tanpa pesan galat; `open -a` memberi izin akses berkas.
        # Dokumen lama yang masih terbuka bisa jadi "active document", jadi dokumen dipilih lewat nama.
        subprocess.run(["open", "-a", "Microsoft Word", str(inside)], check=False, timeout=60)
        body = f'''tell application "Microsoft Word"
    set tries to 0
    repeat until (exists document "{inside.name}") or tries > 60
        delay 1
        set tries to tries + 1
    end repeat
    set d to document "{inside.name}"
    save as d file name "{pdf}" file format format PDF
    try
        close document "{inside.name}" saving no
    end try
end tell'''
    else:
        body = f'''tell application "Microsoft PowerPoint"
    launch
    delay 4
    open POSIX file "{inside}"
    delay 6
    save active presentation in POSIX file "{pdf}" as save as PDF
    delay 4
    close active presentation saving no
end tell'''
    try:
        subprocess.run(["osascript", "-e", f"with timeout of 300 seconds\n{body}\nend timeout"],
                       check=True, capture_output=True, timeout=360)
        if not (pdf.is_file() and pdf.read_bytes()[:5] == b"%PDF-"):
            return None
        shutil.copyfile(pdf, target)
        return target
    except (OSError, subprocess.SubprocessError) as error:
        print(f"PDF {source.name} gagal: {getattr(error, 'stderr', b'') or error}")
        return None
    finally:
        inside.unlink(missing_ok=True)
        pdf.unlink(missing_ok=True)


def report_pdf(template, content, identity, target):
    """Isi template resmi (DOCX) di folder sementara, ekspor ke PDF, lalu buang DOCX-nya: yang disimpan hanya PDF."""
    with tempfile.TemporaryDirectory() as folder:
        docx = Path(folder) / target.with_suffix(".docx").name
        fill_template(template, content, identity["anggota"], docx, None, identity["grup"])
        made = office_pdf(docx)
        if not made:
            raise ValueError("PDF laporan gagal dibuat lewat Word; DOCX sementara tidak disimpan")
        shutil.move(made, target)
    return target


def poster(staging, base):
    target = staging / f"{base}-Poster"
    subprocess.run(["bash", str(POSTER / "build.sh")], check=True, capture_output=True, timeout=300,
                   env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home()), "OUT": str(target)})
    return [target.with_suffix(".pdf"), target.with_suffix(".png")]


# ------------------------------------------------------------------ susun dan kemas
def assemble(output=OUTPUT, identity=IDENTITY, template=TEMPLATE):
    output, template = resolve_path(output), resolve_path(template)
    if not template.is_file():
        raise ValueError(f"Template resmi tidak ditemukan: {template}")
    identity = load_identity(identity, False)
    files = file_names(identity)
    facts = collect()
    staging = output.with_name(output.name + ".sedang_disusun")
    if staging.exists():
        shutil.rmtree(staging)   # hanya sisa penyusunan gagal sebelumnya
    figure = staging / "gambar"
    figure.mkdir(parents=True)
    figures(facts, figure)
    focus = focus_examples(facts, figure)
    export_dataset(facts, staging / "dataset")
    write_zip(staging / files["dataset"], staging, sorted(p for p in (staging / "dataset").rglob("*") if p.is_file()))
    notebook = build_notebook(facts, staging / files["dataset"], staging / files["notebook"])
    content, short = sections(facts, identity, figure, notebook, focus)
    from scripts.slide_perbandingan import build_slides
    slides = build_slides(facts, short, content, identity, figure, focus, staging / files["slides"])
    pdfs = {"laporan": report_pdf(template, content, identity, staging / files["pdf"]),
            "slides": office_pdf(staging / files["slides"])}
    posters = poster(staging, files["dataset"].rsplit("-Dataset.zip", 1)[0])
    atomic_json(staging / "status.json", dict(
        dibuat=datetime.now().astimezone().isoformat(timespec="seconds"), studi="perbandingan_model",
        data_status="historical_owner_attested", berkas=files, slides=slides, notebook=notebook,
        pdf={k: bool(v) for k, v in pdfs.items()}, poster=[p.name for p in posters]))
    if output.exists():
        shutil.rmtree(output)   # hasil lama selalu bisa disusun ulang; tidak ada cadangan
    staging.rename(output)
    return output, pdfs


def package(output=OUTPUT, target=SUBMISSION):
    """Periksa berkas, hapus isi submission/ yang lama, lalu salin berkas baru dan ZIP presentasinya."""
    import nbformat
    output, target = resolve_path(output), resolve_path(target)
    files = load_json(output / "status.json")["berkas"]
    base = files["dataset"].rsplit("-Dataset.zip", 1)[0]
    needed = [output / files[k] for k in ("slides_pdf", "notebook", "pdf", "dataset")]   # PPTX tidak dikumpulkan
    needed += [output / f"{base}-Poster.pdf", output / f"{base}-Poster.png"]
    missing = [p.name for p in needed if not p.is_file()]
    if missing:
        raise ValueError(f"Belum ada: {', '.join(missing)} (jalankan ulang `susun`)")
    if any((output / files[k]).read_bytes()[:5] != b"%PDF-" for k in ("pdf", "slides_pdf")):
        raise ValueError("PDF laporan atau slide rusak")
    if (output / files["slides_pdf"]).stat().st_mtime < (output / files["slides"]).stat().st_mtime:
        raise ValueError(f"{files['slides_pdf']} lebih lama daripada {files['slides']}")
    notebook = nbformat.read(output / files["notebook"], as_version=4)
    nbformat.validate(notebook)
    if any(c.execution_count is None or any(o.output_type == "error" for o in c.outputs)
           for c in notebook.cells if c.cell_type == "code"):
        raise ValueError("Notebook belum dijalankan penuh atau memuat error")
    with zipfile.ZipFile(output / files["dataset"]) as archive:
        rows = list(csv.DictReader(io.StringIO(archive.read("dataset/labels.csv").decode("utf-8"))))
        wrong = [r["file"] for r in rows if hashlib.sha256(archive.read(f"dataset/{r['file']}")).hexdigest() != r["sha256"]]
    if wrong or len(rows) != 300:
        raise ValueError(f"Dataset tidak cocok dengan labels.csv: {wrong[:5]}")
    # semua pemeriksaan lolos: baru isi lama dihapus (tanpa cadangan, sesuai permintaan)
    removed = []
    for old in target.iterdir():
        if old.name not in KEEP_IN_SUBMISSION:
            shutil.rmtree(old) if old.is_dir() else old.unlink()
            removed.append(old.name)
    copies = [Path(shutil.copyfile(p, target / p.name)) for p in needed]
    write_zip(target / files["zip"], target, copies)
    return target / files["zip"], removed


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("perintah", choices=["susun", "kemas"])
    args = parser.parse_args()
    try:
        if args.perintah == "susun":
            output, pdfs = assemble()
            print(f"Berkas disusun di {output}")
            for name, pdf in pdfs.items():
                print(f"PDF {name}: {pdf.name}" if pdf else f"PDF {name} gagal dibuat otomatis; buka PPTX di PowerPoint lalu Simpan Sebagai PDF.")
        else:
            final, removed = package()
            print(f"Dihapus dari submission/: {', '.join(removed) or '-'}\nUnggah: {final}")
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        raise SystemExit(str(error))


if __name__ == "__main__":
    main()
