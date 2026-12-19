"""Slide presentasi bertema "kebun ke lab". Foto dataset menjadi gambar utama; grafik dan tabel bisa disunting.

Dipanggil oleh scripts.buat_pengumpulan; semua angka dibaca dari artefak studi.
"""
import io
import json

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from scripts.buat_pengumpulan import (CRITERIA, REFERENCE_NAMES, SCENARIOS, class_name, limitations, model_name, num,
                                      pct, research_steps, run_path, sign, takeaways)
from src.config import CLASS_NAMES, resolve_path

FOREST, LEAF, MIST, LINE = "10251C", "2F6B4F", "EFF5EE", "C9D8CC"
TOMATO, AMBER, ROT = "D7392B", "E9A32B", "6B4436"
INK, MUTED, PALE, WHITE = "17211C", "55655B", "C4D6CB", "FFFFFF"
CLASS_COLORS = dict(zip(CLASS_NAMES, (TOMATO, AMBER, ROT)))
HEAD, MONO = "Cambria", "Courier New"
STAGES = ("Masalah", "Data & model", "Hasil")   # penanda alur: buahnya "menua" bersama presentasi


def square(path, zoom=1.0):
    image = Image.open(path).convert("RGB")
    side = int(min(image.size) / zoom)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    return image.crop((left, top, left + side, top + side))


def is_square(path):
    with Image.open(path) as image:
        return image.width == image.height


def stream(image):
    data = io.BytesIO()
    image.save(data, "JPEG", quality=90)
    data.seek(0)
    return data


def split_fruit(fresh, rotten, width, height):
    """Satu buah, setengah segar setengah busuk."""
    left, right = (ImageOps.fit(Image.open(p).convert("RGB"), (width, height), Image.LANCZOS) for p in (fresh, rotten))
    left.paste(right.crop((width // 2, 0, width, height)), (width // 2, 0))
    return left


def build_slides(facts, report, content, identity, figures, target, banner=None):
    from pptx import Presentation
    from pptx.chart.data import CategoryChartData
    from pptx.dml.color import RGBColor
    from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_MARKER_STYLE, XL_TICK_LABEL_POSITION
    from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
    from pptx.oxml.ns import qn
    from pptx.util import Inches, Pt

    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)
    rgb = RGBColor.from_string

    protocol, result, name = facts["protocol"], facts["result"], facts["name"]
    group, chosen, short = result["per_group"], model_name(name), takeaways(facts)
    frame = facts["frame"]
    photos = len(frame)
    test_photos = result["n_images"]
    development_photos = photos - test_photos
    validation_accuracy = pct(facts["cv"][name]["accuracy"]["mean"])
    test_accuracy = pct(result["accuracy"]["mean"])
    fruits = len(set(frame.get("original_group_id", frame.group_id)))
    seeds, folds = len(protocol["seeds"]), len(protocol["folds"])
    size = protocol["stage1_configs"][name]["image_size"]
    low, high = group["accuracy_wilson95"]
    tables = {key: [(b[1], b[2]) for b in content[key] if b[0] == "table"] for key in content}
    score = result["macro_f1"]["mean"]

    train = frame[frame.split == "train"].sort_values("filepath")
    complete = [g for _, g in train.groupby("group_id", sort=False) if set(g.label) == set(CLASS_NAMES)]
    pool = complete[0] if complete else train
    hero = {c: resolve_path((pool[pool.label == c] if c in set(pool.label) else train[train.label == c]).filepath.iloc[0])
            for c in CLASS_NAMES}
    fresh, tired, rotten = (hero[c] for c in CLASS_NAMES)

    # ------------------------------------------------------------ alat gambar
    def shape(s, left, top, width, height, fill=None, line=None, kind=MSO_SHAPE.RECTANGLE, radius=None, weight=1):
        made = s.shapes.add_shape(kind, Inches(left), Inches(top), Inches(width), Inches(height))
        if fill:
            made.fill.solid()
            made.fill.fore_color.rgb = rgb(fill)
        else:
            made.fill.background()
        if line:
            made.line.color.rgb, made.line.width = rgb(line), Pt(weight)
        else:
            made.line.fill.background()
        made.shadow.inherit = False
        if radius is not None:
            made.adjustments[0] = radius
        return made

    def card(s, left, top, width, height, fill=MIST, line=None):
        return shape(s, left, top, width, height, fill, line, MSO_SHAPE.ROUNDED_RECTANGLE,
                     min(.5, .14 / min(width, height)))

    def text(s, left, top, width, height, lines, size=18, color=INK, bold=False, align=None, gap=6, middle=False,
             font=None, italic=False):
        box = s.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
        area = box.text_frame
        area.word_wrap, area.auto_size = True, MSO_AUTO_SIZE.NONE
        area.margin_left = area.margin_right = Inches(.04)
        area.margin_top = area.margin_bottom = 0
        if middle:
            area.vertical_anchor = MSO_ANCHOR.MIDDLE
        for i, line in enumerate(lines):
            p = area.paragraphs[0] if i == 0 else area.add_paragraph()
            p.text, p.space_after = line, Pt(0 if i == len(lines) - 1 else gap)
            p.font.size, p.font.bold, p.font.italic = Pt(size), bold, italic
            p.font.color.rgb = rgb(color)
            if font:
                p.font.name = font
            if align:
                p.alignment = {"center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
        return box

    def photo(s, source, left, top, width, height, zoom=1.0, round_=False, line=None, weight=2.5):
        """Foto memenuhi kotak; kelebihannya dipotong, rasionya tetap."""
        image = source if isinstance(source, Image.Image) else Image.open(source).convert("RGB")
        w, h = int(220 * width), int(220 * height)
        crop_w, crop_h = int(image.width / zoom), int(image.height / zoom)
        image = image.crop(((image.width - crop_w) // 2, (image.height - crop_h) // 2,
                            (image.width + crop_w) // 2, (image.height + crop_h) // 2))
        made = s.shapes.add_picture(stream(ImageOps.fit(image, (w, h), Image.LANCZOS)), Inches(left), Inches(top),
                                    Inches(width), Inches(height))
        if round_:
            made.auto_shape_type = MSO_SHAPE.OVAL
        if line:
            made.line.color.rgb, made.line.width = rgb(line), Pt(weight)
        return made

    def pill(s, left, top, width, label, fill, color=WHITE, size=14, height=.4):
        made = shape(s, left, top, width, height, fill, kind=MSO_SHAPE.ROUNDED_RECTANGLE, radius=.5)
        text(s, left, top, width, height, [label], size, color, True, "center", middle=True)
        return made

    def disc(s, left, top, diameter, label, fill=TOMATO, color=WHITE, size=20):
        shape(s, left, top, diameter, diameter, fill, kind=MSO_SHAPE.OVAL)
        text(s, left - .1, top, diameter + .2, diameter, [label], size, color, True, "center", middle=True, font=HEAD)

    def transition(s):
        element = s._element.makeelement(qn("p:transition"), {"spd": "med"})
        element.append(element.makeelement(qn("p:fade"), {}))
        s._element.find(qn("p:clrMapOvr")).addnext(element)

    def tracker(s, stage):
        left = .6
        for i, (label, path) in enumerate(zip(STAGES, (fresh, tired, rotten))):
            on = i == stage
            diameter = .5 if on else .36
            photo(s, path, left, 7.1 - diameter / 2, diameter, diameter, 1.9, True, TOMATO if on else LINE,
                  2.25 if on else 1)
            width = 1.45 if i == 1 else 1.0
            text(s, left + diameter + .08, 6.93, width, .34, [label], 11, INK if on else MUTED, on, middle=True)
            left += diameter + width + .3

    def slide(title=None, notes="", stage=None, dark=False):
        s = deck.slides.add_slide(deck.slide_layouts[6])
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = rgb(FOREST if dark else WHITE)
        if title:
            # Judul memakai kotak teks biasa pada posisi tetap, sama di semua slide.
            text(s, .56, .42, 12.2, .72, [title], 34, WHITE if dark else FOREST, True, middle=True, font=HEAD)
        if stage is not None:
            tracker(s, stage)
            text(s, 8.0, 6.93, 4.15, .34, [f"Tomato Vision  ·  {identity['grup']}"], 11, MUTED, align="right",
                 middle=True)
        if banner:
            text(s, 8.0, 7.22, 4.8, .25, [banner], 10, AMBER if dark else TOMATO, True)
        number = len(deck.slides)
        if number > 1 and not dark:
            text(s, 12.25, 6.93, .55, .34, [str(number)], 12, MUTED, True, "right", middle=True)
        s.notes_slide.notes_text_frame.text = notes
        transition(s)
        return s

    def table(s, data, left, top, widths, size=14, row=.4):
        headers, rows = data
        made = s.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(sum(widths)),
                                  Inches(row * (len(rows) + 1))).table
        for c, width in enumerate(widths):
            made.columns[c].width = Inches(width)
        for r, values in enumerate([headers, *rows]):
            for c, value in enumerate(values):
                cell = made.cell(r, c)
                cell.text = str(value)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.margin_top = cell.margin_bottom = Inches(.02)
                cell.fill.solid()
                cell.fill.fore_color.rgb = rgb(FOREST if r == 0 else MIST if r % 2 else WHITE)
                font = cell.text_frame.paragraphs[0].font
                font.size, font.bold, font.color.rgb = Pt(size), r == 0, rgb(WHITE if r == 0 else INK)

    def chart(s, kind, categories, series, left, top, width, height, size=12):
        data = CategoryChartData()
        data.categories = categories
        for label, values in series:
            data.add_series(label, values)
        made = s.shapes.add_chart(kind, Inches(left), Inches(top), Inches(width), Inches(height), data).chart
        made.has_legend = False
        made.has_title = False
        made.font.size, made.font.color.rgb = Pt(size), rgb(INK)
        for axis in (made.category_axis, made.value_axis):
            axis.format.line.color.rgb = rgb(LINE)
            axis.has_major_gridlines = False
        return made

    def label_points(series, values, size=12, position=XL_LABEL_POSITION.OUTSIDE_END):
        for i, value in enumerate(values):
            label = series.points[i].data_label
            label.text_frame.text = value
            label.position = position
            font = label.text_frame.paragraphs[0].runs[0].font
            font.size, font.bold, font.color.rgb = Pt(size), True, rgb(INK)

    # ------------------------------------------------------------ 1. sampul
    s = slide(dark=True, notes="Selamat pagi. Kami akan mempresentasikan Tomato Vision, proyek klasifikasi kesegaran "
                               "tomat dari foto. Perkenalkan anggota kelompok satu per satu.")
    photo(s, split_fruit(fresh, rotten, 1500, 1650), 6.5, 0, 6.833, 7.5)
    shape(s, 9.903, 0, .028, 7.5, WHITE)
    pill(s, 8.35, 6.6, 1.25, "SEGAR", TOMATO)
    pill(s, 10.25, 6.6, 1.25, "BUSUK", ROT)
    text(s, .7, .75, 5.5, .35, ["IS794 DEEP LEARNING  ·  " + identity["tahap"]], 13, AMBER, True)
    text(s, .65, 1.25, 5.8, 2.1, ["Tomato", "Vision"], 66, WHITE, True, gap=0, font=HEAD)
    text(s, .7, 3.5, 5.3, .85, ["Klasifikasi kesegaran tomat dengan CNN yang dilatih dari nol"], 20, PALE)
    text(s, .7, 4.75, 5.4, .35, [f"{identity['grup']}  |  Kelas {identity['kelas']}"], 15, WHITE, True)
    text(s, .7, 5.18, 5.4, 1.9, identity["anggota"], 14, PALE, gap=3)
    if facts["attested"]:
        text(s, .7, 7.12, 5.4, .3, ["Eksperimen historis · bukti kamera belum tersedia"], 11, AMBER, True)

    # ------------------------------------------------------------ 2. tiga kondisi
    s = slide("Tiga kondisi yang dibedakan", "Kesegaran tomat biasanya dinilai dengan mata, jadi hasilnya bisa "
              "berbeda antar orang. Kami membaginya menjadi tiga kondisi dengan kriteria tertulis seperti di layar. "
              "Label belum diperiksa penilai kedua dan tidak diuji di laboratorium.", 0)
    for i, label in enumerate(CLASS_NAMES):
        left = .6 + i * 4.18
        photo(s, hero[label], left, 1.4, 3.77, 3.9, 1.35)
        pill(s, left + .75, 5.08, 2.27, class_name(label).upper(), CLASS_COLORS[label], size=16, height=.46)
        text(s, left, 5.72, 3.77, .75, [CRITERIA[label]], 15, MUTED, align="center")
        if i < 2:
            shape(s, left + 3.84, 3.15, .27, .4, AMBER, kind=MSO_SHAPE.CHEVRON)

    # ------------------------------------------------------------ 3. pertanyaan
    s = slide("Dua pertanyaan penelitian", "Pertanyaan pertama soal kemampuan model. Pertanyaan kedua soal cara "
              "menguji. Foto dari buah yang sama mirip satu sama lain, jadi kalau tercampur antara latih dan uji, "
              "skornya naik tanpa model menjadi lebih pintar.", 0)
    source = "gambar dataset historis" if facts["attested"] else "foto primer dari tim"
    for i, (head, question) in enumerate([
            ("Kemampuan", "Bisakah CNN yang dilatih dari bobot acak membedakan tomat segar, tidak segar, dan busuk "
                          f"dari {source}?"),
            ("Cara menguji", "Bagaimana mengujinya pada data kecil tanpa terkecoh oleh foto buah yang sama atau oleh "
                             "latar foto?")]):
        top = 1.45 + i * 2.6
        card(s, .6, top, 7.8, 2.35)
        text(s, .85, top, 1.2, 2.35, [str(i + 1)], 88, TOMATO, True, "center", middle=True, font=HEAD)
        text(s, 2.35, top + .32, 5.7, .35, [head.upper()], 13, LEAF, True)
        text(s, 2.35, top + .75, 5.75, 1.4, [question], 22)
    photo(s, tired, 8.95, 1.45, 3.78, 4.95, 1.2)

    # ------------------------------------------------------------ 4. studi terdahulu
    s = slide("Studi terdahulu", "Sebutkan dua atau tiga karya yang paling dekat saja. Tegaskan bahwa angkanya tidak "
              "dibandingkan langsung karena data dan protokolnya berbeda.", 0)
    related = tables["Literature Study"][0][1]
    ours = ["Proyek ini", "Tomato Vision", "CNN dilatih dari bobot acak",
            "Data dibagi per buah, diuji melawan pembanding sederhana dan model latar"]
    for i, (ref, work, method, relation) in enumerate([*related, ours]):
        left, top, mine = .6 + (i % 4) * 3.07, 1.4 + (i // 4) * 2.63, i == len(related)
        card(s, left, top, 2.87, 2.45, FOREST if mine else MIST)
        text(s, left + .15, top + .14, 2.6, .35, [ref], 18, AMBER if mine else TOMATO, True, font=HEAD)
        text(s, left + .15, top + .52, 2.6, .5, [work], 12, PALE if mine else MUTED)
        text(s, left + .15, top + 1.05, 2.6, .55, [method], 14, WHITE if mine else INK, True)
        text(s, left + .15, top + 1.65, 2.6, .75, [relation], 12, PALE if mine else MUTED)

    # ------------------------------------------------------------ 5. data
    s = slide("Pengumpulan data", content["Data Acquisition"][0][1][len("1. Pengumpulan data. "):], 1)
    for i, (value, caption) in enumerate([
            (str(fruits), "buah tomat, masing-masing diberi ID"), (str(photos), "foto digunakan dalam studi ini"),
            ("3", "kondisi per buah" if facts["attested"] else "sudut: samping, atas, diputar")]):
        top = 1.35 + i * 1.72
        text(s, .6, top, 3.7, 1.05, [value], 72, TOMATO, True, font=HEAD)
        text(s, .64, top + 1.1, 3.7, .4, [caption], 15, MUTED)
    picked = (complete or [train])[:5]
    for r, label in enumerate(CLASS_NAMES):
        top = 1.4 + r * 1.7
        pill(s, 4.35, top + .6, 1.35, class_name(label), CLASS_COLORS[label], size=12, height=.36)
        row = [g[g.label == label].filepath.iloc[0] for g in picked if label in set(g.label)]
        for c, path in enumerate((row if len(row) > 1 else list(train[train.label == label].filepath))[:5]):
            photo(s, resolve_path(path), 5.85 + c * 1.39, top, 1.32, 1.6, 1.15)
    if facts["attested"]:
        text(s, .65, 6.55, 12, .34,
             ["Contoh data eksperimen historis. Bukti akuisisi primer belum tersedia."], 13, MUTED)

    # ------------------------------------------------------------ 6. pembagian
    s = slide(f"Pembagian {photos} foto per buah", "Semua foto dari satu buah masuk ke bagian yang sama. Data uji dikunci sejak "
              "awal dan baru dibuka sesudah model dipilih.", 1)
    counts = report["counts"]
    made = chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, ["Latih", "Validasi", "Uji"],
                 [(class_name(c), [counts[p][c] for p in ("train", "val", "test")]) for c in CLASS_NAMES],
                 .55, 1.85, 7.9, 4.55, 14)
    made.value_axis.visible = False
    made.plots[0].gap_width, made.plots[0].overlap = 55, -5
    for i, label in enumerate(CLASS_NAMES):
        made.series[i].format.fill.solid()
        made.series[i].format.fill.fore_color.rgb = rgb(CLASS_COLORS[label])
        label_points(made.series[i], [str(counts[p][label]) for p in ("train", "val", "test")], 14)
        shape(s, 1.0 + i * 2.0, 1.52, .22, .22, CLASS_COLORS[label], kind=MSO_SHAPE.OVAL)
        text(s, 1.3 + i * 2.0, 1.46, 1.6, .34, [class_name(label)], 13, MUTED, middle=True)
    for i, line in enumerate(["Satu buah hanya ada di satu bagian.",
                              f"{development_photos} foto untuk pelatihan dan validasi silang.",
                              f"{test_photos} foto untuk evaluasi akhir.", "Set uji dikunci sebelum pelatihan."]):
        top = 1.45 + i * 1.25
        card(s, 8.8, top, 3.93, 1.1)
        disc(s, 9.0, top + .31, .48, str(i + 1), LEAF, size=16)
        text(s, 9.65, top, 2.95, 1.1, [line], 15, middle=True)

    # ------------------------------------------------------------ 7. mutu foto
    s = slide("Mutu foto per kelas", "Grafik ini dihitung tanpa data uji. Yang kami cari adalah apakah salah satu kelas "
              "difoto jauh lebih terang atau lebih buram, karena itu bisa dimanfaatkan model sebagai jalan pintas. "
              + " ".join(report["warnings"]), 1)
    quality = report["quality_by_class_development"]
    for i, (key, head, digits) in enumerate([("brightness", "Kecerahan", 3), ("contrast", "Kontras", 3),
                                             ("edge_variance", "Ketajaman", 4)]):
        left = .6 + i * 4.18
        values = [quality[c][key] for c in CLASS_NAMES if c in quality]
        card(s, left, 1.4, 3.77, 4.45)
        text(s, left, 1.58, 3.77, .45, [head], 22, FOREST, True, "center", font=HEAD)
        made = chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED,
                     [class_name(c).replace(" ", "\n") for c in CLASS_NAMES if c in quality], [(head, values)],
                     left + .15, 2.1, 3.47, 3.0, 12)
        made.value_axis.visible = False
        made.value_axis.minimum_scale, made.value_axis.maximum_scale = 0, max(values) * 1.18
        made.plots[0].gap_width = 45
        for j, label in enumerate(c for c in CLASS_NAMES if c in quality):
            point = made.series[0].points[j]
            point.format.fill.solid()
            point.format.fill.fore_color.rgb = rgb(CLASS_COLORS[label])
        label_points(made.series[0], [f"{v:.{digits}f}".replace(".", ",") for v in values], 13)
        spread_ = (max(values) - min(values)) / (sum(values) / len(values))
        pill(s, left + .55, 5.23, 2.67, f"beda antar kelas {pct(spread_)}", WHITE, LEAF, 13)
    text(s, .6, 6.05, 12.1, .4, ["Rata-rata kecerahan, kontras, dan ketajaman, dihitung dari buah di luar data uji"],
         14, MUTED, align="center")

    # ------------------------------------------------------------ 8. pra-pemrosesan
    s = slide("Pra-pemrosesan", "Augmentasi hanya dipakai saat training dan hanya pada model yang memakainya. "
              "Pengulangan foto tiap epoch tidak menambah jumlah data.", 1)
    uneven = next((p for p in train.filepath if not is_square(resolve_path(p))), None)
    wide = Image.open(resolve_path(uneven) if uneven else fresh).convert("RGB")
    boxed = ImageOps.pad(wide, (600, 600), Image.LANCZOS, color=(127, 127, 127))
    base = square(fresh, 1.3).resize((300, 300), Image.LANCZOS)
    mosaic = Image.new("RGB", (610, 610), "white")
    for i, version in enumerate([ImageOps.mirror(base), base.rotate(18, Image.BICUBIC, fillcolor=(127, 127, 127)),
                                 ImageEnhance.Brightness(base).enhance(1.25),
                                 ImageEnhance.Contrast(base).enhance(.7)]):
        mosaic.paste(version, ((i % 2) * 310, (i // 2) * 310))
    steps = [("Bersihkan", "Foto dibaca sebagai RGB, hash diperiksa" if facts["attested"] else
              "Orientasi EXIF diterapkan, warna dikonversi ke sRGB, metadata dibuang"),
             ("Seragamkan", f"Letterbox {size}x{size} dengan padding abu-abu, piksel diskalakan ke [0,1]"),
             ("Augmentasi", "Flip, rotasi, geser, zoom, kontras, dan kecerahan ringan pada data latih"),
             ("Seimbangkan", "Tiap epoch mengambil contoh dalam jumlah sama per kelas")]
    for i, (head, body) in enumerate(steps):
        left = .6 + i * 3.1
        card(s, left, 1.4, 2.82, 5.0)
        if i < 3:
            photo(s, (square(fresh), boxed, mosaic)[i], left + .16, 1.56, 2.5, 2.5)
        else:
            for j, label in enumerate(CLASS_NAMES):
                x, y = ((.2, 1.65), (1.4, 1.65), (.8, 2.8))[j]
                photo(s, hero[label], left + x, y, 1.18, 1.18, 1.5, True, CLASS_COLORS[label], 3)
        disc(s, left + .16, 4.25, .5, str(i + 1), size=16)
        text(s, left + .74, 4.25, 1.95, .5, [head], 18, FOREST, True, middle=True, font=HEAD)
        text(s, left + .16, 4.92, 2.5, 1.2, [body], 14, MUTED)
        if i == 2:
            text(s, left + .16, 6.07, 2.5, .25, ["Gambar di atas hanya ilustrasi"], 10, MUTED, italic=True)
        if i < 3:
            shape(s, left + 2.85, 2.6, .22, .36, AMBER, kind=MSO_SHAPE.CHEVRON)

    # ------------------------------------------------------------ 9. alur
    s = slide("Alur penelitian", "Jelaskan dari kiri ke kanan. Lingkaran merah adalah pengujian, yang hanya dilakukan "
              "satu kali.", 1)
    for top in (2.25, 4.75):
        line = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(1.75), Inches(top), Inches(11.59), Inches(top))
        line.line.color.rgb, line.line.width = rgb(LINE), Pt(5)
    for i, label in enumerate(research_steps(facts)):
        centre, middle = 1.75 + (i % 5) * 2.46, 2.25 + (i // 5) * 2.5
        test_step = i == 7
        diameter = 1.2 if test_step else .98
        disc(s, centre - diameter / 2, middle - diameter / 2, diameter, str(i + 1), TOMATO if test_step else FOREST,
             WHITE if test_step else AMBER, 30 if test_step else 24)
        text(s, centre - 1.15, middle + .7, 2.3, .7, label.split("\n"), 15, TOMATO if test_step else INK, test_step,
             "center", gap=0)

    # ------------------------------------------------------------ 10. model
    s = slide("Model yang dibandingkan", content["Methodology"][2][1], 1)
    configs = tables["Methodology"][0][1]
    width = (12.13 - .25 * (len(configs) - 1)) / len(configs)
    for i, ((label, architecture, rate, dropout, epochs), key) in enumerate(zip(configs, protocol["stage1_configs"])):
        left = .6 + i * (width + .25)
        card(s, left, 1.4, width, 3.35)
        text(s, left + .2, 1.6, width - .4, .45, [label], 20, FOREST, True, "center", font=HEAD)
        parameters = facts["cv"][key]["parameters"] if key in facts["cv"] else None
        text(s, left, 2.1, width, .75, [f"{parameters:,}".replace(",", ".") if parameters else "-"], 44, TOMATO, True,
             "center", font=HEAD)
        text(s, left, 2.85, width, .3, ["parameter"], 13, MUTED, align="center")
        text(s, left + .2, 3.28, width - .4, .6, [architecture], 15, INK, True, "center")
        for j, chip in enumerate([f"LR {rate}", f"Dropout {dropout}", f"Epoch {epochs}"]):
            chip_width = (width - .5) / 3
            pill(s, left + .17 + j * (chip_width + .08), 4.12, chip_width, chip, WHITE, LEAF, 11, .42)
    for i, line in enumerate([
            f"Cross-validation {folds} fold per buah, {seeds} seed untuk setiap model.",
            "Pemenang: macro-F1 rata-rata tertinggi. Jika selisihnya dalam satu simpangan baku, pilih loss lebih "
            "rendah, lalu parameter lebih sedikit.", "Aturan ini ditulis sebelum training dimulai."]):
        left = .6 + i * 4.18
        disc(s, left, 5.1, .46, "✓", LEAF, size=16)
        text(s, left + .6, 5.1, 3.2, 1.25, [line], 15)

    # ------------------------------------------------------------ 11. cross-validation
    ranked = facts["cv"][name]
    s = slide(f"Validasi silang pada {development_photos} foto", "Batang merah adalah model terpilih. Batang abu-abu adalah pembanding tanpa CNN. "
              + content["Methodology"][4][1], 2)
    bars = [(model_name(n), r["macro_f1"]["mean"], TOMATO if n == name else LEAF,
             f"{num(r['macro_f1']['mean'])} ± {num(r['macro_f1']['std'])}") for n, r in facts["cv"].items()]
    bars += [(REFERENCE_NAMES[n], r["macro_f1"], "B7C2BB", num(r["macro_f1"]))
             for n, r in facts["cv_references"].items()]
    made = chart(s, XL_CHART_TYPE.BAR_CLUSTERED, [b[0] for b in bars], [("Macro-F1", [b[1] for b in bars])],
                 .5, 1.35, 8.8, 4.7, 14)
    made.category_axis.reverse_order = True
    made.value_axis.visible = False
    made.value_axis.minimum_scale, made.value_axis.maximum_scale = 0, 1.05
    made.plots[0].gap_width = 40
    for i, (_, _, color, _) in enumerate(bars):
        point = made.series[0].points[i]
        point.format.fill.solid()
        point.format.fill.fore_color.rgb = rgb(color)
    label_points(made.series[0], [b[3] for b in bars], 13)
    text(s, .6, 6.1, 8.6, .35, ["Macro-F1 pada data development (rata-rata ± simpangan antar seed)"], 13, MUTED)
    card(s, 9.55, 1.4, 3.18, 5.0, FOREST)
    text(s, 9.55, 1.85, 3.18, 1.0, [num(ranked["macro_f1"]["mean"])], 60, WHITE, True, "center", font=HEAD)
    text(s, 9.75, 2.9, 2.78, .8, [f"macro-F1 {chosen}, model terpilih"], 15, PALE, align="center")
    text(s, 9.55, 4.15, 3.18, .8, [f"{ranked['parameters']:,}".replace(",", ".")], 40, AMBER, True, "center", font=HEAD)
    text(s, 9.75, 5.0, 2.78, .4, ["parameter"], 15, PALE, align="center")

    # ------------------------------------------------------------ 12. kurva
    s = slide("Kurva latih dan validasi", "Satu garis mewakili satu fold. " + short["gap"][1], 2)
    histories = [json.loads(p.read_text())["history"]
                 for p in sorted((facts["study"] / "runs" / name).glob(f"f*_s{facts['seed']}.json"))]
    longest = max(len(h["loss"]) for h in histories)
    for i, (key, head) in enumerate([("loss", "Loss"), ("accuracy", "Akurasi")]):
        left = .6 + i * 6.18
        series, colors = [], []
        for fold, history in enumerate(histories):
            for prefix, tag, color in (("", "Latih", LEAF), ("val_", "Validasi", TOMATO)):
                values = history[prefix + key]
                series.append((f"{tag} fold {fold + 1}", list(values) + [None] * (longest - len(values))))
                colors.append(color)
        card(s, left, 1.4, 5.95, 4.55)
        text(s, left, 1.55, 5.95, .4, [head], 20, FOREST, True, "center", font=HEAD)
        made = chart(s, XL_CHART_TYPE.LINE, [str(e) for e in range(1, longest + 1)], series, left + .1, 2.0, 5.7, 3.8,
                     11)
        every = max(1, longest // 8)
        for tag in ("c:tickLblSkip", "c:tickMarkSkip"):
            skip = made.category_axis._element.makeelement(qn(tag), {"val": str(every)})
            made.category_axis._element.insert_element_before(skip, "c:tickMarkSkip", "c:noMultiLvlLbl", "c:extLst")
        made.category_axis.tick_label_position = XL_TICK_LABEL_POSITION.LOW
        values = [v for _, line in series for v in line if v is not None]
        made.value_axis.minimum_scale = int(min(values) * 10) / 10
        made.value_axis.maximum_scale = (int(max(values) * 10) + 1) / 10
        made.value_axis.tick_labels.number_format = "0.0"
        made.value_axis.tick_labels.number_format_is_linked = False
        for line, color in zip(made.plots[0].series, colors):
            line.smooth = False
            line.marker.style = XL_MARKER_STYLE.NONE
            line.format.line.color.rgb, line.format.line.width = rgb(color), Pt(1.25)
    pill(s, 4.75, 6.12, 1.7, "Latih", LEAF, size=13, height=.36)
    pill(s, 6.65, 6.12, 1.7, "Validasi", TOMATO, size=13, height=.36)
    text(s, 8.55, 6.12, 4.1, .36, ["sumbu datar: epoch"], 12, MUTED, middle=True)

    # ------------------------------------------------------------ 13. data uji
    s = slide(f"Evaluasi akhir pada {test_photos} dari {photos} foto", f"Evaluasi akhir dalam studi ini. Per buah-kondisi benar {group['correct']} dari "
              f"{group['n']}. Sampaikan juga rentang intervalnya, karena jumlah datanya kecil.", 2)
    columns = max(9, int(np.ceil(np.sqrt(group["n"] * 1.8))))
    step = min(.52, 4.7 / columns, 2.65 / np.ceil(group["n"] / columns))
    for i in range(group["n"]):
        right = i < group["correct"]
        shape(s, .65 + (i % columns) * step, 1.45 + (i // columns) * step, step * .8, step * .8,
              TOMATO if right else WHITE, None if right else "A9B6AE", MSO_SHAPE.OVAL, weight=1.5)
    text(s, .65, 4.08, 4.9, .3, ["1 lingkaran = 1 buah-kondisi uji, merah = ditebak benar"], 12, MUTED)
    if facts["reused_test"]:
        text(s, 5.55, 3.4, 3.6, .4, ["Foto uji pernah dinilai sebelumnya."], 12, MUTED, align="center")
    text(s, 5.4, 1.5, 3.9, 1.3, [f"{group['correct']} / {group['n']}"], 64, FOREST, True, "center", font=HEAD)
    text(s, 5.55, 2.85, 3.6, .4, [f"benar (gabungan {seeds} seed)"], 16, MUTED, align="center")
    for i, (value, caption) in enumerate([(num(score), "macro-F1 per foto"),
                                          (f"{pct(low)}–{pct(high)}", "interval Wilson 95% untuk akurasi")]):
        top = 1.4 + i * 1.5
        card(s, 9.35, top, 3.38, 1.35)
        text(s, 9.35, top + .15, 3.38, .65, [value], 30, TOMATO, True, "center", font=HEAD)
        text(s, 9.35, top + .86, 3.38, .35, [caption], 13, MUTED, align="center")
    headers, rows = tables["Results"][1]
    table(s, (headers, rows), .6, 4.5, [5.2, 2.31, 2.31, 2.31], 14, min(.39, 1.95 / (len(rows) + 1)))

    # ------------------------------------------------------------ 14. confusion matrix
    s = slide("Confusion matrix", short["kelas"] + ".", 2)
    blend = lambda share: "".join(f"{round(a + (b - a) * share):02X}" for a, b in
                                  zip(bytes.fromhex(MIST), bytes.fromhex(FOREST)))
    for k, (head, matrix) in enumerate([("Per foto (jumlah semua seed)", result["confusion_matrix_pooled"]),
                                        ("Per buah-kondisi (rata-rata seed)", group["confusion_matrix"])]):
        left, peak = .6 + k * 6.2, max(1, max(max(r) for r in matrix))
        text(s, left, 1.35, 5.9, .4, [head], 19, FOREST, True, "center", font=HEAD)
        text(s, left, 1.85, 1.45, .45, ["label ↓  tebakan →"], 10, MUTED, align="right", middle=True)
        for j, label in enumerate(CLASS_NAMES):
            pill(s, left + 1.6 + j * 1.45, 1.88, 1.35, class_name(label), CLASS_COLORS[label], size=12, height=.36)
            pill(s, left + .05, 2.72 + j * 1.15, 1.4, class_name(label), CLASS_COLORS[label], size=12, height=.36)
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                share = value / peak
                x, y = left + 1.6 + j * 1.45, 2.38 + i * 1.15
                shape(s, x, y, 1.35, 1.05, blend(share), TOMATO if i == j else None, MSO_SHAPE.ROUNDED_RECTANGLE, .12,
                      2.5)
                text(s, x, y, 1.35, 1.05, [str(int(value))], 30, WHITE if share > .45 else INK, True, "center",
                     middle=True, font=HEAD)
    pill(s, 2.9, 6.03, 7.5, short["kelas"], FOREST, size=17, height=.5)

    # ------------------------------------------------------------ 15. gangguan
    s = slide("Uji gangguan", "Foto uji sengaja digelapkan, diterangkan, dan diburamkan untuk melihat seberapa peka "
              "model terhadap kondisi pemotretan.", 2)
    sample = frame[frame.split == "test"].sort_values("filepath").filepath.iloc[0]   # contoh nyata dari data uji
    small = square(resolve_path(sample), 1.15).resize((size, size), Image.BILINEAR)
    shown = {"darker": ImageEnhance.Brightness(small).enhance(.8),
             "brighter": ImageEnhance.Brightness(small).enhance(1.2),
             "blur": small.filter(ImageFilter.GaussianBlur(1))}
    cells = [("Tanpa gangguan", small, result["accuracy"]["mean"], score)]
    cells += [(SCENARIOS[k], shown[k], v["accuracy"]["mean"], v["macro_f1"]["mean"])
              for k, v in result["robustness"].items()]
    worst = min(cells[1:], key=lambda c: c[3])[3]
    for i, (label, image, accuracy, value) in enumerate(cells):
        left = .6 + i * 3.1
        bad = i > 0 and value == worst and value < score
        card(s, left, 1.4, 2.82, 4.45, MIST, TOMATO if bad else None)
        photo(s, image.resize((600, 600), Image.NEAREST), left + .16, 1.56, 2.5, 2.1)
        text(s, left, 3.78, 2.82, .35, [label], 15, FOREST, True, "center")
        text(s, left, 4.15, 2.82, .75, [num(value)], 40, TOMATO if bad else INK, True, "center", font=HEAD)
        text(s, left, 4.93, 2.82, .3, [f"macro-F1  ·  akurasi {num(accuracy)}"], 12, MUTED, align="center")
        change = value - score
        pill(s, left + .66, 5.32, 1.5, "acuan" if i == 0 else ("+" if change >= 0 else "−") + num(abs(change)),
             WHITE, MUTED if i == 0 else TOMATO if change < 0 else LEAF, 13, .36)
    text(s, .6, 6.05, 12.1, .4, [short["gangguan"]], 19, FOREST, True, "center", font=HEAD)

    # ------------------------------------------------------------ 16. arti angka
    s = slide("Apa arti angkanya", "Ini bagian analisis. Jelaskan tiga angka satu per satu: pembanding warna, "
              "pembanding latar, lalu jarak latih dan validasi.", 2)
    for i, (key, head) in enumerate([("warna", "Lawan model warna"), ("latar", "Latar membocorkan?"),
                                     ("gap", "Overfitting?")]):
        value, caption = short[key]
        left = .6 + i * 4.18
        card(s, left, 1.5, 3.77, 4.7, FOREST if i == 0 else MIST)
        disc(s, left + 1.5, 1.8, .76, str(i + 1), TOMATO, size=24)
        text(s, left + .1, 2.8, 3.57, .45, [head], 18, AMBER if i == 0 else LEAF, True, "center", font=HEAD)
        text(s, left + .05, 3.4, 3.67, .8, [value], 34 if len(value) < 14 else 30, WHITE if i == 0 else INK, True,
             "center", font=HEAD)
        text(s, left + .3, 4.5, 3.17, 1.4, [caption], 16, PALE if i == 0 else MUTED, align="center")

    # ------------------------------------------------------------ 17. deployment
    s = slide("Deployment", "Demo web menjalankan inferensi di browser. Gunakan aplikasi lokal dengan run studi "
              "untuk mendemonstrasikan model yang dibahas.", 2)
    card(s, .6, 1.4, 12.13, 3.15, FOREST)
    for i, color in enumerate((TOMATO, AMBER, "5FA777")):
        shape(s, .9 + i * .3, 1.62, .18, .18, color, kind=MSO_SHAPE.OVAL)
    for i, (head, command) in enumerate([("# Lewat terminal", "python -m src.predict foto.jpg"),
                                         ("# Aplikasi lokal", "python -m src.app")]):
        top = 2.0 + i * 1.2
        text(s, .9, top, 11.5, .32, [head], 14, AMBER, True, font=MONO)
        text(s, .9, top + .36, 11.5, .7, [f"$ {command} \\", f"      --run {run_path(facts)}"], 16, WHITE, font=MONO,
             gap=0)
    for i, (head, body) in enumerate([
            ("Keluaran", "Dugaan kelas, probabilitas, peringatan mutu foto, dan penanda perlu ditinjau."),
            ("Batasan", "Model tidak mengenali apakah objeknya tomat, dan tidak menilai keamanan pangan."),
            ("Demo web", "Inferensi berjalan di browser. Aplikasi lokal tersedia untuk demo.")]):
        left = .6 + i * 4.11
        card(s, left, 4.78, 3.91, 1.62)
        text(s, left + .22, 4.94, 3.5, .35, [head], 17, FOREST, True, font=HEAD)
        text(s, left + .22, 5.36, 3.5, .95, [body], 14, MUTED)

    # ------------------------------------------------------------ 18. keterbatasan
    s = slide("Keterbatasan", "Sebutkan apa adanya. Penguji biasanya bertanya soal jumlah data dan siapa yang memberi "
              "label.", 2)
    items = [item[0].upper() + item[1:] + "." for item in limitations(facts)]
    pitch = min(.98, 4.75 / len(items))
    for i, item in enumerate(items):
        top = 1.36 + i * pitch
        card(s, .6, top, 9.2, pitch - .12)
        disc(s, .8, top + (pitch - .12 - .5) / 2, .5, str(i + 1), TOMATO, size=17)
        text(s, 1.55, top, 8.1, pitch - .12, [item], 17, middle=True)
    photo(s, rotten, 10.05, 1.36, 2.68, pitch * len(items) - .12, 1.4)
    if facts["attested"]:
        text(s, .6, 6.2, 12.1, .35, ["AI Tools: Claude Code (bantuan kode dan penyusunan "
                                     "berkas)."], 13, MUTED)

    # ------------------------------------------------------------ 19. kesimpulan
    s = slide(dark=True, notes="Tutup dengan dua jawaban atas pertanyaan penelitian, lalu buka sesi tanya jawab.")
    photo(s, split_fruit(fresh, rotten, 900, 1650), 9.24, 0, 4.093, 7.5)
    shape(s, 11.272, 0, .028, 7.5, WHITE)
    text(s, .65, .6, 8, .85, ["Kesimpulan"], 44, WHITE, True, font=HEAD)
    for i, line in enumerate([
            f"Seluruh {photos} foto dipakai dalam studi. Sebanyak {development_photos} foto dipakai untuk "
            f"pengembangan dan {test_photos} foto untuk evaluasi akhir.",
            f"{chosen} meraih akurasi {validation_accuracy} pada validasi silang dan {test_accuracy} pada evaluasi akhir.",
            "Berikutnya: uji pada foto kamera yang tidak diolah, tambah lokasi, varietas, dan penilai label."
            if facts["attested"] else "Berikutnya: lebih banyak buah, lokasi, perangkat, dan penilai label."]):
        top = 1.8 + i * 1.35
        disc(s, .7, top + .25, .6, str(i + 1), TOMATO, size=20)
        text(s, 1.55, top, 7.3, 1.15, [line], 19, WHITE, middle=True)
    text(s, .65, 6.1, 8.2, .6, ["Terima kasih. Ada pertanyaan?"], 30, AMBER, True, font=HEAD)
    sign(deck, identity["grup"])
    deck.save(target)
    return len(deck.slides)
