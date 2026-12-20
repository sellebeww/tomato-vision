"""Slide presentasi revisi (studi perbandingan model).

Dipanggil oleh scripts.pengumpulan_perbandingan; semua angka dibaca dari artefak studi dan notebook.
"""
import io

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from scripts.pengumpulan_perbandingan import (CRITERIA, DEMO_NAME, DEMO_URL, class_name, limitations, model_label,
                                              num, pct, sign)
from src.config import CLASS_NAMES, resolve_path

FOREST, LEAF, MIST, LINE = "10251C", "2F6B4F", "EFF5EE", "C9D8CC"
TOMATO, AMBER, ROT = "D7392B", "E9A32B", "6B4436"
INK, MUTED, PALE, WHITE = "17211C", "55655B", "C4D6CB", "FFFFFF"
CLASS_COLORS = dict(zip(CLASS_NAMES, (TOMATO, AMBER, ROT)))
HEAD, MONO = "Cambria", "Courier New"
STAGES = ("Masalah", "Data & model", "Hasil")
FAMILY_FILL = {"acuan": "B7C2BB", "klasik": AMBER, "transfer": LEAF, "cnn_dari_nol": "1D2B44"}


def snap(size):
    """Semua ukuran huruf dibulatkan ke satu skala: 12, 14, 16, 20, 24, 32, 44, 64."""
    for limit, value in ((12, 12), (15, 14), (18, 16), (23, 20), (28, 24), (36, 32), (52, 44)):
        if size <= limit:
            return value
    return 64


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



def build_slides(facts, s, content, identity, figure, focus, target):
    from pptx import Presentation
    from pptx.chart.data import CategoryChartData
    from pptx.dml.color import RGBColor
    from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
    from pptx.oxml.ns import qn
    from pptx.util import Inches, Pt

    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)
    rgb = RGBColor.from_string
    frame, demo, tests = facts["frame"], s["demo"], s["tests"]
    group = sorted(frame.group_id.unique())[40]
    hero = {c: resolve_path(frame[(frame.group_id == group) & (frame.label == c)].filepath.iloc[0]) for c in CLASS_NAMES}
    fresh, tired, rotten = (hero[c] for c in CLASS_NAMES)

    # ------------------------------------------------------------ alat gambar
    def shape(sl, left, top, width, height, fill=None, line=None, kind=MSO_SHAPE.RECTANGLE, radius=None, weight=1):
        made = sl.shapes.add_shape(kind, Inches(left), Inches(top), Inches(width), Inches(height))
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

    def card(sl, left, top, width, height, fill=MIST, line=None):
        return shape(sl, left, top, width, height, fill, line, MSO_SHAPE.ROUNDED_RECTANGLE, min(.5, .14 / min(width, height)))

    def text(sl, left, top, width, height, lines, size=18, color=INK, bold=False, align=None, gap=6, middle=False,
             font=None, italic=False, spacing=None):
        box = sl.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
        area = box.text_frame
        area.word_wrap, area.auto_size = True, MSO_AUTO_SIZE.NONE
        area.margin_left = area.margin_right = Inches(.04)
        area.margin_top = area.margin_bottom = 0
        if middle:
            area.vertical_anchor = MSO_ANCHOR.MIDDLE
        for i, line in enumerate(lines):
            p = area.paragraphs[0] if i == 0 else area.add_paragraph()
            p.text, p.space_after = line, Pt(0 if i == len(lines) - 1 else gap)
            p.font.size, p.font.bold, p.font.italic = Pt(snap(size)), bold, italic
            p.font.color.rgb = rgb(color)
            p.font.name = font or "Calibri"
            if spacing:
                p.line_spacing = spacing
            if align:
                p.alignment = {"center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
        return box

    def photo(sl, source, left, top, width, height, zoom=1.0, round_=False, line=None, weight=2.5):
        image = source if isinstance(source, Image.Image) else Image.open(source).convert("RGB")
        crop_w, crop_h = int(image.width / zoom), int(image.height / zoom)
        image = image.crop(((image.width - crop_w) // 2, (image.height - crop_h) // 2,
                            (image.width + crop_w) // 2, (image.height + crop_h) // 2))
        made = sl.shapes.add_picture(stream(ImageOps.fit(image, (int(220 * width), int(220 * height)), Image.LANCZOS)),
                                     Inches(left), Inches(top), Inches(width), Inches(height))
        if round_:
            made.auto_shape_type = MSO_SHAPE.OVAL
        if line:
            made.line.color.rgb, made.line.width = rgb(line), Pt(weight)
        return made

    def figure_image(sl, path, left, top, width=None, height=None):
        """Grafik matplotlib apa adanya (rasio dipertahankan)."""
        with Image.open(path) as image:
            ratio = image.height / image.width
        width = width or height / ratio
        height = height or width * ratio
        data = io.BytesIO(path.read_bytes())
        return sl.shapes.add_picture(data, Inches(left), Inches(top), Inches(width), Inches(height))

    def pill(sl, left, top, width, label, fill, color=WHITE, size=14, height=.4):
        shape(sl, left, top, width, height, fill, kind=MSO_SHAPE.ROUNDED_RECTANGLE, radius=.5)
        text(sl, left, top, width, height, [label], size, color, True, "center", middle=True)

    def disc(sl, left, top, diameter, label, fill=TOMATO, color=WHITE, size=20):
        shape(sl, left, top, diameter, diameter, fill, kind=MSO_SHAPE.OVAL)
        text(sl, left - .1, top, diameter + .2, diameter, [label], size, color, True, "center", middle=True, font=HEAD)

    def tracker(sl, stage):
        left = .6
        for i, (label, path) in enumerate(zip(STAGES, (fresh, tired, rotten))):
            on = i == stage
            diameter = .5 if on else .36
            photo(sl, path, left, 7.1 - diameter / 2, diameter, diameter, 1.9, True, TOMATO if on else LINE,
                  2.25 if on else 1)
            width = 1.45 if i == 1 else 1.0
            text(sl, left + diameter + .08, 6.93, width, .34, [label], 11, INK if on else MUTED, on, middle=True)
            left += diameter + width + .3

    def slide(title=None, notes="", stage=None, dark=False):
        sl = deck.slides.add_slide(deck.slide_layouts[6])
        sl.background.fill.solid()
        sl.background.fill.fore_color.rgb = rgb(FOREST if dark else WHITE)
        if title:
            text(sl, .56, .42, 12.2, .72, [title], 32, WHITE if dark else FOREST, True, middle=True, font=HEAD)
        if stage is not None:
            tracker(sl, stage)
            text(sl, 8.0, 6.93, 4.15, .34, [f"Tomato Vision  ·  {identity['grup']}"], 11, MUTED, align="right", middle=True)
        if len(deck.slides) > 1 and not dark:
            text(sl, 12.25, 6.93, .55, .34, [str(len(deck.slides))], 12, MUTED, True, "right", middle=True)
        sl.notes_slide.notes_text_frame.text = notes
        element = sl._element.makeelement(qn("p:transition"), {"spd": "med"})
        element.append(element.makeelement(qn("p:fade"), {}))
        sl._element.find(qn("p:clrMapOvr")).addnext(element)
        return sl

    def table(sl, headers, rows, left, top, widths, size=13, row=.4, highlight=None):
        made = sl.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(sum(widths)),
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
                marked = highlight is not None and r - 1 == highlight
                cell.fill.fore_color.rgb = rgb(FOREST if r == 0 else "FBE3DF" if marked else MIST if r % 2 else WHITE)
                font = cell.text_frame.paragraphs[0].font
                font.name = "Calibri"
                font.size, font.bold, font.color.rgb = Pt(snap(size)), r == 0 or marked, rgb(WHITE if r == 0 else INK)

    def bar_chart(sl, categories, values, colors, labels, left, top, width, height, size=12, maximum=1.0):
        data = CategoryChartData()
        data.categories = categories
        data.add_series("Skor", values)
        made = sl.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(left), Inches(top), Inches(width), Inches(height),
                                   data).chart
        made.has_legend = made.has_title = False
        made.font.size, made.font.color.rgb = Pt(snap(size)), rgb(INK)
        made.category_axis.reverse_order = True
        made.category_axis.format.line.color.rgb = rgb(LINE)
        made.value_axis.visible = False
        made.value_axis.has_major_gridlines = False
        made.value_axis.minimum_scale, made.value_axis.maximum_scale = 0, maximum
        made.plots[0].gap_width = 35
        for i, (color, label) in enumerate(zip(colors, labels)):
            point = made.series[0].points[i]
            point.format.fill.solid()
            point.format.fill.fore_color.rgb = rgb(color)
            data_label = point.data_label
            data_label.text_frame.text = label
            data_label.position = XL_LABEL_POSITION.OUTSIDE_END
            run = data_label.text_frame.paragraphs[0].runs[0].font
            run.size, run.bold, run.color.rgb = Pt(snap(size)), True, rgb(INK)
        return made

    # ------------------------------------------------------------ 1. sampul
    sl = slide(dark=True, notes="Selamat pagi. Kami mempresentasikan Tomato Vision: perbandingan model untuk menilai "
                                "kesegaran tomat dari foto. Perkenalkan anggota kelompok.")
    photo(sl, split_fruit(fresh, rotten, 1500, 1650), 6.5, 0, 6.833, 7.5)
    shape(sl, 9.903, 0, .028, 7.5, WHITE)
    pill(sl, 8.35, 6.6, 1.25, "SEGAR", TOMATO)
    pill(sl, 10.25, 6.6, 1.25, "BUSUK", ROT)
    text(sl, .7, .75, 5.6, .35, ["IS794 DEEP LEARNING  ·  " + identity["tahap"]], 12, AMBER, True)
    text(sl, .65, 1.25, 5.8, 2.1, ["Tomato", "Vision"], 66, WHITE, True, gap=0, font=HEAD, spacing=.9)
    text(sl, .7, 3.45, 5.5, 1.0, ["Perbandingan fitur klasik, CNN dari nol, dan transfer learning untuk kesegaran tomat"],
         19, PALE)
    text(sl, .7, 4.75, 5.4, .35, [f"{identity['grup']}  |  Kelas {identity['kelas']}"], 15, WHITE, True)
    text(sl, .7, 5.18, 5.4, 1.9, identity["anggota"], 14, PALE, gap=3)

    # ------------------------------------------------------------ 2. tiga kondisi
    sl = slide("Tiga kondisi yang dibedakan", "Kesegaran biasanya dinilai dengan mata. Kami membaginya menjadi tiga "
               "kondisi dengan kriteria tertulis. Tiga foto ini berasal dari satu buah yang sama.", 0)
    for i, label in enumerate(CLASS_NAMES):
        left = .6 + i * 4.18
        photo(sl, hero[label], left, 1.35, 3.77, 4.35, 1.35)
        pill(sl, left + .75, 5.47, 2.27, class_name(label).upper(), CLASS_COLORS[label], size=16, height=.46)
        text(sl, left, 6.05, 3.77, .6, [CRITERIA[label]], 16, MUTED, align="center", middle=True)
        if i < 2:
            shape(sl, left + 3.84, 3.3, .27, .4, AMBER, kind=MSO_SHAPE.CHEVRON)

    # ------------------------------------------------------------ 3. pertanyaan
    sl = slide("Dua pertanyaan penelitian", "Versi awal hanya menguji CNN dari nol. Proyek akhir ini membandingkan tiga keluarga "
               "model dan menguji apakah hasilnya bertahan di foto tomat dari sumber lain.", 0)
    for i, (head, question) in enumerate([
            ("Keluarga model", "Model mana yang paling baik membedakan segar, tidak segar, dan busuk dari 300 foto, bila "
                               "foto satu buah selalu berada di satu fold?"),
            ("Sumber lain", "Seberapa jauh hasilnya bertahan pada foto tomat dari dataset pihak lain yang tidak ikut "
                            "dilatih?")]):
        top = 1.35 + i * 2.75
        card(sl, .6, top, 7.8, 2.55)
        text(sl, .85, top, 1.2, 2.55, [str(i + 1)], 88, TOMATO, True, "center", middle=True, font=HEAD)
        text(sl, 2.35, top + .34, 5.7, .35, [head.upper()], 15, LEAF, True)
        text(sl, 2.35, top + .85, 5.75, 1.55, [question], 23)
    photo(sl, tired, 8.6, 1.35, 4.13, 5.3, 1.2)

    # ------------------------------------------------------------ 4. studi terdahulu
    sl = slide("Studi terdahulu", "Angka karya lain tidak dibandingkan langsung karena data dan protokolnya berbeda.", 0)
    related = next(b for b in content["Literature Study"] if b[0] == "table")[2]
    ours = ["Proyek ini", "Tomato Vision", "21 model, backbone beku, label himpunan",
            "Fold per buah, uji ke sumber lain, peta fokus dinilai kuantitatif"]
    for i, (ref, work, method, relation) in enumerate([*related, ours]):
        left, top, mine = .6 + (i % 4) * 3.07, 1.35 + (i // 4) * 2.73, i == len(related)
        card(sl, left, top, 2.92, 2.57, FOREST if mine else MIST)
        text(sl, left + .16, top + .14, 2.6, .35, [ref], 20, AMBER if mine else TOMATO, True, font=HEAD)
        text(sl, left + .16, top + .52, 2.6, .45, [work], 12, PALE if mine else MUTED)
        text(sl, left + .16, top + .92, 2.65, .55, [method], 15, WHITE if mine else INK, True)
        text(sl, left + .16, top + 1.5, 2.65, 1.0, [relation], 13, PALE if mine else MUTED)

    # ------------------------------------------------------------ 5. data
    sl = slide("Data: foto sendiri dan tiga dataset publik", content["Data Acquisition"][0][1][len("1. Pengumpulan data. "):], 1)
    for i, (value, caption) in enumerate([("300", "foto sendiri, 100 buah × 3 kondisi"),
                                          (f"{s['n_external']:,}".replace(",", "."),
                                           "gambar publik ikut melatih"),
                                          ("895", "foto CC0 hanya untuk menguji peta fokus")]):
        top = 1.35 + i * 1.8
        text(sl, .6, top, 3.7, 1.05, [value], 64, TOMATO, True, font=HEAD)
        text(sl, .64, top + 1.05, 3.6, .5, [caption], 14, MUTED)
    sources = next(b for b in content["Data Acquisition"] if b[0] == "table")
    table(sl, sources[1], sources[2], 4.4, 1.35, [3.4, 1.9, 1.6, 1.43], 14, .7)
    card(sl, 4.4, 5.72, 8.33, .93)
    text(sl, 4.6, 5.72, 7.95, .93, ["Asal 300 foto sendiri belum terverifikasi (menurut pemilik: iPhone lalu diolah AI). "
                                  "Gambar publik dibaca dari cermin Hugging Face dan tidak disebut foto tim."], 14, MUTED, middle=True)

    # ------------------------------------------------------------ 6. label himpunan
    sl = slide("Label sebagai himpunan", "Dataset lain tidak memakai skala tiga tingkat. “Rotten” di dataset Khatun "
               "ternyata campuran tomat keriput dan berjamur, jadi ia boleh berarti tidak segar atau busuk. Model memilih "
               "sendiri lewat EM, bukan kami paksa ke satu kelas.", 1)
    rows = next(b for b in content["Data Acquisition"] if b[0] == "table" and b[1][0] == "Dataset")[2]
    for i, (dataset, original, allowed) in enumerate(rows):
        top = 1.35 + i * 1.08
        card(sl, .6, top, 3.3, .98)
        text(sl, .78, top, 3.0, .98, [dataset, original], 15, INK, gap=2, middle=True)
        shape(sl, 4.05, top + .31, .45, .36, AMBER, kind=MSO_SHAPE.RIGHT_ARROW)
        inside = allowed[allowed.index("{") + 1:allowed.index("}")].split(", ")
        kinds = [c for c in CLASS_NAMES if class_name(c) in inside]   # "segar" bukan bagian dari "tidak segar"
        width = (3.75 - .1 * (len(kinds) - 1)) / len(kinds)
        for j, c in enumerate(kinds):
            pill(sl, 4.65 + j * (width + .1), top + .14, width, class_name(c), CLASS_COLORS[c], size=15, height=.7)
    card(sl, 8.6, 1.35, 4.13, 5.3, FOREST)
    text(sl, 8.85, 1.55, 3.7, .45, ["Cara melatih (EM)"], 22, AMBER, True, font=HEAD)
    for i, step in enumerate(["Bobot gambar “Rotten” dibagi ke tidak segar dan busuk.",
                              "Model dilatih, lalu menilai gambar itu lagi.",
                              "Pembagian bobot mengikuti peluang model; diulang 4 kali."]):
        top = 2.2 + i * 1.12
        disc(sl, 8.85, top + .24, .5, str(i + 1), TOMATO, size=17)
        text(sl, 9.5, top, 3.05, 1.0, [step], 16, WHITE, middle=True)
    card(sl, 8.85, 5.63, 3.63, .82, "1D3A2B")
    text(sl, 9.0, 5.63, 3.35, .82, ["Gambar publik berbobot 0,3; foto sendiri 1."], 15, PALE, middle=True)

    # ------------------------------------------------------------ 7. mutu foto
    sl = slide("Mutu foto per kelas", "EDA mutu foto dari notebook. Bila satu kelas difoto jauh lebih terang atau buram, "
               "model bisa memakai jalan pintas.", 1)
    quality = next(b for b in content["Data Acquisition"] if b[0] == "table" and b[1][0] == "Kelas")
    table(sl, quality[1], quality[2], .6, 1.35, [2.53, 2.4, 2.4, 2.4, 2.4], 18, .62)
    similarity = s["similarity"]
    for i, (value, caption) in enumerate([
            (pct(similarity["within"]), "median piksel nyaris sama antar tiga kondisi satu buah"),
            (pct(similarity["between"]), "median piksel nyaris sama antar buah berbeda")]):
        left = .6 + i * 4.11
        card(sl, left, 4.1, 3.91, 2.55)
        text(sl, left, 4.35, 3.91, 1.2, [value], 66, TOMATO if i == 0 else LEAF, True, "center", middle=True, font=HEAD)
        text(sl, left + .25, 5.65, 3.41, .75, [caption], 15, MUTED, align="center")
    card(sl, 8.82, 4.1, 3.91, 2.55, FOREST)
    text(sl, 9.1, 4.1, 3.35, 2.55, ["Tiga kondisi satu buah sangat mirip: model bisa belajar jejak pengolahan."], 22,
         WHITE, True, middle=True, font=HEAD)

    # ------------------------------------------------------------ 8. alur
    sl = slide("Alur penelitian", "Kotak merah adalah dua keputusan yang aturannya ditulis sebelum dijalankan: aturan "
               "pilih model dan kriteria pemenang data eksternal.", 1)
    steps = ["300 foto sendiri 100 buah × 3", "Cek hash, label, kemiripan", "Fold per buah 5 lipatan × 3",
             "21 model: klasik, CNN, TL", "Aturan pilih (tertulis awal)", "+ 3 dataset publik label himpunan",
             "Uji lintas sumber & sumber baru", "Peta fokus 895 foto CC0", "Kalibrasi & perlu tinjauan",
             "Demo web (browser)"]
    for i, step in enumerate(steps):
        left, top, marked = .6 + (i % 5) * 2.48, 1.35 + (i // 5) * 2.75, i in (4, 6)
        card(sl, left, top, 2.21, 2.55, TOMATO if marked else FOREST)
        text(sl, left, top + .2, 2.21, .8, [str(i + 1)], 44, WHITE if marked else AMBER, True, "center", middle=True, font=HEAD)
        text(sl, left + .14, top + 1.1, 1.93, 1.25, [step], 18, WHITE, True, "center", middle=True)
        if i % 5 < 4:
            shape(sl, left + 2.26, top + 1.1, .17, .34, AMBER, kind=MSO_SHAPE.CHEVRON)

    # ------------------------------------------------------------ 9. model
    sl = slide("21 model dalam tiga keluarga",
               next(b[1] for b in content["Methodology"] if b[0] == "p" and b[1].startswith("Validasi silang")), 1)
    families = next(b for b in content["Methodology"] if b[0] == "table")[2]
    for i, (family, models, count) in enumerate(families):
        left = .6 + i * 3.07
        key = {"Acuan": "acuan", "Klasik": "klasik", "CNN dari nol": "cnn_dari_nol", "Transfer learning": "transfer"}[family]
        card(sl, left, 1.35, 2.92, 3.95)
        shape(sl, left + .16, 1.53, .55, .14, FAMILY_FILL[key])
        text(sl, left + .16, 1.8, 2.65, .45, [family], 20, FOREST, True, font=HEAD)
        text(sl, left + .16, 2.3, 2.65, 1.0, [count], 64, TOMATO, True, font=HEAD)
        text(sl, left + .16, 3.45, 2.65, 1.75, [models], 15, MUTED)
    for i, line in enumerate(["Validasi silang per buah: 5 lipatan × 3 pengacakan.",
                              "Hiperparameter ditulis sebelum dijalankan, tanpa tuning.",
                              "Seri dalam 1 simpangan baku → log loss lebih rendah, lalu model lebih kecil."]):
        left = .6 + i * 4.11
        card(sl, left, 5.5, 3.91, 1.15)
        disc(sl, left + .18, 5.82, .5, "✓", LEAF, size=17)
        text(sl, left + .85, 5.5, 2.95, 1.15, [line], 15, middle=True)

    # ------------------------------------------------------------ 9b. desain CNN, kurva, optimasi
    sl = slide("CNN dari nol: desain, training, optimasi",
               "4 blok Conv2D 3×3 + BatchNorm + ReLU + MaxPool, GlobalAveragePooling, Dense 128 + Dropout 0,5, softmax 3. "
               "Adam 0,001, sparse categorical cross-entropy, batch 16, early stopping.", 1)
    card(sl, .6, 1.3, 12.13, .95, FOREST)
    text(sl, .85, 1.3, 11.65, .95, ["Input 128×128×3 → [Conv 3×3 → BN → ReLU → MaxPool] × 4 (32–256 filter) → GAP → "
                                    "Dense 128 + Dropout 0,5 → Dense 3 softmax  ·  Adam 0,001 · cross-entropy · batch 16"],
         17, WHITE, True, "center", middle=True)
    figure_image(sl, figure / "kurva_cnn.png", .6, 2.4, width=12.13)

    sl = slide("CNN dari nol: optimasi", "Momentum BatchNorm 0,9 yang paling berpengaruh; augmentasi hanya menambah sedikit.", 1)
    optimasi = next(b for b in content["Evaluation"] if b[0] == "table" and b[1][0] == "Teknik")
    table(sl, optimasi[1], optimasi[2], .6, 1.3, [3.0, 4.13, 2.4, 2.6], 13, .72)   # 6 baris: harus di atas footer

    # ------------------------------------------------------------ 10. hasil CV
    results = facts["comparison"]["results"]
    best = sorted(results.items(), key=lambda kv: -kv[1]["macro_f1"])
    picked = [(n, r) for n, r in best if r["family"] == "transfer"][:5]
    picked += [("cnn_baseline_augmented", results["cnn_baseline_augmented"]), ("cnn_baseline", results["cnn_baseline"])]
    picked += [max(((n, r) for n, r in best if r["family"] == "klasik"), key=lambda t: t[1]["macro_f1"])]
    picked += [("latar_saja", results["latar_saja"]), ("mayoritas", results["mayoritas"])]
    bars = [(DEMO_NAME, demo["macro_f1"], TOMATO)] + [(model_label(n), r["macro_f1"], FAMILY_FILL[r["family"]])
                                                      for n, r in picked]
    sl = slide("Hasil validasi silang (300 foto)", "Transfer learning unggul jelas. Lima model teratas berselisih kurang "
               "dari satu simpangan baku, jadi urutannya bukan bukti peringkat.", 2)
    bar_chart(sl, [b[0] for b in bars], [b[1] for b in bars], [b[2] for b in bars], [num(b[1]) for b in bars],
              .5, 1.25, 9.0, 5.45, 13)
    card(sl, 9.7, 1.35, 3.03, 5.3, FOREST)
    text(sl, 9.7, 1.65, 3.03, .9, [num(s["top"]["macro_f1"])], 50, WHITE, True, "center", font=HEAD)
    text(sl, 9.85, 2.55, 2.73, .7, [f"tertinggi: {s['top_name']}"], 13, PALE, align="center")
    text(sl, 9.7, 3.45, 3.03, .9, [num(s["cnn_aug"]["macro_f1"])], 40, AMBER, True, "center", font=HEAD)
    text(sl, 9.85, 4.3, 2.73, .5, ["CNN dari nol terbaik"], 13, PALE, align="center")
    text(sl, 9.7, 4.85, 3.03, .9, [num(s["classic"]["macro_f1"])], 40, AMBER, True, "center", font=HEAD)
    text(sl, 9.85, 5.85, 2.73, .5, ["klasik terbaik"], 13, PALE, align="center")

    # ------------------------------------------------------------ 11. confusion matrix
    sl = slide("Model demo pada foto sendiri", f"Prediksi out-of-fold model demo, jumlah {demo['repeats']} pengacakan. "
               "Busuk paling mudah, segar dan tidak segar paling sering tertukar.", 2)
    blend = lambda share: "".join(f"{round(a + (b - a) * share):02X}" for a, b in zip(bytes.fromhex(MIST), bytes.fromhex(FOREST)))
    matrix, peak = demo["confusion"], max(max(r) for r in demo["confusion"])
    text(sl, .6, 1.35, 1.45, .42, ["label ↓  tebakan →"], 11, MUTED, align="right", middle=True)
    for j, label in enumerate(CLASS_NAMES):
        pill(sl, 2.2 + j * 1.6, 1.35, 1.5, class_name(label), CLASS_COLORS[label], size=13, height=.42)
        pill(sl, .6, 2.45 + j * 1.6, 1.45, class_name(label), CLASS_COLORS[label], size=13, height=.42)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            share = value / peak
            x, y = 2.2 + j * 1.6, 1.9 + i * 1.6
            shape(sl, x, y, 1.5, 1.52, blend(share), TOMATO if i == j else None, MSO_SHAPE.ROUNDED_RECTANGLE, .1, 2.5)
            text(sl, x, y, 1.5, 1.52, [str(int(value))], 36, WHITE if share > .45 else INK, True, "center", middle=True,
                 font=HEAD)
    rows = next(b for b in content["Evaluation"] if b[0] == "table" and b[1][0] == "Kelas")
    table(sl, rows[1], rows[2], 7.4, 1.35, [1.9, 1.15, 1.15, 1.13], 16, .6)
    for i, (value, caption) in enumerate([(num(demo["macro_f1"]), "macro-F1 (± " + num(demo["sd"]) + " antar fold)"),
                                          (pct(s["review"]["accepted_accuracy"]),
                                           f"akurasi pada {pct(s['review']['coverage'])} foto yang tidak perlu ditinjau")]):
        left = 7.4 + i * 2.72
        card(sl, left, 3.98, 2.61, 2.67)
        text(sl, left, 4.25, 2.61, 1.1, [value], 44, TOMATO, True, "center", middle=True, font=HEAD)
        text(sl, left + .15, 5.5, 2.31, .95, [caption], 15, MUTED, align="center")

    # ------------------------------------------------------------ 12. sumber lain
    sl = slide("Bertahan di foto sumber lain?", "Kolom pertama: model hanya dari 300 foto sendiri. Kolom kedua: dilatih "
               "tanpa sumber itu, jadi sumbernya benar-benar baru. Kolom ketiga: model demo yang sudah melihat contoh "
               "dari sumber itu (gambar ujinya tetap tidak ikut latih).", 2)
    data = CategoryChartData()
    data.categories = [f"{t['uji']} (n={t['n']:,})".replace(",", ".") for t in tests.values()]
    series = [("hanya_foto_sendiri", "hanya 300 foto sendiri", "B7C2BB"),
              ("sumber_baru", "sumber baru (dilatih tanpa sumber itu)", AMBER),
              ("model_akhir", "model demo (semua sumber)", TOMATO)]
    for key, name, _ in series:
        data.add_series(name, [round(t[key] * 100) for t in tests.values()])
    chart = sl.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(.5), Inches(1.25), Inches(8.3), Inches(5.45),
                                data).chart
    chart.has_title, chart.has_legend = False, True
    chart.legend.position, chart.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False
    chart.font.size, chart.font.color.rgb = Pt(14), rgb(INK)
    chart.value_axis.visible, chart.value_axis.has_major_gridlines = False, False
    chart.value_axis.minimum_scale, chart.value_axis.maximum_scale = 0, 108
    chart.plots[0].gap_width, chart.plots[0].overlap = 60, 0
    chart.plots[0].has_data_labels = True
    chart.plots[0].data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    for made, (_, _, color) in zip(chart.series, series):
        made.format.fill.solid()
        made.format.fill.fore_color.rgb = rgb(color)
    roboflow, kebun = tests["Crop tomat busuk dari Roboflow"], tests["Tomat kebun yang sehat"]
    for i, (value, caption, color) in enumerate([
            (pct(kebun["hanya_foto_sendiri"]), "tomat kebun sehat lolos bila hanya foto sendiri", TOMATO),
            (pct(roboflow["sumber_baru"]), "crop busuk Roboflow bila sumbernya baru", TOMATO),
            (f"{num(s['own']['cv_macro_f1'])} → {num(s['winner']['cv_macro_f1'])}", "harga: macro-F1 foto sendiri", LEAF)]):
        card(sl, 9.05, 1.35 + i * 1.8, 3.68, 1.7)
        text(sl, 9.05, 1.45 + i * 1.8, 3.68, .8, [value], 36, color, True, "center", middle=True, font=HEAD)
        text(sl, 9.2, 2.32 + i * 1.8, 3.38, .65, [caption], 14, MUTED, align="center")

    # ------------------------------------------------------------ 13. peta fokus
    fx = s["focus"]
    sl = slide("Apakah model melihat tomatnya?", "Peta fokus menutup tiap sel 5×5 dan mengukur turunnya peluang. Pada 895 "
               "foto berkotak, sel terpenting jatuh di dalam tomat hanya sedikit lebih sering daripada tebakan acak.", 2)
    for i, item in enumerate(focus):
        left = .6 + i * 4.11
        text(sl, left, 1.3, 3.91, .4, [f"label {class_name(item['label'])}  ·  prediksi "
                                       f"{class_name(item['prediksi'])} ({pct(item['peluang'])})"], 14, FOREST, True, "center")
        sl.shapes.add_picture(str(figure / f"fokus_{i}.png"), Inches(left), Inches(1.75), Inches(3.91), Inches(2.93))
    for i, (value, caption, color) in enumerate([(pct(fx["hit_rate"]), "sel terpenting di dalam tomat", TOMATO),
                                                 (pct(fx["peluang_acak"]), "tebakan acak", MUTED)]):
        left = .6 + i * 3.05
        card(sl, left, 4.9, 2.9, 1.75)
        text(sl, left, 5.0, 2.9, .9, [value], 44, color, True, "center", middle=True, font=HEAD)
        text(sl, left + .1, 6.02, 2.7, .5, [caption], 14, MUTED, align="center")
    card(sl, 6.7, 4.9, 6.03, 1.75, FOREST)
    text(sl, 6.95, 4.9, 5.55, 1.75, ["Tipis di atas acak: peta ini alat telaah, bukan bukti model memahami tomat. "
                                     "Ditampilkan apa adanya di situs."], 18, WHITE, middle=True)

    # ------------------------------------------------------------ 14. ketahanan dan blok Khatun
    sl = slide("Uji gangguan dan uji kembaran", "Kiri: foto uji digelapkan, diterangkan, diburamkan (notebook No. 6). "
               "Kanan: foto uji Khatun yang punya kembaran mirip di data latih dibuang; skornya tetap.", 2)
    sample = Image.open(fresh).convert("RGB")
    sample = ImageOps.fit(sample, (400, 400))
    views = [("tanpa gangguan", sample), ("lebih gelap", ImageEnhance.Brightness(sample).enhance(.8)),
             ("lebih terang", ImageEnhance.Brightness(sample).enhance(1.2)), ("buram", sample.filter(ImageFilter.GaussianBlur(2)))]
    for i, (name, image) in enumerate(views):
        left = .6 + i * 1.75
        photo(sl, image, left, 1.35, 1.6, 2.1)
        text(sl, left, 3.52, 1.6, .35, [name], 13, FOREST, True, "center")
        value = s["robust"][name]
        text(sl, left, 3.9, 1.6, .6, [num(value)], 30, TOMATO if name == s["worst"] else INK, True, "center", font=HEAD)
    text(sl, .6, 4.55, 6.9, .4, ["macro-F1 validasi silang per buah (MobileNetV2 + regresi logistik)"], 12, MUTED)
    twins = next(b for b in content["Evaluation"] if b[0] == "table" and b[1][0] == "Ambang kosinus")
    table(sl, ["Ambang", "Meja n", "Akurasi", "Kebun n", "Lolos"], twins[2], 7.75, 1.35, [1.1, .9, 1.08, .9, 1.0], 14, .56)
    for i, (left, width, line) in enumerate([
            (.6, 4.3, f"Gangguan paling berat: {s['worst']} (turun {num(s['drop'])})."),
            (5.1, 7.63, "Dataset Khatun tidak punya ID buah; blok 12 foto dipakai sebagai kelompok. Uji kembaran "
                        "menunjukkan optimisme dari pendekatan ini kecil.")]):
        card(sl, left, 5.2, width, 1.45, FOREST if i == 0 else MIST)
        text(sl, left + .25, 5.2, width - .5, 1.45, [line], 18, WHITE if i == 0 else INK, i == 0, middle=True)

    # ------------------------------------------------------------ 15. deployment
    info = facts["model_info"]
    sl = slide("Deployment: model berjalan di browser", f"Buka {DEMO_URL}. Foto tidak diunggah ke server.", 2)
    card(sl, .6, 1.35, 12.13, 2.8, FOREST)
    for i, color in enumerate((TOMATO, AMBER, "5FA777")):
        shape(sl, .9 + i * .3, 1.62, .18, .18, color, kind=MSO_SHAPE.OVAL)
    text(sl, .9, 2.0, 11.5, .4, ["# Demo web (tanpa instalasi)"], 14, AMBER, True, font=MONO)
    text(sl, .9, 2.38, 11.5, .4, [DEMO_URL], 17, WHITE, font=MONO)
    text(sl, .9, 2.95, 11.5, .4, ["# Lokal (model Keras yang sama)"], 14, AMBER, True, font=MONO)
    text(sl, .9, 3.33, 11.5, .4, ["$ python -m src.predict foto.jpg     $ python -m src.app"], 17, WHITE, font=MONO)
    for i, (head, body) in enumerate([
            ("Keluaran", "Dugaan kelas, probabilitas, indeks kesegaran 0–100, peta fokus, penanda perlu tinjauan."),
            ("Ukuran", f"{info['weights_mb']:.2f}".replace(".", ",") + " MB bobot, "
             + f"{info['parameters']:,}".replace(",", ".") + " parameter; JS = Keras (selisih < 1e-5)."),
            ("Batasan", "Bukan detektor tomat, bukan penilaian keamanan pangan, production_ready: false.")]):
        left = .6 + i * 4.11
        card(sl, left, 4.35, 3.91, 2.3)
        text(sl, left + .22, 4.55, 3.5, .4, [head], 21, FOREST, True, font=HEAD)
        text(sl, left + .22, 5.1, 3.5, 1.45, [body], 17, MUTED)

    # ------------------------------------------------------------ 16. keterbatasan
    sl = slide("Keterbatasan", "Sebutkan apa adanya, terutama asal foto dan kemiripan tiga foto satu buah.", 2)
    items = [item[0].upper() + item[1:] + "." for item in limitations(s)]
    pitch = 5.42 / len(items)
    for i, item in enumerate(items):
        top = 1.35 + i * pitch
        card(sl, .6, top, 9.2, pitch - .12)
        disc(sl, .8, top + (pitch - .12 - .5) / 2, .5, str(i + 1), TOMATO, size=17)
        text(sl, 1.55, top, 8.1, pitch - .12, [item], 15, middle=True)
    photo(sl, rotten, 10.05, 1.35, 2.68, pitch * len(items) - .12, 1.4)

    # ------------------------------------------------------------ 17. kesimpulan
    sl = slide(dark=True, notes="Tutup dengan jawaban dua pertanyaan, lalu buka tanya jawab.")
    photo(sl, split_fruit(fresh, rotten, 900, 1650), 9.24, 0, 4.093, 7.5)
    shape(sl, 11.272, 0, .028, 7.5, WHITE)
    text(sl, .65, .6, 8, .85, ["Kesimpulan"], 44, WHITE, True, font=HEAD)
    for i, line in enumerate([
            f"Transfer learning dengan backbone beku paling baik ({num(s['top']['macro_f1'])}); CNN dari nol "
            f"{num(s['cnn_aug']['macro_f1'])} (dari {num(s['cnn_plain']['macro_f1'])} ke {num(s['cnn_bn']['macro_f1'])} cukup dengan "
            f"momentum BatchNorm 0,9); klasik {num(s['classic']['macro_f1'])}.",
            f"Foto sendiri saja tidak cukup untuk sumber lain; dengan data publik berlabel himpunan, foto meja "
            f"{pct(tests['Foto meja dari pihak lain']['model_akhir'])} dan tomat kebun {pct(kebun['model_akhir'])}.",
            "Berikutnya: foto kamera asli dengan penilai kedua, dan uji pada sumber yang belum pernah dilihat."]):
        top = 1.75 + i * 1.4
        card(sl, .65, top, 8.25, 1.22, "1D3A2B")
        disc(sl, .85, top + .31, .6, str(i + 1), TOMATO, size=20)
        text(sl, 1.7, top, 7.0, 1.22, [line], 18, WHITE, middle=True)
    text(sl, .65, 6.1, 8.2, .6, ["Terima kasih. Ada pertanyaan?"], 30, AMBER, True, font=HEAD)
    sign(deck, identity["grup"])
    deck.save(target)
    return len(deck.slides)
