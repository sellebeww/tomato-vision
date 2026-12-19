"""Ubah dataset tomat Khatun dkk. (2023, CC BY 4.0) dari parquet Hugging Face menjadi crop JPEG + manifest.

    uv run --no-project --with pyarrow==16.1.0 --with pillow --with scipy --with numpy python -m src.data_khatun
    (pyarrow sengaja TIDAK dipasang di .venv: bersama TensorFlow dan pandas, model.predict macet)

Masukan (unduh sesuai docs/DATASET.md) di data/eksternal/agml_dl/:
  kualitas_raw.parquet    1.986 foto tomat di meja: Fresh 1.350, Rotten 636  (satu atau beberapa buah)
  kematangan_raw.parquet  1.000 foto tomat di kebun: Immature 500, Mature 500
Keluaran di data/eksternal/khatun_2023/: khatun_crops.zip (tidak masuk git), manifest.csv, README_sumber.md.
Juga: deteksi_cc0.parquet (895 foto rumah kaca CC0 dengan kotak tiap buah) -> data/eksternal/deteksi_cc0/deteksi.zip + kotak.json,
dipakai src.peta_fokus untuk menguji apakah model melihat tomatnya (bukan untuk melatih).

Foto kualitas dipotong otomatis ke area berwarna tomat (meja berwarna netral). Ini heuristik warna, bukan detektor:
jika tidak ada area yang meyakinkan, foto dipakai utuh. Foto kematangan dipakai utuh (buah sudah besar di bingkai).
Kelompok (untuk membagi latih/uji tanpa bocor): blok 12 foto berurutan per label, pendekatan karena ID buah tidak tersedia.
"""
import csv
import hashlib
import io
import zipfile

import numpy as np
from PIL import Image
from scipy import ndimage

from src.config import ROOT_DIR

SRC = ROOT_DIR / "data" / "eksternal" / "agml_dl"
DST = ROOT_DIR / "data" / "eksternal" / "khatun_2023"
BLOCK = 12
MAX_SIDE = 384
LABELS = {"kualitas": {0: "fresh", 1: "rotten"}, "kematangan": {0: "immature", 1: "mature"}}


def tomato_box(image):
    """Kotak persegi di sekitar piksel berwarna tomat (jenuh dan merah-oranye-kuning); None bila tak meyakinkan."""
    small = image.copy()
    small.thumbnail((320, 320))
    hsv = np.asarray(small.convert("HSV")).astype("float32") / 255
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = (sat > 0.45) & (val > 0.2) & ((hue < 0.13) | (hue > 0.94))
    mask = ndimage.binary_opening(mask, iterations=2)
    labelled, count = ndimage.label(mask)
    if count == 0:
        return None
    sizes = ndimage.sum(mask, labelled, range(1, count + 1))
    keep = np.isin(labelled, 1 + np.flatnonzero(sizes >= 0.003 * mask.size))
    if keep.mean() < 0.002:
        return None
    ys, xs = np.where(keep)
    scale = image.width / small.width
    x0, x1, y0, y1 = xs.min() * scale, (xs.max() + 1) * scale, ys.min() * scale, (ys.max() + 1) * scale
    side = min(max(x1 - x0, y1 - y0) * 1.25, image.width, image.height)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = min(max(cx - side / 2, 0), image.width - side)
    top = min(max(cy - side / 2, 0), image.height - side)
    return int(left), int(top), int(left + side), int(top + side)


def export_detection():
    import json
    import pyarrow.parquet as pq
    out = DST.parent / "deteksi_cc0"
    out.mkdir(parents=True, exist_ok=True)
    boxes = {}
    with zipfile.ZipFile(out / "deteksi.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for index, record in enumerate(pq.read_table(SRC / "deteksi_cc0.parquet").to_pylist()):
            image = Image.open(io.BytesIO(record["image"]["bytes"])).convert("RGB")
            buffer = io.BytesIO()
            image.save(buffer, "JPEG", quality=92)
            archive.writestr(f"{index:04d}.jpg", buffer.getvalue())
            boxes[f"{index:04d}.jpg"] = {"size": [image.width, image.height], "bbox_xywh": record["objects"]["bbox"]}
    (out / "kotak.json").write_text(json.dumps(boxes))
    print(f"deteksi CC0: {len(boxes)} foto, {sum(len(b['bbox_xywh']) for b in boxes.values())} kotak")


def main():
    import pyarrow.parquet as pq
    DST.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(DST / "khatun_crops.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for part, names in LABELS.items():
            table = pq.read_table(SRC / f"{part}_raw.parquet").to_pylist()
            seen = {0: 0, 1: 0}
            for index, record in enumerate(table):
                raw = record["image"]["bytes"]
                label = names[record["label"]]
                image = Image.open(io.BytesIO(raw)).convert("RGB")
                box = tomato_box(image) if part == "kualitas" else None
                crop = image.crop(box) if box else image
                crop.thumbnail((MAX_SIDE, MAX_SIDE))
                out = io.BytesIO()
                crop.save(out, "JPEG", quality=90)
                member = f"{part}/{label}/{index:04d}.jpg"
                archive.writestr(member, out.getvalue())
                ordinal = seen[record["label"]]
                seen[record["label"]] += 1
                rows.append({"berkas": member, "bagian": part, "label_asli": label, "kelompok": f"{part}_{label}_{ordinal // BLOCK:03d}",
                             "sha256_asli": hashlib.sha256(raw).hexdigest(), "lebar_asli": image.width, "tinggi_asli": image.height,
                             "potong": "x".join(map(str, box)) if box else "utuh"})
    with open(DST / "manifest.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    cropped = sum(r["potong"] != "utuh" for r in rows if r["bagian"] == "kualitas")
    print(f"{len(rows)} foto; kualitas dipotong otomatis: {cropped}/{sum(r['bagian'] == 'kualitas' for r in rows)}")
    export_detection()


if __name__ == "__main__":
    main()
