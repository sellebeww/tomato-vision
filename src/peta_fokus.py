"""Peta fokus (occlusion) dan uji "apakah model melihat tomatnya?" pada foto rumah kaca dengan kotak tiap buah.

    python -m src.peta_fokus          # -> peta_fokus.json + tests/fixtures/focus_parity.json

Peta fokus: tiap sel grid x grid ditutup abu-abu bergantian; nilai sel = penurunan probabilitas kelas yang diprediksi
(setelah kalibrasi suhu). Positif = sel itu menopang dugaan. Algoritma sama dengan focusMap() di site/tomato-core.js.

Uji (Pointing Game, Zhang dkk. 2018): sel dengan nilai tertinggi harus jatuh di dalam salah satu kotak tomat.
  data   : 895 foto rumah kaca CC0 (src.data_khatun export_detection), 4.930 kotak; TIDAK dipakai melatih apa pun
  tolok  : peluang acak = rerata porsi sel isi gambar yang berada di dalam kotak, per gambar
  ukuran : hit rate, dan porsi nilai positif peta yang jatuh di dalam kotak, keduanya dengan selang kepercayaan bootstrap per gambar
Catatan: model dilatih pada tomat tunggal/dekat; foto rumah kaca berisi banyak buah, daun, dan latar rumit, jadi ini uji keras.
"""
import io
import json
import zipfile

import numpy as np

from src.artifacts import atomic_json
from src.config import CLASS_NAMES, ROOT_DIR
from src.evaluate import freshness_index, temperature_scale  # noqa: F401  (freshness_index diekspor ulang untuk tes)
from src.perbandingan_model import OUT
from src.preprocessing import load_image

GRID = 5
SIZE = 224
GRAY = 127 / 255
DETECTION = ROOT_DIR / "data" / "eksternal" / "deteksi_cc0"
FIXTURE = ROOT_DIR / "tests" / "fixtures" / "focus_parity.json"


def focus_drops(model, tensors, temperature, grid=GRID, batch=64):
    """tensors: (n, 224, 224, 3) di [0,1]. -> (drops (n, grid, grid), kelas prediksi (n,), probabilitas dasar (n,))."""
    edges = np.round(np.arange(grid + 1) * SIZE / grid).astype(int)
    drops, targets, bases = [], [], []
    for x in tensors:
        views = np.repeat(x[None], 1 + grid * grid, axis=0)
        for cy in range(grid):
            for cx in range(grid):
                views[1 + cy * grid + cx, edges[cy]:edges[cy + 1], edges[cx]:edges[cx + 1]] = GRAY
        probs = temperature_scale(model.predict(views, batch_size=batch, verbose=0), temperature)
        target = int(probs[0].argmax())
        drops.append((probs[0, target] - probs[1:, target]).reshape(grid, grid))
        targets.append(target), bases.append(float(probs[0, target]))
    return np.array(drops), np.array(targets), np.array(bases)


def letterbox_boxes(width, height, boxes_xywh):
    """Kotak (x, y, w, h) gambar asli -> koordinat tensor 224 (gaya ImageOps.pad) + kotak isi gambar."""
    scale = SIZE / max(width, height)
    new_w, new_h = round(width * scale), round(height * scale)
    off_x, off_y = (SIZE - new_w) // 2, (SIZE - new_h) // 2
    mapped = [(off_x + x * scale, off_y + y * scale, off_x + (x + w) * scale, off_y + (y + h) * scale) for x, y, w, h in boxes_xywh]
    return mapped, (off_x, off_y, off_x + new_w, off_y + new_h)


def cell_masks(boxes, content, grid=GRID):
    """-> (di dalam kotak (grid, grid), isi gambar (grid, grid)) berdasarkan titik tengah sel."""
    centers = (np.arange(grid) + 0.5) * SIZE / grid
    cx, cy = np.meshgrid(centers, centers)
    inside_content = (cx >= content[0]) & (cx < content[2]) & (cy >= content[1]) & (cy < content[3])
    inside = np.zeros_like(inside_content)
    for x0, y0, x1, y1 in boxes:
        inside |= (cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1)
    return inside & inside_content, inside_content


def score(drops, boxes_mask, content_mask):
    """Hit (sel tertinggi di kotak), peluang acak, porsi massa positif di kotak, porsi sel kotak (tolok massa)."""
    masked = np.where(content_mask, drops, -np.inf)
    hit = bool(boxes_mask.flat[masked.argmax()])
    chance = float(boxes_mask[content_mask].mean())
    positive = np.where(content_mask, np.clip(drops, 0, None), 0)
    mass = float(positive[boxes_mask].sum() / positive.sum()) if positive.sum() > 0 else np.nan
    return hit, chance, mass


def bootstrap(values, rng, repeats=2000):
    values = np.asarray(values, float)
    values = values[~np.isnan(values)]
    means = [rng.choice(values, len(values)).mean() for _ in range(repeats)]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main():
    import tensorflow as tf
    run = OUT / "final"
    meta = json.loads((run / "run.json").read_text())
    model = tf.keras.models.load_model(run / "model.keras", compile=False)
    temperature = meta["temperature"]
    archive, boxes = zipfile.ZipFile(DETECTION / "deteksi.zip"), json.loads((DETECTION / "kotak.json").read_text())
    names = sorted(boxes)
    rows = []
    for start in range(0, len(names), 25):
        chunk = names[start:start + 25]
        tensors = np.stack([load_image(io.BytesIO(archive.read(n)), SIZE) for n in chunk])
        drops, targets, bases = focus_drops(model, tensors, temperature)
        for name, d, target in zip(chunk, drops, targets):
            info = boxes[name]
            mapped, content = letterbox_boxes(*info["size"], info["bbox_xywh"])
            inside, in_content = cell_masks(mapped, content)
            hit, chance, mass = score(d, inside, in_content)
            rows.append({"hit": hit, "chance": chance, "mass": mass, "box_cells": float(inside[in_content].mean()), "target": int(target)})
        print(f"{len(rows)}/{len(names)}", flush=True)
    rng = np.random.default_rng(0)
    hit, chance, mass, share = (np.array([r[k] for r in rows], float) for k in ("hit", "chance", "mass", "box_cells"))
    hard = share < 0.5          # gambar yang kotaknya tidak menutupi sebagian besar sel: peluang acak tidak trivial
    summary = {"n_gambar": len(rows), "n_kotak": sum(len(b["bbox_xywh"]) for b in boxes.values()), "grid": GRID,
               "hit_rate": float(hit.mean()), "hit_rate_ci95": bootstrap(hit, rng),
               "peluang_acak": float(chance.mean()), "peluang_acak_ci95": bootstrap(chance, rng),
               "porsi_massa_di_kotak": float(np.nanmean(mass)), "porsi_massa_ci95": bootstrap(mass, rng),
               "porsi_sel_di_kotak": float(share.mean()),
               "subset_latar_banyak": {"n": int(hard.sum()), "hit_rate": float(hit[hard].mean()), "hit_rate_ci95": bootstrap(hit[hard], rng),
                                       "peluang_acak": float(chance[hard].mean())},
               "prediksi_kelas": {c: int(sum(r["target"] == i for r in rows)) for i, c in enumerate(CLASS_NAMES)},
               "sumber": "Tomato Detection (Kaggle, andrewmvd; CC0), via Project-AgML/tomato_detection_kaggle di Hugging Face",
               "catatan": "Uji keras: model dilatih pada tomat tunggal/dekat, foto uji berisi banyak buah dan latar rumit. Sel 5x5 sehingga resolusi kasar."}
    atomic_json(OUT / "peta_fokus.json", summary)
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    publish(summary)
    write_fixture(model, temperature)


def site_block(summary):
    """Ringkasan untuk tab perbandingan situs (kalimat ditulis dari angka, bukan dari harapan)."""
    lift = summary["hit_rate_ci95"][0] > summary["peluang_acak_ci95"][1]
    verdict = ("Di atas tebakan acak, tetapi tipis dan beresolusi kasar (sel 5×5), jadi peta ini alat bantu telaah, bukan bukti model memahami tomat."
               if lift else "Tidak lebih baik dari tebakan acak, jadi jangan membaca peta ini sebagai bukti model melihat tomatnya.")
    return {**{k: summary[k] for k in ("n_gambar", "n_kotak", "hit_rate", "hit_rate_ci95", "peluang_acak", "grid")}, "ringkas": verdict}


def publish(summary, site=ROOT_DIR / "site"):
    path = site / "data" / "perbandingan.json"
    if path.exists():
        data = json.loads(path.read_text())
        atomic_json(path, {**data, "fokus": site_block(summary)})


def write_fixture(model, temperature, cases=3):
    """Peta Python untuk beberapa tensor uji paritas, dibaca tests/js_parity.mjs (JS harus mengikuti dalam 1e-3)."""
    import base64
    source = json.loads((ROOT_DIR / "tests" / "fixtures" / "web_parity_mobilenet_v2_lr.json").read_text())["cases"][:cases]
    tensors = np.stack([np.frombuffer(base64.b64decode(c["expected_input"]), np.uint8).reshape(SIZE, SIZE, 3) / 255 for c in source]).astype("float32")
    drops, targets, bases = focus_drops(model, tensors, temperature)
    atomic_json(FIXTURE, {"grid": GRID, "temperature": temperature, "cases": [
        {"name": c["name"], "expected_input": c["expected_input"], "target": CLASS_NAMES[t], "base_probability": float(b), "drops": d.ravel().tolist()}
        for c, d, t, b in zip(source, drops, targets, bases)]})


if __name__ == "__main__":
    main()
