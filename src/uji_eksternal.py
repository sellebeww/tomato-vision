"""Uji domain lain: model akhir pada crop tomat dari dataset publik (tidak pernah dipakai melatih apa pun).

    python -m src.uji_eksternal

Sumber: ParsaVictor/tomato-ripeness-detection (Hugging Face), gabungan 6 dataset Roboflow, CC BY 4.0
(lihat data/eksternal/parsavictor_unified/README_sumber.md). Kelasnya KEMATANGAN (raw, half_ripe, ripe, rotten),
bukan kesegaran, sehingga hanya satu pertanyaan yang sah: apakah `rotten` dikenali sebagai `busuk`
dan tomat lain tidak? Kelas segar / tidak segar tidak dapat dinilai dari label ini.
Crop dibaca langsung dari ZIP; tidak ada yang diekstrak ke proyek.
"""
import io
import json
import zipfile

import numpy as np

from src.artifacts import atomic_json
from src.config import CLASS_NAMES, ROOT_DIR
from src.evaluate import temperature_scale
from src.perbandingan_model import OUT
from src.preprocessing import load_image

ZIP = ROOT_DIR / "data" / "eksternal" / "parsavictor_unified" / "tomato_ripeness_crops.zip"
MAX_VAL_SOUND = 400   # val: semua 80 rotten + contoh acak (seed tetap) tomat lain; test: seluruhnya


def choose_members(archive):
    names = [n for n in archive.namelist() if n.endswith(".jpg")]
    rng = np.random.default_rng(0)
    picked = []
    for name in sorted(names):
        _, split, label, _ = name.split("/", 3)
        if split == "test" or (split == "val" and label == "rotten"):
            picked.append((name, split, label))
    sound = sorted(n for n in names if n.split("/")[1] == "val" and n.split("/")[2] != "rotten")
    for index in rng.choice(len(sound), MAX_VAL_SOUND, replace=False):
        picked.append((sound[index], "val", sound[index].split("/")[2]))
    return picked


def khatun_test(model, temperature):
    """Model Keras akhir pada 30% blok foto Khatun dkk. yang tidak ikut latih (cek silang dengan src.lintas_sumber)."""
    from sklearn.metrics import roc_auc_score
    from src.lintas_sumber import DST
    cache = np.load(OUT / "fitur_khatun.npz")
    archive = zipfile.ZipFile(DST / "khatun_crops.zip")
    keep = np.flatnonzero(cache["uji"])
    images = np.stack([load_image(io.BytesIO(archive.read(str(cache["berkas"][i]))), 224) for i in keep])
    probs = temperature_scale(model.predict(images, batch_size=32, verbose=0), temperature)
    pred, label, part = probs.argmax(1), cache["label"][keep], cache["bagian"][keep]
    segar = CLASS_NAMES.index("segar")
    kq, rotten = part == "kualitas", label == "rotten"
    recall = float((pred != segar)[kq & rotten].mean())
    specificity = float((pred == segar)[kq & ~rotten].mean())
    return {"kualitas": {"n": int(kq.sum()), "recall_bukan_segar": recall, "spesifisitas_segar": specificity,
                         "akurasi_seimbang": (recall + specificity) / 2,
                         "auroc_bukan_segar": float(roc_auc_score(rotten[kq], 1 - probs[kq, segar]))},
            "kematangan": {"n": int((part == "kematangan").sum()), "tidak_dituduh_rusak": float((pred == segar)[part == "kematangan"].mean())}}


def main():
    import tensorflow as tf
    from sklearn.metrics import roc_auc_score
    run = OUT / "final"
    meta = json.loads((run / "run.json").read_text())
    model = tf.keras.models.load_model(run / "model.keras", compile=False)
    archive = zipfile.ZipFile(ZIP)
    rows = choose_members(archive)
    images = np.stack([load_image(io.BytesIO(archive.read(name)), 224) for name, _, _ in rows])
    probs = temperature_scale(model.predict(images, batch_size=32, verbose=0), meta["temperature"])
    truth = np.array([label for _, _, label in rows])
    rotten = truth == "rotten"
    predicted = probs.argmax(1) == CLASS_NAMES.index("busuk")
    recall, specificity = float(predicted[rotten].mean()), float((~predicted[~rotten]).mean())
    by_label = {label: {"n": int((truth == label).sum()),
                        **{c: float((probs[truth == label].argmax(1) == i).mean()) for i, c in enumerate(CLASS_NAMES)}}
                for label in ("raw", "half_ripe", "ripe", "rotten")}
    result = {"sumber": "ParsaVictor/tomato-ripeness-detection (Hugging Face)", "lisensi": "CC BY 4.0",
              "asal_asli": "Roboflow Universe: Tomato Defects (Universitas Hasanuddin), tomato-sxsc7 (Dai Tran Van), "
                           "tomato_count_project (canberk), tomato-v1 (papapeto), tomato-detection-sorting, tomato-classification",
              "bagian": "split test (semua) + val (semua rotten + 400 tomat lain acak, seed 0)",
              "n_gambar": int(len(rows)), "n_rotten": int(rotten.sum()), "n_bukan_rotten": int((~rotten).sum()),
              "recall_busuk": recall, "spesifisitas_busuk": specificity,
              "akurasi_seimbang": (recall + specificity) / 2,
              "auroc_p_busuk": float(roc_auc_score(rotten, probs[:, CLASS_NAMES.index("busuk")])),
              "prediksi_kita_per_label_eksternal": by_label,
              "catatan": "Crop berukuran kecil (160 px) diperbesar ke 224 px; label eksternal = kematangan, bukan kesegaran."}
    result["khatun"] = khatun_test(model, meta["temperature"])
    atomic_json(OUT / "uji_eksternal.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("asal_asli",)}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
