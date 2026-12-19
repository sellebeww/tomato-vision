"""Apakah menambah crop tomat eksternal (CC BY 4.0) ke pelatihan membuat model lebih tahan banting?

    python -m src.gabung_eksternal

Kepala = regresi logistik pada fitur MobileNetV2 beku (sama dengan model terpilih). Varian ditetapkan SEBELUM dijalankan:
  sendiri      : 300 foto sendiri saja
  eksternal_w  : + crop eksternal dengan bobot per gambar w untuk w in W_EXTERNAL (jumlah bobot eksternal = w * N)
Pemetaan label eksternal (ASUMSI, bukan label kesegaran asli): rotten -> busuk; ripe, half_ripe, raw -> segar.
tidak_segar tidak punya padanan eksternal, jadi kelas itu tetap hanya dari foto sendiri.
Kriteria dipakai-tidaknya (tetap): macro-F1 CV data sendiri tidak turun lebih dari satu SD fold dibanding "sendiri".
Crop test eksternal tidak pernah ikut latih (split test + val yang sama dengan src.uji_eksternal).
"""
import io
import json
import zipfile

import numpy as np

from src.artifacts import atomic_json
from src.config import CLASS_NAMES
from src.evaluate import metrics
from src.perbandingan_model import FOLDS, OUT, REPEATS, fold_macro_f1, folds_for, load_frame
from src.preprocessing import load_image
from src.uji_eksternal import ZIP, choose_members

W_EXTERNAL = (0.1, 0.3)
TRAIN_PER_CLASS = {"rotten": 500, "raw": 170, "half_ripe": 170, "ripe": 170}   # crop train eksternal yang dipakai
MAP = {"rotten": 2, "raw": 0, "half_ripe": 0, "ripe": 0}                        # indeks CLASS_NAMES
HEAD_C = 0.05


def features(archive, names):
    import tensorflow as tf
    base = tf.keras.applications.MobileNetV2(include_top=False, pooling="avg", weights="imagenet", input_shape=(224, 224, 3))
    out = []
    for i in range(0, len(names), 64):
        batch = np.stack([load_image(io.BytesIO(archive.read(n)), 224) * 255 for n in names[i:i + 64]]).astype("float32")
        out.append(base.predict(batch / 127.5 - 1, verbose=0))
    return np.concatenate(out)


def build_cache():
    archive = zipfile.ZipFile(ZIP)
    rng = np.random.default_rng(0)
    train = []
    for label, n in TRAIN_PER_CLASS.items():
        names = sorted(x for x in archive.namelist() if x.startswith(f"cls_tomato/train/{label}/") and x.endswith(".jpg"))
        train += [(names[i], label) for i in rng.choice(len(names), n, replace=False)]
    test = choose_members(archive)
    np.savez_compressed(OUT / "fitur_eksternal.npz",
                        x_train=features(archive, [n for n, _ in train]), label_train=[l for _, l in train],
                        x_test=features(archive, [n for n, _, _ in test]), label_test=[l for _, _, l in test],
                        names_train=[n for n, _ in train], names_test=[n for n, _, _ in test])


def fit(x, y, w=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    model = make_pipeline(StandardScaler(), LogisticRegression(C=HEAD_C, max_iter=3000))
    return model.fit(x, y, logisticregression__sample_weight=w)


def main():
    if not (OUT / "fitur_eksternal.npz").exists():
        build_cache()
    ext = np.load(OUT / "fitur_eksternal.npz")
    frame = load_frame()
    labels = frame.label_idx.to_numpy()
    own = np.load(OUT / "fitur.npz")["mobilenet_v2"]
    x_ext, y_ext = ext["x_train"], np.array([MAP[l] for l in ext["label_train"]])
    truth = ext["label_test"] == "rotten"
    result = {}
    for name, w in [("sendiri", None)] + [(f"eksternal_w{w}", w) for w in W_EXTERNAL]:
        probs_by_repeat, scores = [], []
        for repeat in range(REPEATS):
            fold, probs = folds_for(frame, repeat), np.zeros((len(labels), 3))
            for k in range(FOLDS):
                test = fold == k
                if w is None:
                    model = fit(own[~test], labels[~test])
                else:
                    model = fit(np.vstack([own[~test], x_ext]), np.concatenate([labels[~test], y_ext]),
                                np.concatenate([np.ones((~test).sum()), np.full(len(y_ext), w)]))
                probs[np.ix_(test, model.classes_)] = model.predict_proba(own[test])
            probs_by_repeat.append(probs)
            scores += fold_macro_f1(frame, probs, fold)
        pooled = [metrics(labels, p) for p in probs_by_repeat]
        final = fit(own, labels) if w is None else fit(np.vstack([own, x_ext]), np.concatenate([labels, y_ext]),
                                                        np.concatenate([np.ones(len(labels)), np.full(len(y_ext), w)]))
        p_ext = final.predict_proba(ext["x_test"])
        predicted = p_ext.argmax(1) == CLASS_NAMES.index("busuk")
        result[name] = {"cv_macro_f1": float(np.mean([m["macro_f1"] for m in pooled])),
                        "cv_sd_fold": float(np.std(scores, ddof=1)),
                        "cv_log_loss": float(np.mean([m["loss"] for m in pooled])),
                        "ext_recall_busuk": float(predicted[truth].mean()),
                        "ext_spesifisitas": float((~predicted[~truth]).mean()),
                        "ext_bukan_tidak_segar": float((p_ext.argmax(1) != 1)[~truth].mean())}
        print(name, {k: round(v, 3) for k, v in result[name].items()}, flush=True)
    base = result["sendiri"]
    for name, r in result.items():
        r["lolos_kriteria"] = bool(base["cv_macro_f1"] - r["cv_macro_f1"] <= base["cv_sd_fold"])
    atomic_json(OUT / "gabung_eksternal.json", {"varian": result, "bobot": list(W_EXTERNAL), "n_train_eksternal": int(len(y_ext)),
                                                "pemetaan": MAP, "kriteria": __doc__.split("Kriteria")[1].split("\n")[0]})


if __name__ == "__main__":
    main()
