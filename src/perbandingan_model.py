"""Perbandingan banyak model pada SEMUA 300 foto (100 grup) dengan validasi silang per-grup.

    python -m src.perbandingan_model fitur                  # simpan fitur warna + backbone ImageNet (butuh internet sekali)
    python -m src.perbandingan_model cnn [--ulang 1]        # CNN dari nol per fold (lambat)
    python -m src.perbandingan_model hitung                 # semua model -> perbandingan_model.json / .md

Tidak ada tes terkunci: 45 foto "uji" lama sudah pernah dinilai, jadi seluruh skor di sini adalah skor CV per-grup
(setiap grup = satu buah dalam tiga kondisi, selalu berada di satu fold). Hiperparameter tetap dan ditulis di kode
sebelum dijalankan; tidak ada tuning pada CV. Dengan 20+ model, pemenang cenderung terlihat sedikit terlalu bagus.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from src.artifacts import atomic_json
from src.baselines import color_features
from src.config import CLASS_NAMES, ROOT_DIR
from src.evaluate import group_bootstrap, metrics

STUDY = ROOT_DIR / "outputs" / "experiments" / "foto_lama"      # frame.csv + tensors.npz (300 foto, 128 px)
OUT = ROOT_DIR / "outputs" / "experiments" / "perbandingan_model"
FOLDS, REPEATS = 5, 3
ABLATION = "baseline_bn09"
SELECTION_RULE = ("Macro-F1 OOF rerata tertinggi; bila selisih ke runner-up kurang dari satu simpangan baku antar fold, "
                  "pilih log loss lebih rendah, lalu parameter lebih sedikit. Tidak ada tes terkunci.")

BACKBONES = {  # nama: (builder keras, praproses dari piksel 0..255; None = diisi saat dipakai)
    "mobilenet_v2": ("MobileNetV2", lambda x: x / 127.5 - 1),
    "efficientnet_b0": ("EfficientNetB0", lambda x: x),                 # normalisasi ada di dalam model
    "resnet50": ("ResNet50", None),
    "densenet121": ("DenseNet121", None),
    "convnext_tiny": ("ConvNeXtTiny", lambda x: x),
}


def load_frame():
    frame = pd.read_csv(STUDY / "frame.csv")
    frame["group_id"] = frame.session_id
    return frame


def folds_for(frame, repeat):
    """Fold per foto; semua foto satu grup di fold yang sama, fold seimbang (100 grup / 5)."""
    groups = np.array(sorted(frame.group_id.unique()))
    order = np.random.default_rng(repeat).permutation(len(groups))
    fold_of = {groups[i]: n % FOLDS for n, i in enumerate(order)}
    return frame.group_id.map(fold_of).to_numpy()


# ------------------------------------------------------------------ fitur
def gradient_features(images):
    gray = images.astype("float32").mean(-1) / 255
    gy, gx = np.gradient(gray, axis=(1, 2))
    magnitude = np.hypot(gx, gy)
    return np.stack([magnitude.mean((1, 2)), magnitude.std((1, 2)), (magnitude > 0.1).mean((1, 2)),
                     gray.std((1, 2))], 1)


def extract():
    import tensorflow as tf
    from src.preprocessing import load_arrays
    OUT.mkdir(parents=True, exist_ok=True)
    frame = load_frame()
    small = np.load(STUDY / "tensors.npz")["x"]
    features = {"warna": np.hstack([color_features(small), gradient_features(small)])}
    big = (load_arrays(frame, 224)[0] * 255).astype("float32")
    for name, (builder, prep) in BACKBONES.items():
        if name == "resnet50":
            prep = tf.keras.applications.resnet50.preprocess_input
        if name == "densenet121":
            prep = tf.keras.applications.densenet.preprocess_input
        base = getattr(tf.keras.applications, builder)(include_top=False, pooling="avg", weights="imagenet",
                                                       input_shape=(224, 224, 3))
        features[name] = np.concatenate([base.predict(prep(big[i:i + 32].copy()), verbose=0)
                                         for i in range(0, len(big), 32)])
        print(name, features[name].shape, flush=True)
    np.savez_compressed(OUT / "fitur.npz", **features)


# ------------------------------------------------------------------ model sklearn (hiperparameter tetap)
class SvmSoftmax:
    """SVM RBF dengan probabilitas = softmax skor keputusan. Platt bawaan sklearn (probability=True) terbalik pada
    300 foto karena kalibrasi internalnya memakai CV tanpa grup; log loss model ini tidak terkalibrasi."""

    def __init__(self):
        from sklearn.svm import SVC
        self.svc = SVC(C=1.0, decision_function_shape="ovr", random_state=0)

    def fit(self, x, y):
        self.svc.fit(x, y)
        self.classes_ = self.svc.classes_
        return self

    def predict_proba(self, x):
        z = self.svc.decision_function(x)
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)


def make_models():
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def scaled(factory):
        return lambda: make_pipeline(StandardScaler(), factory())

    classic = {
        "regresi_logistik": scaled(lambda: LogisticRegression(C=0.5, max_iter=3000)),
        "svm_rbf": scaled(SvmSoftmax),
        "knn_7": scaled(lambda: KNeighborsClassifier(7, weights="distance")),
        "naive_bayes": scaled(GaussianNB),
        "lda": scaled(lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        "random_forest": lambda: RandomForestClassifier(300, random_state=0, n_jobs=2),
        "extra_trees": lambda: ExtraTreesClassifier(300, random_state=0, n_jobs=2),
        "hist_gradient_boosting": lambda: HistGradientBoostingClassifier(max_iter=100, random_state=0),
    }
    heads = {"regresi_logistik": scaled(lambda: LogisticRegression(C=0.05, max_iter=3000)),
             "svm_rbf": scaled(SvmSoftmax)}
    models = {("klasik", n): ("warna", f) for n, f in classic.items()}
    for backbone in BACKBONES:
        for head, factory in heads.items():
            models[("transfer", f"{backbone}+{head}")] = (backbone, factory)
    return models


def oof_probabilities(features, labels, fold, factory):
    probs = np.zeros((len(labels), len(CLASS_NAMES)))
    for k in range(FOLDS):
        test = fold == k
        model = factory().fit(features[~test], labels[~test])
        probs[np.ix_(test, model.classes_)] = model.predict_proba(features[test])
    return probs


def majority_probs(labels, fold):
    probs = np.zeros((len(labels), 3))
    for k in range(FOLDS):
        probs[fold == k] = np.bincount(labels[fold != k], minlength=3) / (fold != k).sum()
    return probs


def border_probs(images, labels, fold):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return oof_probabilities(color_features(images, "border"), labels, fold,
                             lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000)))


# ------------------------------------------------------------------ CNN dari nol
def run_cnn(repeats, only=None):
    """Latih tiga CNN dari nol pada fold 300 foto. Tiap run disimpan; yang sudah ada dilewati."""
    from dataclasses import replace
    from src.cv_study import K2_CONFIGS, set_seed
    from src.evaluate import predict_batches
    from src.model import build_model
    from src.train import fit_loop
    frame = load_frame()
    x = np.load(STUDY / "tensors.npz")["x"]
    y = frame.label_idx.to_numpy()
    # ablasi: tanpa augmentasi tetapi momentum BatchNorm sama dengan versi augmentasi, agar efek keduanya terpisah
    configs = {**K2_CONFIGS, ABLATION: replace(K2_CONFIGS["baseline"], bn_momentum=0.9)}
    for repeat in range(repeats):
        fold = folds_for(frame, repeat)
        for name, base in configs.items():
            if only and name != only:
                continue
            for k in range(FOLDS):
                target = OUT / "cnn" / name / f"r{repeat}_f{k}.json"
                if target.exists():
                    continue
                config = replace(base, seed=42 + repeat)
                set_seed(config)
                train, val = fold != k, fold == k
                model = build_model(config=config)
                best = {}
                started = time.monotonic()
                fit_loop(model, x[train].astype("float32") / 255, y[train], replace(config, restore_best=False),
                         validation=(x[val].astype("float32") / 255, y[val]), verbose=False,
                         on_improve=lambda m: best.__setitem__("w", m.get_weights()))
                if config.restore_best and best:
                    model.set_weights(best["w"])
                probs = predict_batches(model, x[val].astype("float32") / 255)
                atomic_json(target, {"index": np.flatnonzero(val).tolist(), "probs": probs.astype(float).tolist(),
                                     "parameters": int(model.count_params()),
                                     "seconds": time.monotonic() - started})
                print(name, repeat, k, flush=True)


def cnn_oof(name, repeat):
    parts = sorted((OUT / "cnn" / name).glob(f"r{repeat}_f*.json"))
    if len(parts) != FOLDS:
        return None, None
    probs, params = np.zeros((300, 3)), 0
    for part in parts:
        data = json.loads(part.read_text())
        probs[data["index"]] = data["probs"]
        params = data["parameters"]
    return probs, params


# ------------------------------------------------------------------ ringkasan
def fold_macro_f1(frame, probs, fold):
    return [metrics(frame.label_idx[fold == k], probs[fold == k])["macro_f1"] for k in range(FOLDS)]


def summarize(frame, per_repeat, fold_scores, family, parameters=None):
    pooled = [metrics(frame.label_idx, p) for p in per_repeat]
    boot = group_bootstrap(frame, np.mean(per_repeat, 0), repeats=300)
    return {"family": family,
            "accuracy": float(np.mean([m["accuracy"] for m in pooled])),
            "macro_f1": float(np.mean([m["macro_f1"] for m in pooled])),
            "macro_f1_sd_fold": float(np.std(fold_scores, ddof=1)),
            "macro_f1_ci95_group_bootstrap": boot["macro_f1_95_percent_interval"],
            "log_loss": float(np.mean([m["loss"] for m in pooled])),
            "n_repeats": len(per_repeat), "n_images": len(frame), "parameters": parameters,
            "confusion_matrix": np.sum([m["confusion_matrix"] for m in pooled], 0).tolist()}


def choose(results):
    ranked = sorted(((v["macro_f1"], n) for n, v in results.items() if v["family"] != "acuan"), reverse=True)
    top, winner = ranked[0]
    sd = results[winner]["macro_f1_sd_fold"]
    tie = [n for score, n in ranked if top - score < sd]
    chosen = min(tie, key=lambda n: (results[n]["log_loss"], results[n]["parameters"] or 1e12))
    return {"model": chosen, "highest_macro_f1": winner, "tied_within_one_sd": tie, "rule": SELECTION_RULE}


def compute():
    frame = load_frame()
    labels = frame.label_idx.to_numpy()
    small = np.load(STUDY / "tensors.npz")["x"]
    features = dict(np.load(OUT / "fitur.npz"))
    folds = [folds_for(frame, r) for r in range(REPEATS)]
    results = {}

    def add(name, family, probs_by_repeat, parameters=None):
        scores = [s for r, p in enumerate(probs_by_repeat) for s in fold_macro_f1(frame, p, folds[r])]
        results[name] = summarize(frame, probs_by_repeat, scores, family, parameters)
        print(f"{name:42s} F1 {results[name]['macro_f1']:.3f}  acc {results[name]['accuracy']:.3f}", flush=True)

    add("mayoritas", "acuan", [majority_probs(labels, f) for f in folds])
    add("latar_saja", "acuan", [border_probs(small, labels, f) for f in folds])
    for (family, name), (feature, factory) in make_models().items():
        probs = [oof_probabilities(features[feature], labels, f, factory) for f in folds]
        parameters = features[feature].shape[1] * 3 + 3 if name.endswith("regresi_logistik") else None
        add(name, family, probs, parameters)
    for name in ("baseline", "baseline_augmented", "regularized"):
        done = [(p, n) for p, n in (cnn_oof(name, r) for r in range(REPEATS)) if p is not None]
        if done:
            add("cnn_" + name, "cnn_dari_nol", [p for p, _ in done], done[0][1])
    out = {"n_images": len(frame), "n_groups": int(frame.group_id.nunique()), "folds": FOLDS, "repeats": REPEATS,
           "results": results, "selection": choose(results)}
    done = [(p, n) for p, n in (cnn_oof(ABLATION, r) for r in range(REPEATS)) if p is not None]
    if done:   # di luar `results`: bukan model pembanding, hanya pemisah efek augmentasi dan momentum BatchNorm
        add("cnn_" + ABLATION, "cnn_dari_nol", [p for p, _ in done], done[0][1])
        out["ablasi"] = {"cnn_" + ABLATION: results.pop("cnn_" + ABLATION)}
    atomic_json(OUT / "perbandingan_model.json", out)
    (OUT / "perbandingan_model.md").write_text(to_markdown(out))
    print("pemenang:", out["selection"]["model"])


def to_markdown(out):
    lines = ["| Model | Keluarga | Macro-F1 | SD fold | CI 95% (bootstrap grup) | Akurasi | Log loss |",
             "|---|---|---:|---:|---|---:|---:|"]
    for name, v in sorted(out["results"].items(), key=lambda kv: -kv[1]["macro_f1"]):
        low, high = v["macro_f1_ci95_group_bootstrap"] or (float("nan"),) * 2
        lines.append(f"| {name} | {v['family']} | {v['macro_f1']:.3f} | {v['macro_f1_sd_fold']:.3f} | "
                     f"{low:.3f} – {high:.3f} | {v['accuracy']:.3f} | {v['log_loss']:.3f} |")
    return "\n".join(lines) + f"\n\nPemilihan: {out['selection']['model']}. {SELECTION_RULE}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("perintah", choices=["fitur", "cnn", "hitung"])
    parser.add_argument("--ulang", type=int, default=1)
    parser.add_argument("--konfigurasi", help="hanya satu konfigurasi CNN (untuk paralel)")
    args = parser.parse_args()
    {"fitur": extract, "cnn": lambda: run_cnn(args.ulang, args.konfigurasi), "hitung": compute}[args.perintah]()


if __name__ == "__main__":
    main()
