"""Acuan opsional: fitur MobileNetV2 ImageNet (beku) + regresi logistik pada fold development yang sama.

    python -m src.pembanding_pretrained --studi outputs/experiments/k2

Test terkunci tidak disentuh dan seleksi model tidak berubah; hasilnya hanya bahan keputusan tim.
Bobot diunduh Keras sekali (perlu internet). Hasil ditulis ke <studi>/pembanding_pretrained.json.
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.artifacts import atomic_json
from src.baselines import _probabilities, color_features
from src.config import resolve_path
from src.evaluate import metrics


def mobilenet_features(images):
    """images: uint8 N,128,128,3 (letterbox)."""
    import tensorflow as tf
    base = tf.keras.applications.MobileNetV2(input_shape=images.shape[1:], include_top=False, pooling="avg",
                                             weights="imagenet")
    return base.predict(images.astype("float32") / 127.5 - 1, verbose=0)


def compare(study):
    study = resolve_path(study)
    frame = pd.read_csv(study / "frame.csv")
    images = np.load(study / "tensors.npz")["x"]
    labels, dev = frame.label_idx.to_numpy(), (frame.role == "dev").to_numpy()
    splits = [(dev & (frame.fold != k).to_numpy(), (frame.fold == k).to_numpy())
              for k in sorted(frame.fold[dev].unique())]
    result = {}
    for name, features in (("warna", color_features(images)), ("mobilenet_v2_beku", mobilenet_features(images))):
        scored = [(labels[score], _probabilities(features, labels, train, score)) for train, score in splits]
        folds = [metrics(truth, probs)["macro_f1"] for truth, probs in scored]
        pooled = metrics(np.concatenate([t for t, _ in scored]), np.concatenate([p for _, p in scored]))
        result[name] = {"accuracy": pooled["accuracy"], "macro_f1": pooled["macro_f1"], "n_images": pooled["n_images"],
                        "macro_f1_per_fold_mean": float(np.mean(folds)),
                        "macro_f1_per_fold_std": float(np.std(folds, ddof=1))}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--studi", required=True)
    args = parser.parse_args()
    result = compare(args.studi)
    atomic_json(resolve_path(args.studi) / "pembanding_pretrained.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
