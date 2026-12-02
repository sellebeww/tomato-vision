"""Pembanding sederhana tanpa CNN, dinilai dengan fold dan test yang sama persis.

mayoritas  : selalu menebak proporsi kelas data latih.
warna      : regresi logistik pada statistik warna seluruh gambar.
latar_saja : model yang sama tetapi hanya melihat bingkai tepi. Bila skornya jauh di atas tebakan acak,
             latar atau cahaya ikut membedakan kelas (confounding) dan akurasi CNN tidak boleh dipercaya.
"""
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import CLASS_NAMES
from src.evaluate import metrics

PADDING = 127   # warna letterbox dari src.preprocessing
BORDER = 0.12   # bagian tepi tiap sisi foto yang dianggap latar


def color_features(images, region="all"):
    """images: uint8 N,H,W,3. Baris dan kolom letterbox tidak ikut."""
    rows = []
    for image in images:
        padding = np.all(image == PADDING, axis=-1)
        used_rows = np.flatnonzero(~padding.all(axis=1))
        used_cols = np.flatnonzero(~padding.all(axis=0))
        if len(used_rows) and len(used_cols):
            image = image[used_rows[0]:used_rows[-1] + 1, used_cols[0]:used_cols[-1] + 1]
        hsv = np.asarray(Image.fromarray(image).convert("HSV"))
        if region == "border":
            height, width = hsv.shape[:2]
            dy, dx = max(1, round(height * BORDER)), max(1, round(width * BORDER))
            mask = np.ones((height, width), bool)
            mask[dy:-dy, dx:-dx] = False
            hsv, image = hsv[mask], image[mask]
        else:
            hsv, image = hsv.reshape(-1, 3), image.reshape(-1, 3)
        parts = [image.mean(0) / 255, image.std(0) / 255]
        parts += [np.histogram(hsv[:, channel], bins=8, range=(0, 256))[0] / len(hsv) for channel in range(3)]
        rows.append(np.concatenate(parts))
    return np.stack(rows)


def _probabilities(features, labels, train, score):
    if features is None:  # mayoritas
        share = np.bincount(labels[train], minlength=len(CLASS_NAMES)) / train.sum()
        return np.tile(share, (score.sum(), 1))
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
    model.fit(features[train], labels[train])
    probs = np.zeros((score.sum(), len(CLASS_NAMES)))
    probs[:, model[-1].classes_] = model.predict_proba(features[score])
    return probs


def reference_scores(images, labels, splits):
    """splits: daftar pasangan mask boolean (latih, nilai). Skor digabung dari semua bagian nilai."""
    labels = np.asarray(labels)
    features = {"mayoritas": None, "warna": color_features(images), "latar_saja": color_features(images, "border")}
    result = {}
    for name, values in features.items():
        probs = np.concatenate([_probabilities(values, labels, train, score) for train, score in splits])
        truth = np.concatenate([labels[score] for _, score in splits])
        full = metrics(truth, probs)
        result[name] = {k: full[k] for k in ("accuracy", "macro_f1", "loss", "n_images", "confusion_matrix")}
    return result
