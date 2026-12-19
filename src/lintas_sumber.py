"""Uji lintas sumber dengan label parsial: dari tiga dataset tomat berlabel beda-beda ke satu skala segar / tidak segar / busuk.

    python -m src.lintas_sumber fitur     # fitur MobileNetV2 untuk crop Khatun (setelah python -m src.data_khatun)
    python -m src.lintas_sumber hitung    # semua varian -> outputs/.../lintas_sumber.json

Masalah: tiap sumber punya label sendiri dan tidak ada yang memakai skala tiga tingkat kita.
  foto sendiri        : segar / tidak_segar / busuk (label pasti)
  ParsaVictor (PV)    : raw, half_ripe, ripe -> {segar}; rotten -> {busuk}
  Khatun kualitas (KQ): Fresh -> {segar}; Rotten -> {tidak_segar, busuk}   (foto: keriput sampai berjamur, jadi HIMPUNAN, bukan satu kelas)
  Khatun kematangan (KM): immature, mature -> {segar} (buah sehat; kematangan bukan kesegaran)
Label parsial dilatih dengan EM: gambar berlabel himpunan diberi bobot ke tiap kelas yang diizinkan sesuai posterior model
saat ini (dibatasi himpunan itu), diulang beberapa kali. Tanpa EM, "Rotten" harus dipaksa jadi satu kelas, yaitu menebak.

Ditetapkan SEBELUM dijalankan:
  varian   : sendiri; + PV; + KQ; + KM; + PV+KQ; + PV+KQ+KM, masing-masing dengan bobot per gambar eksternal W in W_EXTERNAL
  syarat   : macro-F1 CV foto sendiri tidak turun lebih dari satu SD fold dibanding "sendiri"
  pemenang : di antara yang lolos syarat, rerata dari tiga angka uji (bukan data latih) tertinggi:
             akurasi seimbang PV, akurasi seimbang KQ (bukan-segar vs segar), spesifisitas KM (tomat kebun sehat tak dituduh rusak);
             seri -> W lebih kecil, lalu sumber lebih sedikit
  uji      : 30% blok foto Khatun dan crop test PV tidak pernah ikut latih (termasuk model akhir).
Pembagian KQ/KM memakai blok 12 foto berurutan sebagai kelompok (pendekatan; ID buah tidak ada di dataset).
Varian yang TIDAK memuat suatu sumber menilai sumber itu sebagai domain benar-benar baru.
"""
import csv
import io
import itertools
import json
import sys
import zipfile

import numpy as np

from src.artifacts import atomic_json
from src.config import CLASS_NAMES, ROOT_DIR
from src.evaluate import metrics
from src.gabung_eksternal import HEAD_C, MAP, TRAIN_PER_CLASS, features
from src.perbandingan_model import FOLDS, OUT, REPEATS, fold_macro_f1, folds_for, load_frame

DST = ROOT_DIR / "data" / "eksternal" / "khatun_2023"      # sama dengan src.data_khatun (tidak diimpor agar skrip ini tidak menarik scipy)
W_EXTERNAL = (0.1, 0.3)
TEST_FRACTION = 0.3
EM_ROUNDS = 4
SEGAR, TIDAK, BUSUK = (CLASS_NAMES.index(c) for c in ("segar", "tidak_segar", "busuk"))
SOURCES = ("pv", "kq", "km")
VARIANTS = [(), ("pv",), ("kq",), ("km",), ("pv", "kq"), ("pv", "kq", "km")]


def variant_name(sources):
    return "sendiri" if not sources else "sendiri+" + "+".join(sources)


# ------------------------------------------------------------------ data
def split_blocks():
    """Pembagian latih/uji per blok Khatun (tetap, seed 0)."""
    rows = list(csv.DictReader(open(DST / "manifest.csv")))
    groups = sorted({r["kelompok"] for r in rows})
    order = np.random.default_rng(0).permutation(len(groups))
    test_groups = {groups[i] for i in order[: int(round(TEST_FRACTION * len(groups)))]}
    return rows, np.array([r["kelompok"] in test_groups for r in rows])


def build_cache():
    rows, is_test = split_blocks()
    archive = zipfile.ZipFile(DST / "khatun_crops.zip")
    x = features(archive, [r["berkas"] for r in rows])
    np.savez_compressed(OUT / "fitur_khatun.npz", x=x, bagian=[r["bagian"] for r in rows], label=[r["label_asli"] for r in rows],
                        kelompok=[r["kelompok"] for r in rows], uji=is_test, berkas=[r["berkas"] for r in rows])


def load_sources():
    """-> dict sumber -> {latih: (x, allowed), uji: (x, allowed)}; allowed = bool (n, 3) himpunan kelas yang sah."""
    def onehot(index, n):
        m = np.zeros((n, 3), bool)
        m[:, index] = True
        return m

    pv, kh = np.load(OUT / "fitur_eksternal.npz"), np.load(OUT / "fitur_khatun.npz")

    def pv_allowed(labels):
        return np.stack([onehot(MAP[l], 1)[0] for l in labels])

    out = {"pv": {"latih": (pv["x_train"], pv_allowed(pv["label_train"])), "uji": (pv["x_test"], pv_allowed(pv["label_test"]))}}
    for key, part, rotten_label in (("kq", "kualitas", "rotten"), ("km", "kematangan", None)):
        sel = kh["bagian"] == part
        allowed = np.zeros((len(kh["label"]), 3), bool)
        allowed[:, SEGAR] = True
        if rotten_label:
            bad = kh["label"] == rotten_label
            allowed[bad] = [False, True, True]
        out[key] = {s: (kh["x"][sel & (kh["uji"] == (s == "uji"))], allowed[sel & (kh["uji"] == (s == "uji"))]) for s in ("latih", "uji")}
    return out


# ------------------------------------------------------------------ latih dengan label parsial
class PartialHead:
    """StandardScaler + regresi logistik multinomial; label himpunan lewat EM (lihat docstring modul)."""

    def __init__(self, c=HEAD_C, rounds=EM_ROUNDS):
        self.c, self.rounds = c, rounds

    def fit(self, x, allowed, weight):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        self.scaler = StandardScaler().fit(x)
        z = self.scaler.transform(x)
        resp = allowed / allowed.sum(1, keepdims=True)
        ambiguous = allowed.sum(1) > 1
        for step in range(self.rounds if ambiguous.any() else 1):
            rows, labels, weights = [], [], []
            for c in range(3):
                keep = (resp[:, c] * weight) > 1e-4
                rows.append(z[keep]), labels.append(np.full(keep.sum(), c)), weights.append((resp[:, c] * weight)[keep])
            head = LogisticRegression(C=self.c, max_iter=3000).fit(np.vstack(rows), np.concatenate(labels), sample_weight=np.concatenate(weights))
            if not ambiguous.any():
                break
            prob = np.zeros((len(z), 3))
            prob[:, head.classes_] = head.predict_proba(z)
            post = prob * allowed
            post /= np.maximum(post.sum(1, keepdims=True), 1e-12)
            resp = np.where(ambiguous[:, None], post, resp)
        self.head = head
        return self

    def predict_proba(self, x):
        prob = np.zeros((len(x), 3))
        prob[:, self.head.classes_] = self.head.predict_proba(self.scaler.transform(x))
        return prob


def assemble(own_x, own_y, sources, data, weight):
    """Gabungkan foto sendiri (bobot 1) dan sumber eksternal terpilih (bobot `weight`)."""
    xs, allowed, w = [own_x], [np.eye(3, dtype=bool)[own_y]], [np.ones(len(own_y))]
    for s in sources:
        x, a = data[s]["latih"]
        xs.append(x), allowed.append(a), w.append(np.full(len(x), weight))
    return np.vstack(xs), np.vstack(allowed), np.concatenate(w)


def balanced(truth_bad, predicted_bad):
    return float((predicted_bad[truth_bad].mean() + (~predicted_bad[~truth_bad]).mean()) / 2)


def evaluate_sources(model, data):
    from sklearn.metrics import roc_auc_score
    r = {}
    x, a = data["pv"]["uji"]
    p, bad = model.predict_proba(x), a[:, BUSUK]
    r["pv"] = {"n": int(len(x)), "akurasi_seimbang_busuk": balanced(bad, p.argmax(1) == BUSUK),
               "recall_busuk": float((p.argmax(1) == BUSUK)[bad].mean()), "spesifisitas": float((p.argmax(1) != BUSUK)[~bad].mean()),
               "auroc": float(roc_auc_score(bad, p[:, BUSUK]))}
    x, a = data["kq"]["uji"]
    p, bad = model.predict_proba(x), ~a[:, SEGAR]
    pred = p.argmax(1)
    r["kq"] = {"n": int(len(x)), "akurasi_seimbang": balanced(bad, pred != SEGAR), "recall_bukan_segar": float((pred != SEGAR)[bad].mean()),
               "spesifisitas_segar": float((pred == SEGAR)[~bad].mean()), "auroc": float(roc_auc_score(bad, 1 - p[:, SEGAR])),
               "rotten_dibaca_busuk": float((pred == BUSUK)[bad].mean()), "rotten_dibaca_tidak_segar": float((pred == TIDAK)[bad].mean())}
    x, a = data["km"]["uji"]
    p = model.predict_proba(x)
    r["km"] = {"n": int(len(x)), "spesifisitas_segar": float((p.argmax(1) == SEGAR).mean())}
    r["skor"] = float(np.mean([r["pv"]["akurasi_seimbang_busuk"], r["kq"]["akurasi_seimbang"], r["km"]["spesifisitas_segar"]]))
    return r


def own_cv(frame, own, labels, sources, data, weight):
    ext_x, ext_a, ext_w = assemble(own[:0], labels[:0], sources, data, weight)
    probs_by_repeat, scores = [], []
    for repeat in range(REPEATS):
        fold, probs = folds_for(frame, repeat), np.zeros((len(labels), 3))
        for k in range(FOLDS):
            test = fold == k
            x = np.vstack([own[~test], ext_x]) if len(ext_x) else own[~test]
            a = np.vstack([np.eye(3, dtype=bool)[labels[~test]], ext_a]) if len(ext_x) else np.eye(3, dtype=bool)[labels[~test]]
            w = np.concatenate([np.ones((~test).sum()), ext_w])
            probs[test] = PartialHead().fit(x, a, w).predict_proba(own[test])
        probs_by_repeat.append(probs)
        scores += fold_macro_f1(frame, probs, fold)
    pooled = [metrics(labels, p) for p in probs_by_repeat]
    return {"cv_macro_f1": float(np.mean([m["macro_f1"] for m in pooled])), "cv_sd_fold": float(np.std(scores, ddof=1)),
            "cv_log_loss": float(np.mean([m["loss"] for m in pooled]))}


def run():
    frame, data = load_frame(), load_sources()
    own, labels = np.load(OUT / "fitur.npz")["mobilenet_v2"], load_frame().label_idx.to_numpy()
    result = {}
    for sources, weight in itertools.chain([((), 1.0)], itertools.product(VARIANTS[1:], W_EXTERNAL)):
        name = variant_name(sources) + ("" if not sources else f"_w{weight}")
        x, a, w = assemble(own, labels, sources, data, weight)
        entry = {"sumber": list(sources), "bobot": None if not sources else weight, **own_cv(frame, own, labels, sources, data, weight),
                 "uji": evaluate_sources(PartialHead().fit(x, a, w), data)}
        result[name] = entry
        print(name, {k: round(v, 3) for k, v in entry.items() if isinstance(v, float)}, round(entry["uji"]["skor"], 3), flush=True)
    base = result["sendiri"]
    for r in result.values():
        r["lolos_syarat"] = bool(base["cv_macro_f1"] - r["cv_macro_f1"] <= base["cv_sd_fold"])
    eligible = [(n, r) for n, r in result.items() if r["lolos_syarat"]]
    winner = max(eligible, key=lambda t: (round(t[1]["uji"]["skor"], 3), -(t[1]["bobot"] or 0), -len(t[1]["sumber"])))[0]
    atomic_json(OUT / "lintas_sumber.json", {"varian": result, "pemenang": winner, "n_latih": {s: int(len(data[s]["latih"][0])) for s in SOURCES},
                                              "aturan": __doc__.split("Ditetapkan SEBELUM dijalankan:")[1].split("Pembagian KQ")[0].strip()})
    print("PEMENANG:", winner)
    leave_one_out()


def leave_one_out():
    """Resep pemenang dilatih TANPA satu sumber, lalu dinilai pada sumber itu (domain benar-benar baru). Tidak ikut memilih pemenang."""
    path = OUT / "lintas_sumber.json"
    saved = json.loads(path.read_text())
    winner = saved["varian"][saved["pemenang"]]
    data, frame = load_sources(), load_frame()
    own, labels = np.load(OUT / "fitur.npz")["mobilenet_v2"], frame.label_idx.to_numpy()
    saved["tanpa_satu_sumber"] = {}
    for left_out in winner["sumber"]:
        sources = tuple(s for s in winner["sumber"] if s != left_out)
        model = PartialHead().fit(*assemble(own, labels, sources, data, winner["bobot"]))
        saved["tanpa_satu_sumber"][left_out] = {"dilatih_dengan": list(sources), **evaluate_sources(model, data)[left_out]}
        print("tanpa", left_out, saved["tanpa_satu_sumber"][left_out], flush=True)
    atomic_json(path, saved)


def nearest_train_similarity(kh):
    """Kosinus fitur tiap foto uji Khatun ke foto latih termirip pada bagian yang sama (proksi buah yang sama)."""
    z = kh["x"] / np.linalg.norm(kh["x"], axis=1, keepdims=True)
    near = np.full(len(z), np.nan)
    for part in np.unique(kh["bagian"]):
        test, train = (kh["bagian"] == part) & kh["uji"], (kh["bagian"] == part) & ~kh["uji"]
        near[test] = (z[test] @ z[train].T).max(1)
    return near


def twins():
    """Seberapa optimistis pembagian blok Khatun: nilai ulang pemenang tanpa foto uji yang punya kembaran di data latih.
    Tidak ikut memilih pemenang; ambang tidak dipilih, semuanya dilaporkan."""
    path = OUT / "lintas_sumber.json"
    saved = json.loads(path.read_text())
    winner = saved["varian"][saved["pemenang"]]
    data, frame, kh = load_sources(), load_frame(), np.load(OUT / "fitur_khatun.npz")
    own, labels = np.load(OUT / "fitur.npz")["mobilenet_v2"], frame.label_idx.to_numpy()
    model = PartialHead().fit(*assemble(own, labels, tuple(winner["sumber"]), data, winner["bobot"]))
    near = nearest_train_similarity(kh)
    pred = model.predict_proba(kh["x"]).argmax(1)
    out = {"catatan": "kosinus fitur MobileNetV2 ke foto latih termirip, bagian yang sama", "ambang": {}}
    for part, key in (("kualitas", "kq"), ("kematangan", "km")):
        test = (kh["bagian"] == part) & kh["uji"]
        out[key + "_median_kosinus"] = float(np.median(near[test]))
    for t in (None, 0.95, 0.9, 0.85, 0.8):
        keep = np.ones(len(near), bool) if t is None else ~(near >= t)
        kq = (kh["bagian"] == "kualitas") & kh["uji"] & keep
        km = (kh["bagian"] == "kematangan") & kh["uji"] & keep
        bad = kh["label"][kq] == "rotten"
        out["ambang"]["semua" if t is None else str(t)] = {
            "kq_n": int(kq.sum()), "kq_akurasi_seimbang": balanced(bad, pred[kq] != SEGAR) if bad.any() and (~bad).any() else None,
            "km_n": int(km.sum()), "km_tidak_dituduh_rusak": float((pred[km] == SEGAR).mean()) if km.any() else None}
    saved["kembaran_khatun"] = out
    atomic_json(path, saved)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"fitur": build_cache, "hitung": run, "tanpa": leave_one_out, "kembaran": twins}[sys.argv[1] if len(sys.argv) > 1 else "hitung"]()
