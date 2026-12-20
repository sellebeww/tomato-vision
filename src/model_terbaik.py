"""Rakit model terbaik hasil perbandingan dan ekspor ke situs.

    python -m src.model_terbaik [--site site]

Model: MobileNetV2 ImageNet (beku) + regresi logistik, dilatih pada 300 foto sendiri + sumber eksternal CC BY 4.0
berbobot kecil dengan label parsial (src.lintas_sumber; varian pemenang dibaca dari lintas_sumber.json,
kriteria ditetapkan sebelum percobaan).
1. Satu jaringan Keras: piksel [0,1] -> Rescaling -> MobileNetV2 -> Dense softmax (scaler dilipat ke bobot).
2. Suhu kalibrasi dan ambang "perlu tinjauan" dari prediksi out-of-fold pada foto sendiri (bukan data latih).
3. Ekspor lewat src.export_web (gerbang paritas Keras vs graf JS), salinan Keras ke models/release/,
   dan ringkasan singkat untuk web di site/data/perbandingan.json.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from src import export_web as web
from src.artifacts import atomic_json
from src.config import CLASS_NAMES, ExperimentConfig
from src.cv_study import review_threshold
from src.evaluate import fit_temperature, group_bootstrap, metrics, temperature_scale
from src.gabung_eksternal import HEAD_C
from src.lintas_sumber import PartialHead, assemble, load_sources
from src.perbandingan_model import FOLDS, OUT, REPEATS, folds_for, load_frame

SIZE = 224
MODEL_ID = "mobilenet_v2_lr"


def oof(own, labels, frame, sources, data, weight, repeat):
    fold, probs = folds_for(frame, repeat), np.zeros((len(labels), 3))
    for k in range(FOLDS):
        test = fold == k
        x, allowed, w = assemble(own[~test], labels[~test], sources, data, weight)
        probs[test] = PartialHead().fit(x, allowed, w).predict_proba(own[test])
    return probs


def head_weights(own, labels, sources, data, weight):
    fitted = PartialHead().fit(*assemble(own, labels, sources, data, weight))
    scaler, head = fitted.scaler, fitted.head
    kernel = (head.coef_ / scaler.scale_).T                       # scaler dilipat ke Dense
    bias = head.intercept_ - (scaler.mean_ / scaler.scale_) @ head.coef_.T
    return kernel.astype("float32"), bias.astype("float32")


def build_keras(kernel, bias):
    import tensorflow as tf
    inputs = tf.keras.Input(shape=(SIZE, SIZE, 3), name="rgb_0_to_1")
    x = tf.keras.layers.Rescaling(2.0, offset=-1.0, name="ke_minus1_1")(inputs)
    base = tf.keras.applications.MobileNetV2(input_tensor=x, include_top=False, pooling="avg", weights="imagenet")
    base.trainable = False
    outputs = tf.keras.layers.Dense(3, activation="softmax", name="class_probabilities")(base.output)
    model = tf.keras.Model(inputs, outputs, name="tomato_mobilenet_v2_lr")
    model.get_layer("class_probabilities").set_weights([kernel, bias])
    return model


NAMES = {"mobilenet_v2": "MobileNetV2", "efficientnet_b0": "EfficientNetB0", "resnet50": "ResNet50", "densenet121": "DenseNet121",
         "convnext_tiny": "ConvNeXt-Tiny", "regresi_logistik": "regresi logistik", "svm_rbf": "SVM RBF", "random_forest": "Random Forest",
         "extra_trees": "Extra Trees", "hist_gradient_boosting": "Gradient Boosting", "knn_7": "kNN", "naive_bayes": "Naive Bayes",
         "lda": "LDA", "latar_saja": "hanya melihat latar", "mayoritas": "tebak kelas terbanyak",
         "cnn_baseline": "CNN dari nol (baseline)", "cnn_baseline_augmented": "CNN dari nol (+ augmentasi)", "cnn_regularized": "CNN dari nol (teregularisasi)"}


def pretty(name):
    if "+" in name:
        backbone, head = name.split("+")
        return f"{NAMES[backbone]} + {NAMES[head]}"
    return NAMES[name]


def comparison_rows(comparison, chosen_row):
    """Satu baris per model penting: 5 backbone + regresi logistik, SVM terbaik, klasik terbaik, CNN terbaik, acuan."""
    results = comparison["results"]
    best = lambda keys: max(keys, key=lambda k: results[k]["macro_f1"])
    transfer = [k for k, v in results.items() if v["family"] == "transfer"]
    names = ([k for k in transfer if k.endswith("regresi_logistik")] + [best([k for k in transfer if k.endswith("svm_rbf")])]
             + [best([k for k, v in results.items() if v["family"] == "klasik"])]
             + [best([k for k, v in results.items() if v["family"] == "cnn_dari_nol"])] + ["latar_saja", "mayoritas"])
    family = {"transfer": "transfer learning (fitur beku)", "klasik": "klasik (fitur warna)", "cnn_dari_nol": "CNN dari nol",
              "acuan": "acuan"}
    rows = [{"nama": pretty(n),
             "keluarga": family[results[n]["family"]], "macro_f1": results[n]["macro_f1"],
             "ci": results[n]["macro_f1_ci95_group_bootstrap"] or [0, 0], "terpilih": False} for n in names]
    return sorted(rows + [chosen_row], key=lambda r: -r["macro_f1"])


def cross_source_rows(cross, recipe):
    """Tiga uji lintas sumber: hanya foto sendiri, resep akhir tanpa sumber itu (domain baru), dan model akhir."""
    own, final, left = cross["varian"]["sendiri"]["uji"], recipe["uji"], cross["tanpa_satu_sumber"]
    spec = [("kq", "Foto meja dari pihak lain", "akurasi seimbang segar vs bukan segar", lambda u: u["akurasi_seimbang"]),
            ("pv", "Crop tomat busuk dari Roboflow", "akurasi seimbang busuk vs bukan", lambda u: u["akurasi_seimbang_busuk"]),
            ("km", "Tomat kebun yang sehat", "tidak dituduh rusak", lambda u: u["spesifisitas_segar"])]
    return [{"uji": name, "ukuran": measure, "n": final[key]["n"], "hanya_foto_sendiri": get(own[key]),
             "sumber_baru": get(left[key]), "model_akhir": get(final[key])} for key, name, measure, get in spec]


def ringkasan(comparison, cv):
    results = comparison["results"]
    best = lambda family: max((v["macro_f1"] for v in results.values() if v["family"] == family))
    plain_cnn = results["cnn_baseline"]["macro_f1"]
    bn = comparison["ablasi"]["cnn_baseline_bn09"]["macro_f1"]
    n = sum(v["family"] != "acuan" for v in results.values())
    comma = lambda x: f"{x:.2f}".replace(".", ",")
    lr = [v["macro_f1"] for k, v in results.items() if v["family"] == "transfer" and k.endswith("regresi_logistik")]
    return (f"Dari {n} model, transfer learning (fitur ImageNet beku + regresi logistik) paling baik: macro-F1 {comma(min(lr))} sampai {comma(max(lr))} "
            f"untuk lima backbone, yang hampir sama. Model di demo (MobileNetV2 + data eksternal) {comma(cv['macro_f1'])}. "
            f"CNN dari nol terbaik {comma(best('cnn_dari_nol'))}; dengan momentum BatchNorm bawaan Keras (0,99) hanya {comma(plain_cnn)}, "
            f"dan ablasi tanpa augmentasi dengan momentum 0,9 sudah {comma(bn)}. Model klasik terbaik {comma(best('klasik'))}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--site", default=str(web.SITE_DIR))
    site = Path(parser.parse_args().site)
    frame = load_frame()
    labels = frame.label_idx.to_numpy()
    own = np.load(OUT / "fitur.npz")["mobilenet_v2"]
    data = load_sources()
    comparison = json.loads((OUT / "perbandingan_model.json").read_text())
    cross = json.loads((OUT / "lintas_sumber.json").read_text())
    recipe = cross["varian"][cross["pemenang"]]
    sources, W = tuple(recipe["sumber"]), recipe["bobot"]
    n_external = sum(len(data[s]["latih"][0]) for s in sources)

    per_repeat = [oof(own, labels, frame, sources, data, W, r) for r in range(REPEATS)]   # CV foto sendiri
    pooled = [metrics(labels, p) for p in per_repeat]
    boot = group_bootstrap(frame, np.mean(per_repeat, 0), repeats=300)["macro_f1_95_percent_interval"]
    cv = {"accuracy": float(np.mean([m["accuracy"] for m in pooled])), "macro_f1": float(np.mean([m["macro_f1"] for m in pooled])),
          "macro_f1_sd_fold": recipe["cv_sd_fold"], "macro_f1_ci95_group_bootstrap": boot,
          "log_loss": float(np.mean([m["loss"] for m in pooled]))}
    temperature = fit_temperature(labels, per_repeat[0])
    calibrated = temperature_scale(per_repeat[0], temperature)
    threshold = review_threshold(calibrated.max(1), calibrated.argmax(1) == labels)

    kernel, bias = head_weights(own, labels, sources, data, W)
    model = build_keras(kernel, bias)
    run = OUT / "final"
    run.mkdir(parents=True, exist_ok=True)
    model.save(run / "model.keras")
    config = ExperimentConfig(image_size=SIZE, architecture="mobilenet_v2_lr", confidence_threshold=0.7)
    meta = {"config": config.__dict__, "classes": CLASS_NAMES, "temperature": temperature,
            "calibration": {"temperature": temperature, "fitted": True, "validation_images": int(len(labels)),
                            "validation_groups": int(frame.group_id.nunique()),
                            "note": "Suhu dari prediksi out-of-fold CV per-buah pada foto sendiri; belum dinilai pada data independen"},
            "review_threshold": threshold, "mode": "own", "production_ready": False,
            "model_parameters": int(model.count_params()),
            "dataset_fingerprint": hashlib.sha256(" ".join(sorted(frame.sha256)).encode()).hexdigest(),
            "runtime": {"backbone": "MobileNetV2 ImageNet (beku)", "head": f"regresi logistik C={HEAD_C}",
                        "data_eksternal": f"{n_external} gambar CC BY 4.0 dari {len(sources)} sumber (label parsial, EM), bobot {W}"}}
    atomic_json(run / "run.json", meta)

    from src.preprocessing import load_image
    check = [load_image(p, SIZE) for p in frame.filepath[::50]]
    shutil.rmtree(site / "data" / "models", ignore_errors=True)
    shutil.rmtree(web.RELEASE_DIR, ignore_errors=True)
    info = {"role": "selected", "label": "MobileNetV2 + regresi logistik", "cv": cv}
    entry = web.export_model(run, site / "data" / "models", MODEL_ID, info, check, web.RELEASE_DIR)
    web.write_release_manifest(web.RELEASE_DIR, MODEL_ID, [MODEL_ID])
    atomic_json(site / "data" / "models.json", {"default": MODEL_ID, "models": [entry]})
    web.write_model_info(site, [entry], MODEL_ID)
    for old in web.FIXTURE_DIR.glob("web_parity*.json"):
        old.unlink()
    cases = web.write_fixture(run, web.FIXTURE_DIR / f"web_parity_{MODEL_ID}.json", frame.filepath.tolist())

    chosen = {"nama": "MobileNetV2 + regresi logistik + data eksternal", "keluarga": "dipakai di demo", "macro_f1": cv["macro_f1"],
              "ci": boot, "terpilih": True}
    tie = comparison["selection"]["tied_within_one_sd"]
    summary = {"n_foto": comparison["n_images"], "n_grup": comparison["n_groups"],
               "ringkasan": ringkasan(comparison, cv),
               "model": comparison_rows(comparison, chosen),
               "catatan": f"Model yang dipakai di demo ditandai. {len(tie)} model teratas berselisih kurang dari 1 simpangan baku, jadi urutan di antaranya bukan bukti peringkat.",
               "lintas_sumber": cross_source_rows(cross, recipe), "n_eksternal": int(n_external),
               "batas": [
                   f"Data: {comparison['n_images']} foto dari {comparison['n_groups']} buah (tiap buah 3 kondisi). Asal foto belum terverifikasi; skor adalah bukti eksperimen, bukan jaminan.",
                   f"Skor dari validasi silang per buah ({comparison['folds']} lipatan × {comparison['repeats']} pengacakan; CNN dari nol hanya 1 pengacakan karena lambat dilatih). Tidak ada uji terkunci yang bersih.",
                   f"Tambahan {n_external} gambar dari 3 dataset publik (CC BY 4.0) berlabel lain: kematangan dan segar/busuk, bukan skala tiga tingkat. Label itu dipetakan sebagai asumsi dan dilatih sebagai himpunan (label parsial).",
                   f"Angka “sumber baru” dihitung dengan melatih tanpa sumber itu. Angka model akhir memakai foto uji yang tidak ikut latih, tetapi dari sumber yang sudah dikenal. Dataset Khatun tidak punya ID buah, jadi blok 12 foto dipakai sebagai kelompok. Bila foto uji yang punya kembaran mirip di data latih dibuang, akurasi seimbang foto meja tetap 0,95–0,96, jadi optimisme dari pendekatan ini kecil.",
                   "Kelas “tidak segar” hanya punya contoh pasti dari foto sendiri; di sumber lain ia hanya muncul sebagai salah satu pilihan label “bukan segar”."]}
    focus = OUT / "peta_fokus.json"
    if focus.exists():
        from src.peta_fokus import site_block
        summary["fokus"] = site_block(json.loads(focus.read_text()))
    atomic_json(site / "data" / "perbandingan.json", summary)
    print(f"suhu={temperature:.2f} ambang={threshold} bobot={entry['weights_bytes']/1e6:.1f} MB "
          f"paritas Keras={entry['keras_parity_max_abs_error']:.1e} fixture={cases} CV F1={cv['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
