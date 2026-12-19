"""Group-disjoint study: k-fold CV x seeds, frozen selection, final refit, locked test evaluated once.

Steps (each refuses to overwrite earlier artifacts). Put --root DIR before the step for a new study:
  python -m src.cv_study --root outputs/experiments/k2 protocol --bundle data/dataset_k2/<id>/bundle
  python -m src.cv_study --root ... sweep      # every protocol config x fold x seed (resumable, parallel workers)
  python -m src.cv_study --root ... summarize  # mean+-std, Wilson + group-bootstrap CI, reference baselines
  python -m src.cv_study --root ... select     # pre-declared rule, no test access
  python -m src.cv_study --root ... final      # refit selected (+ declared comparison) on all dev data
  python -m src.cv_study --root ... test       # score the locked test ONCE

With --bundle the grouping unit is one fruit, the locked test is the bundle's test split and the data must pass the
camera-provenance gate (scripts.ingest_kamera.verify_research). --latihan skips that gate for rehearsals; such a
study is marked research_data=false and cannot produce submission files. Without --bundle the historical own_v2
session protocol is built (needs its original local artifacts). Guide: docs/EKSPERIMEN.md.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import datetime as dt
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from src.artifacts import atomic_json
from src.config import CLASS_NAMES, ExperimentConfig, ROOT_DIR, resolve_path

OUT = ROOT_DIR / "outputs" / "experiments" / "own_v2"
SOURCE_MANIFEST = ROOT_DIR / "outputs" / "experiments" / "own_v1" / "baseline" / "dataset" / "manifest.csv"
SESSIONS = ROOT_DIR / "data" / "sessions.csv"
SEEDS = [42, 43, 44, 45, 46]
FOLDS = 5
TEST_SESSIONS = 2
SPIKE_LOSS = 3.0          # a validation loss above this in any epoch counts as a "spike"
REVIEW_TARGET_ACCURACY = 0.9

# own_v1 baseline settings (300 balanced draws per class per epoch, max 30 epochs, patience 10).
REFERENCE = ExperimentConfig(architecture="baseline", epochs=30, learning_rate=0.001, patience=10,
                             train_samples_per_class=300, threads=3)
STAGE1 = {
    "ref": REFERENCE,
    "lr0003": replace(REFERENCE, learning_rate=0.0003),
    "cosine": replace(REFERENCE, lr_schedule="cosine"),
    "bn09": replace(REFERENCE, bn_momentum=0.9),
    "aug": replace(REFERENCE, augment=True),
    "no_restore": replace(REFERENCE, restore_best=False),   # derived from the "ref" runs (last-epoch weights)
    "regularized": replace(REFERENCE, architecture="regularized", dropout=0.35),
}
DERIVED = {"no_restore": "ref__last"}   # same training trajectory, only the final weights differ
SELECTION_RULE = ("Highest mean OOF macro-F1 over seeds; if the runner-up is within one standard deviation, "
                  "prefer lower mean OOF log loss, then fewer parameters. Locked test is never read.")


# Study on camera data (one fruit = one group). Declared before any new photo existed.
K2_BASE = ExperimentConfig(epochs=40, patience=10, train_samples_per_class=120, threads=3)
K2_CONFIGS = {
    "baseline": replace(K2_BASE, architecture="baseline", augment=False),
    "baseline_augmented": replace(K2_BASE, architecture="baseline", augment=True, bn_momentum=0.9),
    "regularized": K2_BASE,
}
K2_SEEDS = [42, 43, 44]
K2_FOLDS = 5
LEDGER = "uji_terkunci.jsonl"   # next to the camera archive: which test photos have ever been scored
ATTESTED = "historical_owner_attested"


def verify_attested(frame, register=None):
    """Foto lama hanya boleh dipakai bila setiap hash tercatat sebagai gambar historis yang tercatat berdasarkan pernyataan pemilik."""
    from src.provenance import RECORDS, read
    path = resolve_path(register or RECORDS)
    known = {r["sha256"]: r["status_provenance"] for r in read(path)}
    wrong = sum(known.get(h) != ATTESTED for h in frame.sha256)
    if wrong:
        raise ValueError(f"{wrong} foto tidak berstatus {ATTESTED} di {path} (sintetis atau tidak dikenal ditolak)")


def read_protocol(root):
    path = root / "protocol.json"
    return json.loads(path.read_text()) if path.exists() else {}


def design(root):
    """(seeds, fold count) frozen in this study's protocol."""
    protocol = read_protocol(root)
    return protocol.get("seeds", SEEDS), len(protocol.get("folds", range(FOLDS)))


def configs(root=OUT):
    frozen = read_protocol(root).get("stage1_configs")
    found = {n: ExperimentConfig(**c) for n, c in frozen.items()} if frozen else dict(STAGE1)
    extra = root / "stage2_configs.json"
    if extra.exists():
        for name, item in json.loads(extra.read_text())["configs"].items():
            found[name] = ExperimentConfig(**item["config"])
    return found


# ------------------------------------------------------------------ protocol
def build_protocol(root=OUT):
    from src.preprocessing import load_image
    if (root / "protocol.json").exists():
        raise FileExistsError(f"{root}/protocol.json exists; protocol is frozen")
    frame = pd.read_csv(SOURCE_MANIFEST)
    frame["file"] = frame.filepath.map(lambda p: p.rsplit("/", 1)[-1].rsplit(".", 1)[0])
    sessions = pd.read_csv(SESSIONS)
    frame = frame.merge(sessions[["file", "session_id"]], on="file", how="left", validate="one_to_one")
    if frame.session_id.isna().any():
        raise ValueError("Every image needs a session_id in data/sessions.csv")
    b_sessions = sorted(s for s in frame.session_id.unique() if s.startswith("B"))
    rng = np.random.default_rng(42)
    order = [b_sessions[i] for i in rng.permutation(len(b_sessions))]
    test_sessions, dev_b = sorted(order[:TEST_SESSIONS]), order[TEST_SESSIONS:]
    fold_of = {s: i for i, part in enumerate(np.array_split(np.array(dev_b), FOLDS)) for s in part}
    frame["role"] = np.where(frame.session_id.isin(test_sessions), "test", "dev")
    frame["fold"] = frame.session_id.map(fold_of).fillna(-1).astype(int)
    for k in range(FOLDS):
        if set(frame[frame.fold == k].label) != set(CLASS_NAMES):
            raise ValueError(f"Fold {k} lacks a class")
    if set(frame[frame.role == "test"].label) != set(CLASS_NAMES):
        raise ValueError("Locked test lacks a class")
    if (frame.groupby("session_id").role.nunique() > 1).any() or (frame.groupby("session_id").fold.nunique() > 1).any():
        raise ValueError("A session spans roles or folds")
    root.mkdir(parents=True, exist_ok=True)
    tensors = np.stack([np.rint(load_image(resolve_path(p), REFERENCE.image_size) * 255).astype(np.uint8)
                        for p in frame.filepath])
    np.savez_compressed(root / "tensors.npz", x=tensors, y=frame.label_idx.to_numpy(np.int32))
    frame[["filepath", "file", "sha256", "label", "label_idx", "session_id", "role", "fold"]].to_csv(
        root / "frame.csv", index=False)
    counts = lambda part: part.label.value_counts().reindex(CLASS_NAMES).fillna(0).astype(int).to_dict()
    protocol = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "grouping": "session (data/sessions.csv); session A (30 wooden-table photos) treated as one fruit/session "
                    "per owner decision 2026-10-06, so it is always in training",
        "locked_test_sessions": test_sessions,
        "locked_test_sha256": sorted(frame[frame.role == "test"].sha256),
        "locked_test_counts": counts(frame[frame.role == "test"]),
        "folds": {str(k): sorted(s for s, f in fold_of.items() if f == k) for k in range(FOLDS)},
        "fold_counts": {str(k): counts(frame[frame.fold == k]) for k in range(FOLDS)},
        "always_train_sessions": sorted(s for s in frame.session_id.unique() if not s.startswith("B")),
        "seeds": SEEDS, "spike_val_loss": SPIKE_LOSS,
        "stage1_configs": {n: c.to_dict() for n, c in STAGE1.items()},
        "selection_rule": SELECTION_RULE,
        "deviation_from_own_v1": "100 instead of 300 balanced draws per class per epoch (compute budget); "
                                 "max 30 epochs, patience 10 as in own_v1",
        "known_bias": "Each fold's validation sessions also drive early stopping, so CV scores are optimistic; "
                      "the locked test is the unbiased check",
        "class_weight": "Not applicable: every fold's training set is exactly balanced (verified below)",
        "train_class_counts_per_fold": {str(k): counts(frame[(frame.role == "dev") & (frame.fold != k)])
                                        for k in range(FOLDS)},
    }
    atomic_json(root / "protocol.json", protocol)
    return protocol


def build_bundle_protocol(bundle, root, archive=None, rehearsal=False, configs=None, seeds=None, folds=K2_FOLDS,
                          attested=False, register=None):
    """Freeze a study on one prepared bundle: its test split stays locked, the rest is split into fruit-disjoint folds."""
    from sklearn.model_selection import StratifiedGroupKFold
    from src.manifest import load_bundle
    from src.preprocessing import load_image
    if (root / "protocol.json").exists():
        raise FileExistsError(f"{root}/protocol.json exists; protocol is frozen")
    bundle = resolve_path(bundle)
    if rehearsal and attested:
        raise ValueError("Pilih salah satu: latihan atau foto lama")
    if rehearsal or attested:
        frame, meta = load_bundle(bundle)
        archive = None
        if attested:
            from src.provenance import RECORDS
            register = resolve_path(register or RECORDS)
            verify_attested(frame, register)
    else:
        from scripts.ingest_kamera import ARCHIVE, verify_research
        archive = resolve_path(archive or ARCHIVE)
        frame, meta = verify_research(bundle, archive)
        if not meta.get("final"):
            raise ValueError("Studi penelitian memerlukan dataset final: python -m scripts.ingest_kamera bangun --final")
    configs, seeds = configs or K2_CONFIGS, list(seeds or K2_SEEDS)
    frame = frame.reset_index(drop=True)
    frame["file"] = frame.filepath.map(lambda p: p.rsplit("/", 1)[-1].rsplit(".", 1)[0])
    frame["session_id"] = frame.group_id          # grouping unit of this study
    frame["role"] = np.where(frame.split == "test", "test", "dev")
    frame["fold"] = -1
    dev = np.flatnonzero(frame.role == "dev")
    splitter = StratifiedGroupKFold(folds)  # shuffle=True di sklearn 1.5.0 merusak stratifikasi
    for k, (_, held) in enumerate(splitter.split(dev, frame.label_idx.iloc[dev], frame.group_id.iloc[dev])):
        frame.loc[dev[held], "fold"] = k
    for k in range(folds):
        if set(frame[frame.fold == k].label) != set(CLASS_NAMES):
            raise ValueError(f"Fold {k} lacks a class; collect more fruits per class")
    if (frame.groupby("session_id").role.nunique() > 1).any() or (frame.groupby("session_id").fold.nunique() > 1).any():
        raise ValueError("A fruit spans roles or folds")
    root.mkdir(parents=True, exist_ok=True)
    size = {c.image_size for c in configs.values()}
    if len(size) != 1:
        raise ValueError("All configs of one study must share image_size")
    tensors = np.stack([np.rint(load_image(p, min(size)) * 255).astype(np.uint8) for p in frame.filepath])
    np.savez_compressed(root / "tensors.npz", x=tensors, y=frame.label_idx.to_numpy(np.int32))
    frame[["filepath", "file", "sha256", "label", "label_idx", "session_id", "role", "fold"]].to_csv(
        root / "frame.csv", index=False)
    counts = lambda part: part.label.value_counts().reindex(CLASS_NAMES).fillna(0).astype(int).to_dict()
    test = frame[frame.role == "test"]
    protocol = {
        "created": dt.datetime.now().isoformat(timespec="seconds"), "study": "k2",
        "research_data": not (rehearsal or attested), "bundle": str(bundle), "archive": str(archive) if archive else None,
        "dataset_fingerprint": meta["fingerprint"],
        "grouping": "one physical fruit (plus dHash near-duplicate components); a fruit never spans test, folds or training",
        "locked_test_sessions": sorted(test.session_id.unique()), "locked_test_sha256": sorted(test.sha256),
        "locked_test_counts": counts(test),
        "folds": {str(k): sorted(frame[frame.fold == k].session_id.unique()) for k in range(folds)},
        "fold_counts": {str(k): counts(frame[frame.fold == k]) for k in range(folds)},
        "seeds": seeds, "spike_val_loss": SPIKE_LOSS,
        "stage1_configs": {n: c.to_dict() for n, c in configs.items()},
        "selection_rule": SELECTION_RULE,
        "known_bias": "Each fold's validation fruits also drive early stopping, so CV scores are optimistic; "
                      "the locked test is the unbiased check, and it is small",
    }
    if attested:
        protocol.update(data_status=ATTESTED, register=str(register))
    atomic_json(root / "protocol.json", protocol)
    return protocol


def load_data(root=OUT):
    data = np.load(root / "tensors.npz")
    return pd.read_csv(root / "frame.csv"), data["x"], data["y"]


def set_seed(config):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(config.seed)
    tf.config.experimental.enable_op_determinism()
    try:
        tf.config.threading.set_intra_op_parallelism_threads(config.threads)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        pass


# ------------------------------------------------------------------ one CV run
def run_one(name, fold, seed, root=OUT):
    from src.evaluate import predict_batches
    from src.model import build_model
    from src.train import fit_loop
    target = root / "runs" / name / f"f{fold}_s{seed}.json"
    if target.exists():
        return json.loads(target.read_text())
    frame, x, y = load_data(root)
    config = replace(configs(root)[name], seed=seed)
    set_seed(config)
    train = ((frame.role == "dev") & (frame.fold != fold)).to_numpy()
    val = (frame.fold == fold).to_numpy()
    xt, xv = x[train].astype("float32") / 255, x[val].astype("float32") / 255
    model = build_model(config=config)
    started = time.monotonic()
    best = {}
    history = fit_loop(model, xt, y[train], replace(config, restore_best=False), validation=(xv, y[val]), verbose=False,
                       on_improve=lambda m: best.__setitem__("weights", m.get_weights()))
    elapsed = time.monotonic() - started
    common = {"config": name, "fold": fold, "seed": seed, "files": frame.file[val].tolist(),
              "sessions": frame.session_id[val].tolist(), "labels": y[val].tolist(), "history": history,
              "epochs_run": len(history["loss"]), "parameters": int(model.count_params()), "elapsed_seconds": elapsed}
    last = {**common, "config": name + "__last", "probs": predict_batches(model, xv).astype(float).tolist(),
            "train_accuracy": float((predict_batches(model, xt).argmax(1) == y[train]).mean()),
            "best_epoch": len(history["loss"]), "weights": "last epoch"}
    if config.restore_best:
        model.set_weights(best["weights"])
    result = {**common, "probs": predict_batches(model, xv).astype(float).tolist(),
              "train_accuracy": float((predict_batches(model, xt).argmax(1) == y[train]).mean()),
              "best_epoch": history["best_epoch"], "weights": "best validation loss" if config.restore_best else "last epoch"}
    atomic_json(root / "runs" / (name + "__last") / f"f{fold}_s{seed}.json", last)
    atomic_json(target, result)
    return result


def sweep(names, workers=2, root=OUT):
    names = [n for n in names if n not in DERIVED]
    seeds, folds = design(root)
    jobs = [(n, f, s) for n in names for s in seeds for f in range(folds)
            if not (root / "runs" / n / f"f{f}_s{s}.json").exists()]
    print(f"{len(jobs)} runs pending", flush=True)
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    def launch(job):
        name, fold, seed = job
        with open(logs / f"{name}_f{fold}_s{seed}.log", "w") as log:
            code = subprocess.run([sys.executable, "-u", "-m", "src.cv_study", "--root", str(root),
                                   "worker", name, str(fold), str(seed)],
                                  cwd=ROOT_DIR, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"{'done' if code == 0 else 'FAILED'} {name} fold {fold} seed {seed}", flush=True)
        return code

    with ThreadPoolExecutor(workers) as pool:
        codes = list(pool.map(launch, jobs))
    if any(codes):
        raise SystemExit(f"{sum(1 for c in codes if c)} runs failed; see {logs}")


# ------------------------------------------------------------------ statistics
def wilson(successes, n, z=1.959964):
    if n == 0:
        return [0.0, 1.0]
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(max(0, centre - half)), float(min(1, centre + half))]


def review_threshold(confidence, correct, target=REVIEW_TARGET_ACCURACY):
    """Lowest confidence cut-off whose accepted predictions reach the target accuracy (OOF data only)."""
    order = np.argsort(-confidence)
    conf, ok = confidence[order], correct[order]
    best = None
    for i in range(1, len(conf) + 1):
        if ok[:i].mean() >= target and (i == len(conf) or conf[i - 1] > conf[i]):
            best = (float(conf[i - 1]), i / len(conf), float(ok[:i].mean()))
    return None if best is None else {"threshold": best[0], "coverage": best[1], "accepted_accuracy": best[2],
                                      "target_accuracy": target}


def summarize_config(name, root=OUT):
    from src.evaluate import metrics
    files = sorted((root / "runs" / DERIVED.get(name, name)).glob("f*_s*.json"))
    runs = [json.loads(p.read_text()) for p in files]
    seeds, folds = design(root)
    if len(runs) != folds * len(seeds):
        return {"name": name, "complete": False, "runs": len(runs)}
    per_seed, pooled_labels, pooled_probs, sessions_all = [], [], [], None
    for seed in seeds:
        parts = sorted((r for r in runs if r["seed"] == seed), key=lambda r: r["fold"])
        labels = np.concatenate([r["labels"] for r in parts])
        probs = np.concatenate([r["probs"] for r in parts])
        sessions = sum((r["sessions"] for r in parts), [])
        m = metrics(labels, probs)
        per_seed.append({"seed": seed, **{k: m[k] for k in ("accuracy", "macro_f1", "loss", "expected_calibration_error")},
                         "correct": (probs.argmax(1) == labels).astype(int).tolist()})
        pooled_labels.append(labels); pooled_probs.append(probs); sessions_all = sessions
    labels, probs = np.concatenate(pooled_labels), np.concatenate(pooled_probs)
    pooled = metrics(labels, probs)
    n = len(pooled_labels[0])
    acc = np.array([s["accuracy"] for s in per_seed])
    # Session bootstrap of the seed-averaged accuracy: resample the development B sessions.
    correct = np.array([s["correct"] for s in per_seed]).mean(axis=0)
    session_ids = np.array(sessions_all)
    unique = np.unique(session_ids)
    rng = np.random.default_rng(0)
    boots = [np.concatenate([correct[session_ids == s] for s in rng.choice(unique, len(unique))]).mean()
             for _ in range(5000)]
    spikes = [max(r["history"]["val_loss"]) for r in runs]
    stat = lambda key: {"mean": float(np.mean([s[key] for s in per_seed])), "std": float(np.std([s[key] for s in per_seed], ddof=1))}
    return {
        "name": name, "complete": True, "config": configs(root)[name].to_dict(), "parameters": runs[0]["parameters"],
        "oof_images_per_seed": n, "sessions": int(len(unique)),
        "accuracy": stat("accuracy"), "macro_f1": stat("macro_f1"), "loss": stat("loss"),
        "ece": stat("expected_calibration_error"),
        "accuracy_wilson95_mean_seed": wilson(round(acc.mean() * n), n),
        "accuracy_session_bootstrap95": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
        "per_seed": [{k: v for k, v in s.items() if k != "correct"} for s in per_seed],
        "pooled_over_seeds": {"report": pooled["report"], "confusion_matrix": pooled["confusion_matrix"],
                              "n_predictions": pooled["n_images"]},
        "stability": {"max_val_loss_median": float(np.median(spikes)), "max_val_loss_worst": float(np.max(spikes)),
                      "runs_with_spike": int(sum(v > SPIKE_LOSS for v in spikes)), "runs": len(runs),
                      "best_epoch_median": float(np.median([r["best_epoch"] for r in runs])),
                      "epochs_run_mean": float(np.mean([r["epochs_run"] for r in runs])),
                      "train_accuracy_mean": float(np.mean([r["train_accuracy"] for r in runs]))},
        "review_threshold": review_threshold(probs.max(1), probs.argmax(1) == labels),
        "minutes_per_run": float(np.mean([r["elapsed_seconds"] for r in runs]) / 60),
    }


def cv_references(root):
    """Majority, colour and background-only baselines on the same development folds."""
    from src.baselines import reference_scores
    frame, x, y = load_data(root)
    dev = (frame.role == "dev").to_numpy()
    splits = [(dev & (frame.fold != k).to_numpy(), (frame.fold == k).to_numpy()) for k in range(design(root)[1])]
    return reference_scores(x, y, splits)


def summarize(root=OUT):
    rows = [summarize_config(n, root) for n in configs(root)]
    done = [r for r in rows if r["complete"]]
    summary = {"generated": dt.datetime.now().isoformat(timespec="seconds"),
               "configs": rows, "selection_rule": SELECTION_RULE}
    if read_protocol(root).get("study") == "k2":
        summary["references"] = cv_references(root)
    atomic_json(root / "cv_summary.json", summary)
    fmt = lambda s, d=3: f"{s['mean']:.{d}f} ± {s['std']:.{d}f}"
    lines = ["| Konfigurasi | Param | Val acc (mean ± std) | Wilson 95% | Bootstrap sesi 95% | Macro-F1 | Val loss | ECE | Run dgn spike >3 | Max val loss (median) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in done:
        w, b = r["accuracy_wilson95_mean_seed"], r["accuracy_session_bootstrap95"]
        lines.append(f"| {r['name']} | {r['parameters']:,} | {fmt(r['accuracy'])} | {w[0]:.2f}–{w[1]:.2f} | {b[0]:.2f}–{b[1]:.2f} | "
                     f"{fmt(r['macro_f1'])} | {fmt(r['loss'])} | {fmt(r['ece'])} | {r['stability']['runs_with_spike']}/{r['stability']['runs']} | "
                     f"{r['stability']['max_val_loss_median']:.2f} |")
    (root / "ablation_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return rows


def select(names, also_report=(), root=OUT):
    if (root / "selection.json").exists():
        raise FileExistsError("Selection already frozen")
    rows = {r["name"]: r for r in json.loads((root / "cv_summary.json").read_text())["configs"] if r["complete"]}
    missing = [n for n in names if n not in rows]
    if missing:
        raise ValueError(f"Incomplete configs: {missing}")
    ranked = sorted((rows[n] for n in names), key=lambda r: -r["macro_f1"]["mean"])
    top = ranked[0]
    tied = [r for r in ranked if top["macro_f1"]["mean"] - r["macro_f1"]["mean"] <= top["macro_f1"]["std"]]
    winner = sorted(tied, key=lambda r: (r["loss"]["mean"], r["parameters"]))[0]
    selection = {"selected": winner["name"], "frozen": dt.datetime.now().isoformat(timespec="seconds"),
                 "rule": SELECTION_RULE, "considered": names,
                 "tied_within_one_std": [r["name"] for r in tied], "test_accessed": False,
                 "also_report": [n for n in also_report if n != winner["name"]]}
    atomic_json(root / "selection.json", selection)
    return selection


def group_metrics(frame, labels, probs):
    """Photos of one fruit are not independent: average the angles of each fruit-condition, then score."""
    from src.evaluate import metrics
    keys = [f"{g}|{l}" for g, l in zip(frame.session_id, frame.label)]
    index = {k: np.flatnonzero(np.array(keys) == k) for k in sorted(set(keys))}
    truth = np.array([labels[i[0]] for i in index.values()])
    mean = np.stack([probs[i].mean(0) for i in index.values()])
    full = metrics(truth, mean)
    correct = int((mean.argmax(1) == truth).sum())
    return {"n": len(truth), "correct": correct, "accuracy": full["accuracy"], "macro_f1": full["macro_f1"],
            "accuracy_wilson95": wilson(correct, len(truth)), "confusion_matrix": full["confusion_matrix"],
            "rows": [{"group_condition": k, "label": CLASS_NAMES[t], "prediction": CLASS_NAMES[int(p.argmax())],
                      "confidence": float(p.max())} for k, t, p in zip(index, truth, mean)]}


# ------------------------------------------------------------------ final refit + locked test
def final_dir(name, selection, root=OUT):
    return root / "final" if name == selection["selected"] else root / "final_extra" / name


def final_plan(name, root=OUT):
    runs = [json.loads(p.read_text()) for p in (root / "runs" / DERIVED.get(name, name)).glob("f*_s*.json")]
    epochs = int(np.median([r["best_epoch"] for r in runs]))
    width = max(len(r["history"]["learning_rate"]) for r in runs)
    padded = [r["history"]["learning_rate"] + [r["history"]["learning_rate"][-1]] * (width - len(r["history"]["learning_rate"]))
              for r in runs]
    return {"config": name, "epochs": epochs, "lr_trajectory": np.median(np.array(padded), axis=0)[:epochs].tolist(),
            "seeds": design(root)[0],
            "basis": f"median best epoch and median per-epoch learning rate of the {len(runs)} CV runs; no validation data"}


def final(root=OUT, workers=2):
    selection = json.loads((root / "selection.json").read_text())
    names = [selection["selected"]] + selection.get("also_report", [])
    plans = {n: final_plan(n, root) for n in names}
    atomic_json(root / "final_plan.json", plans)
    jobs = [(n, s) for n in names for s in design(root)[0] if not (final_dir(n, selection, root) / f"seed{s}" / "model.keras").exists()]
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    def launch(job):
        name, seed = job
        with open(logs / f"final_{name}_s{seed}.log", "w") as log:
            code = subprocess.run([sys.executable, "-u", "-m", "src.cv_study", "--root", str(root),
                                   "final-worker", name, str(seed)],
                                  cwd=ROOT_DIR, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"{'done' if code == 0 else 'FAILED'} final {name} seed {seed}", flush=True)
        return code

    with ThreadPoolExecutor(workers) as pool:
        if any(list(pool.map(launch, jobs))):
            raise SystemExit("A final refit failed; see logs")
    return {n: {k: v for k, v in p.items() if k != "lr_trajectory"} for n, p in plans.items()}


def final_worker(name, seed, root=OUT):
    import platform
    import keras
    import tensorflow as tf
    from src.evaluate import metrics, predict_batches
    from src.model import build_model
    from src.train import fit_loop, plot_learning_curve
    plan = json.loads((root / "final_plan.json").read_text())[name]
    selection = json.loads((root / "selection.json").read_text())
    summary = {r["name"]: r for r in json.loads((root / "cv_summary.json").read_text())["configs"] if r["complete"]}
    chosen = summary[name]
    frame, x, y = load_data(root)
    config = replace(configs(root)[name], seed=seed)
    set_seed(config)
    dev = (frame.role == "dev").to_numpy()
    xd = x[dev].astype("float32") / 255
    model = build_model(config=config)
    started = time.monotonic()
    history = fit_loop(model, xd, y[dev], config, lr_trajectory=plan["lr_trajectory"], fixed_epochs=plan["epochs"],
                       verbose=False)
    run = final_dir(name, selection, root) / f"seed{seed}"
    run.mkdir(parents=True, exist_ok=True)
    model.save(run / "model.keras")
    train_metrics = metrics(y[dev], predict_batches(model, xd))
    meta = {"config": config.to_dict(), "classes": CLASS_NAMES, "temperature": 1.0,
            "calibration": {"temperature": 1.0, "fitted": False,
                            "note": "Raw softmax; review threshold calibrated on CV out-of-fold predictions"},
            "temperature_note": "Raw softmax retained",
            "dataset_fingerprint": hashlib.sha256((root / "frame.csv").read_bytes()).hexdigest(),
            "mode": "own", "study": read_protocol(root).get("study", "own_v2"), "config_name": name,
            "research_data": read_protocol(root).get("research_data"),
            "bundle_fingerprint": read_protocol(root).get("dataset_fingerprint"), "role": "selected" if name == selection["selected"] else "comparison",
            "selection": selection, "best_epoch": plan["epochs"], "epochs_run": len(history["loss"]),
            "elapsed_seconds": time.monotonic() - started, "train_unique": int(dev.sum()),
            "model_parameters": int(model.count_params()), "train_clean": train_metrics,
            "cv": {k: chosen[k] for k in ("accuracy", "macro_f1", "loss", "ece", "accuracy_wilson95_mean_seed",
                                          "accuracy_session_bootstrap95", "oof_images_per_seed")},
            "validation": {"accuracy": chosen["accuracy"]["mean"], "macro_f1": chosen["macro_f1"]["mean"],
                           "loss": chosen["loss"]["mean"],
                           "note": f"mean over {len(design(root)[0])} seeds of {design(root)[1]}-fold group-disjoint CV"},
            "review_threshold": chosen["review_threshold"],
            "runtime": {"python": platform.python_version(), "tensorflow": tf.__version__, "keras": keras.__version__},
            "weights": "random initialization; no pretrained weights", "production_ready": False}
    atomic_json(run / "run.json", meta)
    # Without validation the val_* series are NaN placeholders, which strict JSON cannot hold.
    atomic_json(run / "history.json", {k: v for k, v in history.items() if not k.startswith("val_")})
    plot_learning_curve(history, run / "learning_curve.png")


def test_once(root=OUT):
    """Scores the locked test exactly once for every declared final model and seed. Refuses to run again."""
    import tensorflow as tf
    from src.evaluate import group_bootstrap, metrics, predict_batches
    target = root / "test_evaluation.json"
    if target.exists():
        raise FileExistsError("Locked test has already been evaluated; it must not be re-run")
    selection = json.loads((root / "selection.json").read_text())
    protocol = json.loads((root / "protocol.json").read_text())
    frame, x, y = load_data(root)
    test = (frame.role == "test").to_numpy()
    if sorted(frame.sha256[test]) != protocol["locked_test_sha256"]:
        raise ValueError("Locked test changed since the protocol was frozen")
    ledger = None
    if protocol.get("research_data"):
        from scripts.ingest_kamera import verify_research
        verify_research(protocol["bundle"], protocol["archive"])
        ledger = resolve_path(protocol["archive"]).parent / LEDGER
    elif protocol.get("data_status") == ATTESTED:
        verify_attested(frame, protocol["register"])
        ledger = resolve_path(protocol["register"]).parent.parent / LEDGER
    if ledger:
        seen = {h for line in (ledger.read_text().splitlines() if ledger.exists() else [])
                for h in json.loads(line)["test_sha256"]}
        if seen & set(protocol["locked_test_sha256"]):
            raise ValueError(f"Foto test ini sudah pernah dinilai (lihat {ledger}); test hanya boleh dinilai sekali")
    xt, yt, n = x[test].astype("float32") / 255, y[test], int(test.sum())
    from PIL import Image, ImageFilter
    scenarios = {"darker": np.clip(xt * .8, 0, 1), "brighter": np.clip(xt * 1.2, 0, 1),
                 "blur": np.stack([np.asarray(Image.fromarray((im * 255).astype("uint8")).filter(ImageFilter.GaussianBlur(1)),
                                              dtype=np.float32) / 255 for im in xt])}   # same perturbations as own_v1
    models, rows = {}, []
    seeds = design(root)[0]
    for name in [selection["selected"]] + selection.get("also_report", []):
        per_seed = []
        mean_probs = np.zeros((n, len(CLASS_NAMES)))
        for seed in seeds:
            model = tf.keras.models.load_model(final_dir(name, selection, root) / f"seed{seed}" / "model.keras", compile=False)
            probs = predict_batches(model, xt)
            mean_probs += probs / len(seeds)
            m = metrics(yt, probs)
            robust = {k: metrics(yt, predict_batches(model, v)) for k, v in scenarios.items()}
            per_seed.append({"seed": seed, **{k: m[k] for k in ("accuracy", "macro_f1", "loss", "expected_calibration_error",
                                                                 "confusion_matrix", "report")},
                             "robustness": {k: {"accuracy": r["accuracy"], "macro_f1": r["macro_f1"], "loss": r["loss"]}
                                            for k, r in robust.items()}})
            for i, f in enumerate(frame.file[test]):
                rows.append({"model": name, "seed": seed, "file": f, "label": CLASS_NAMES[yt[i]],
                             "prediction": CLASS_NAMES[int(probs[i].argmax())],
                             **{"prob_" + c: float(probs[i][j]) for j, c in enumerate(CLASS_NAMES)}})
        stat = lambda key: {"mean": float(np.mean([s[key] for s in per_seed])), "std": float(np.std([s[key] for s in per_seed], ddof=1))}
        acc = stat("accuracy")
        models[name] = {"role": "selected" if name == selection["selected"] else "comparison", "n_images": n,
                        "accuracy": acc, "macro_f1": stat("macro_f1"), "loss": stat("loss"),
                        "ece": stat("expected_calibration_error"),
                        "accuracy_wilson95_mean_seed": wilson(round(acc["mean"] * n), n),
                        "confusion_matrix_pooled": np.sum([s["confusion_matrix"] for s in per_seed], axis=0).tolist(),
                        "robustness": {k: {m: {"mean": float(np.mean([s["robustness"][k][m] for s in per_seed])),
                                               "std": float(np.std([s["robustness"][k][m] for s in per_seed], ddof=1))}
                                           for m in ("accuracy", "macro_f1", "loss")} for k in scenarios},
                        "per_seed": per_seed,
                        "per_group": group_metrics(frame[test], yt, mean_probs),
                        "group_bootstrap": group_bootstrap(
                            frame[test].assign(group_id=frame.session_id[test]).reset_index(drop=True), mean_probs)}
    pd.DataFrame(rows).to_csv(root / "test_predictions.csv", index=False)
    references = None
    if protocol.get("study") == "k2":
        from src.baselines import reference_scores
        references = reference_scores(x, y, [((frame.role == "dev").to_numpy(), test)])
    result = {"evaluated": dt.datetime.now().isoformat(timespec="seconds"), "selected": selection["selected"],
              "research_data": protocol.get("research_data"), "references": references,
              "selection_frozen": selection["frozen"], "n_images": n, "sessions": protocol["locked_test_sessions"],
              "models": models,
              "note": "Evaluated once after selection.json was frozen; test images were never used for training, "
                      "early stopping, threshold calibration or model selection. Comparison models were declared "
                      "in selection.json before this evaluation."}
    atomic_json(target, result)
    if ledger:
        with ledger.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"waktu": result["evaluated"], "studi": str(root),
                                     "test_sha256": protocol["locked_test_sha256"]}) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=OUT, help="study directory (default: historical own_v2)")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("protocol"); b.add_argument("--bundle"); b.add_argument("--latihan", action="store_true")
    b.add_argument("--foto-lama", action="store_true", help="gambar historis yang tercatat berdasarkan pernyataan pemilik (docs/PROVENANCE.md)")
    p = sub.add_parser("sweep"); p.add_argument("--configs", nargs="+"); p.add_argument("--workers", type=int, default=2)
    w = sub.add_parser("worker"); w.add_argument("name"); w.add_argument("fold", type=int); w.add_argument("seed", type=int)
    sub.add_parser("summarize")
    s = sub.add_parser("select"); s.add_argument("--configs", nargs="+")
    s.add_argument("--also-report", nargs="*", default=[], help="Comparison models refit and tested alongside the winner")
    f = sub.add_parser("final"); f.add_argument("--workers", type=int, default=2)
    fw = sub.add_parser("final-worker"); fw.add_argument("name"); fw.add_argument("seed", type=int)
    sub.add_parser("test")
    a = parser.parse_args()
    root = resolve_path(a.root)
    try:
        if a.command == "protocol":
            if a.bundle:
                result = build_bundle_protocol(a.bundle, root, rehearsal=a.latihan, attested=a.foto_lama)
                result = {k: v for k, v in result.items() if k != "locked_test_sha256"}
            else:
                if a.latihan or a.foto_lama:
                    raise ValueError("--latihan dan --foto-lama memerlukan --bundle")
                result = build_protocol(root)
            print(json.dumps(result, indent=2))
        elif a.command == "sweep":
            names = a.configs or list(configs(root))
            unknown = set(names) - set(configs(root))
            if unknown:
                raise ValueError(f"Unknown configs: {sorted(unknown)}")
            sweep(names, a.workers, root)
        elif a.command == "worker":
            r = run_one(a.name, a.fold, a.seed, root)
            print(json.dumps({k: r[k] for k in ("config", "fold", "seed", "best_epoch", "epochs_run", "elapsed_seconds")}))
        elif a.command == "summarize":
            summarize(root)
        elif a.command == "select":
            print(json.dumps(select(a.configs or list(configs(root)), a.also_report, root), indent=2))
        elif a.command == "final":
            print(json.dumps(final(root, workers=a.workers), indent=2))
        elif a.command == "final-worker":
            final_worker(a.name, a.seed, root)
        elif a.command == "test":
            result = test_once(root)
            print(json.dumps({n: {k: v for k, v in m.items() if k not in ("per_seed", "per_group")}
                              for n, m in result["models"].items()}, indent=2))
    except (ValueError, FileExistsError, FileNotFoundError) as error:
        raise SystemExit(str(error))


if __name__ == "__main__":
    main()
