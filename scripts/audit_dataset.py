"""Audit dataset siap latih: provenance, kebocoran, kualitas foto, confounding, dan pembanding tanpa CNN.

    python -m scripts.audit_dataset --bundle data/dataset_k2/<id>/bundle
    python -m scripts.audit_dataset --bundle data/training/utama/bundle --latihan   # data non-kamera

Statistik piksel dan pembanding hanya memakai buah di luar test. Hasil: audit.json dan gambar.
"""
import argparse
import json

import numpy as np

from scripts.ingest_kamera import ARCHIVE, NOTES, confounds, read_notes, read_register, verify_research
from src.artifacts import atomic_json
from src.config import CLASS_NAMES, OUTPUTS_DIR, resolve_path
from src.manifest import load_bundle
from src.preprocessing import load_image
from src.quality import assess_quality

COLORS = {"segar": "#c0392b", "tidak_segar": "#e09a2c", "busuk": "#5b3a33"}
SPLITS = ["train", "val", "test"]
BACKGROUND_ALERT = 0.55  # macro-F1 "latar saja" di atas ini jauh dari tebakan acak (sekitar 0,33)


def development_references(frame, images):
    """Mayoritas, warna, dan latar saja dengan CV per buah pada data development."""
    from sklearn.model_selection import StratifiedGroupKFold
    from src.baselines import reference_scores
    dev = np.flatnonzero(frame.split != "test")
    subset = frame.iloc[dev]
    folds = min(5, int(subset.groupby("label").group_id.nunique().min()))
    if folds < 2:
        return None
    splitter = StratifiedGroupKFold(folds)  # shuffle=True di sklearn 1.5.0 merusak stratifikasi
    splits = []
    for train, held in splitter.split(dev, subset.label_idx, subset.group_id):
        a, b = np.zeros(len(frame), bool), np.zeros(len(frame), bool)
        a[dev[train]], b[dev[held]] = True, True
        splits.append((a, b))
    return {"folds": folds, "scores": reference_scores(images, frame.label_idx.to_numpy(), splits)}


def figures(frame, images, quality, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    for i, label in enumerate(CLASS_NAMES):
        values = [int(((frame.split == s) & (frame.label == label)).sum()) for s in SPLITS]
        bars = ax.bar(np.arange(3) + (i - 1) * .26, values, .26, label=label.replace("_", " "), color=COLORS[label])
        ax.bar_label(bars, fontsize=8)
    ax.set_xticks(range(3), [f"{name} ({frame[frame.split == s].group_id.nunique()} grup buah)"
                             for s, name in zip(SPLITS, ("Latih", "Validasi", "Uji"))], fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylabel("Jumlah foto")
    ax.legend(fontsize=8, frameon=False)
    ax.margins(y=.18)
    fig.tight_layout()
    fig.savefig(output / "distribusi.png", dpi=220)
    plt.close(fig)

    columns = 4
    fig, axes = plt.subplots(3, columns, figsize=(6.2, 4.8), squeeze=False)
    for row, label in enumerate(CLASS_NAMES):
        pool = frame[(frame.split == "train") & (frame.label == label)].drop_duplicates("group_id")
        for column in range(columns):
            axes[row, column].axis("off")
            if column < len(pool):
                axes[row, column].imshow(images[pool.index[column]])
                axes[row, column].set_title(f"{label.replace('_', ' ')} · {pool.group_id.iloc[column].split(':')[-1]}", fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "contoh.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.5))
    dev = frame.split != "test"
    for ax, (key, title) in zip(axes, [("brightness", "Kecerahan"), ("contrast", "Kontras"),
                                       ("edge_variance", "Ketajaman")]):
        ax.boxplot([[quality[i][key] for i in np.flatnonzero(dev & (frame.label == c))] for c in CLASS_NAMES])
        ax.set_xticks([1, 2, 3], [c.replace("_", "\n") for c in CLASS_NAMES], fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(output / "kualitas.png", dpi=220)
    plt.close(fig)


def audit(bundle, output, archive=ARCHIVE, notes=NOTES, rehearsal=False):
    bundle, output = resolve_path(bundle), resolve_path(output)
    research, reason = False, "mode latihan: provenance kamera tidak diperiksa"
    if not rehearsal:
        try:
            verify_research(bundle, archive)
            research, reason = True, "semua foto tertelusur ke berkas kamera di arsip"
        except ValueError as error:
            reason = str(error)
    frame, meta = load_bundle(bundle)   # gagal bila ada kebocoran grup, hash, atau piksel
    frame = frame.reset_index(drop=True)
    if "original_group_id" not in frame:
        frame["original_group_id"] = frame.group_id
    images = np.stack([np.rint(load_image(p) * 255).astype(np.uint8) for p in frame.filepath])
    quality = [assess_quality(x.astype(np.float32) / 255) for x in images]
    leakage = {key: int((frame.groupby(key).split.nunique() > 1).sum())
               for key in ("group_id", "original_group_id", "sha256", "pixel_sha256")}
    hashes = [int(str(h), 16) for h in frame.dhash.astype(str)]
    closest = min(((hashes[i] ^ hashes[j]).bit_count() for i in range(len(frame)) for j in range(i)
                   if frame.split[i] != frame.split[j]), default=None)
    dev = frame.split != "test"
    result = {
        "dataset_fingerprint": meta["fingerprint"], "final": meta.get("final", False),
        "research_data": research, "provenance_check": reason,
        "images": len(frame), "groups": int(frame.group_id.nunique()),
        "counts": {s: {c: int(((frame.split == s) & (frame.label == c)).sum()) for c in CLASS_NAMES} for s in SPLITS},
        "fruit_counts": {s: {c: int(frame[(frame.split == s) & (frame.label == c)].original_group_id.nunique())
                             for c in CLASS_NAMES} for s in SPLITS},
        "leakage_groups_across_splits": leakage, "closest_cross_split_dhash": closest,
        "near_duplicate_merges": meta.get("near_duplicate_merges", []),
        "quality_by_class_development": {
            c: {k: float(np.mean([quality[i][k] for i in np.flatnonzero(dev & (frame.label == c))]))
                for k in ("brightness", "contrast", "edge_variance", "tomato_color_fraction")} for c in CLASS_NAMES},
        "quality_warnings": [{"file": frame.filepath[i], "warnings": q["warnings"]}
                             for i, q in enumerate(quality) if q["warnings"]],
        "capture": None, "warnings": [],
        "references_development": development_references(frame, images),
    }
    if research:
        register = read_register(archive)
        shots = [r for r in register if r["sudut"] != "kartu"]
        taken = sorted(r["waktu_ambil"][:10].replace(":", "-") for r in shots)
        result["capture"] = {"devices": sorted({r["model"] for r in shots}), "first_date": taken[0],
                             "last_date": taken[-1], "days": len(set(taken)), "camera_files": len(register)}
        result["warnings"] += confounds(register, read_notes(notes))
    references = result["references_development"]
    if references and references["scores"]["latar_saja"]["macro_f1"] > BACKGROUND_ALERT:
        result["warnings"].append(
            f"bingkai tepi saja sudah menebak kelas (macro-F1 {references['scores']['latar_saja']['macro_f1']:.2f}); "
            "latar atau cahaya kemungkinan ikut membedakan kelas")
    if result["near_duplicate_merges"]:
        result["warnings"].append(f"{len(result['near_duplicate_merges'])} pasangan foto mirip: buahnya digabung "
                                  "satu grup; periksa apakah ID buah benar")
    if result["quality_warnings"]:
        result["warnings"].append(f"{len(result['quality_warnings'])} foto mendapat peringatan kualitas")
    output.mkdir(parents=True, exist_ok=True)
    figures(frame, images, quality, output)
    atomic_json(output / "audit.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--keluaran", default=OUTPUTS_DIR / "audit_dataset")
    parser.add_argument("--latihan", action="store_true")
    args = parser.parse_args()
    result = audit(args.bundle, args.keluaran, rehearsal=args.latihan)
    shown = {k: v for k, v in result.items() if k not in ("quality_warnings", "near_duplicate_merges")}
    print(json.dumps(shown, indent=2, ensure_ascii=False))
    if not args.latihan and not result["research_data"]:
        raise SystemExit("GAGAL: dataset ini bukan data penelitian terverifikasi")


if __name__ == "__main__":
    main()
