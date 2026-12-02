"""Cari kandidat berkas asli untuk foto lama di folder atau ZIP (misalnya ekspor data ChatGPT).

    python -m scripts.cocokkan_sumber ~/Downloads/ekspor.zip ~/Pictures/dari_iphone

Hanya membaca. Kecocokan tidak mengubah status verifikasi; periksa kandidatnya lebih dulu.
"""
import argparse
import hashlib
import io
import subprocess
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from scripts.ingest_kamera import metadata, write_csv
from src.config import ROOT_DIR

IMAGES = (".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".dat")  # .dat: unggahan tanpa ekstensi gambar
MAX_BYTES = 100_000_000
SKIP = {"node_modules", ".git", "Library", ".Trash"}


def candidates(paths):
    """(nama, byte) untuk tiap gambar di berkas, folder, atau ZIP; tidak ada yang diekstrak ke disk."""
    for path in map(Path, paths):
        if not path.exists():
            yield str(path), None
            continue
        files = [path] if path.is_file() else sorted(
            p for p in path.rglob("*") if p.is_file() and not SKIP & set(p.relative_to(path).parts))
        for file in files:
            try:
                if file.suffix.lower() == ".zip":
                    # shortcut: ZIP di dalam ZIP tidak dibuka
                    with zipfile.ZipFile(file) as archive:
                        for entry in archive.infolist():
                            if entry.filename.lower().endswith(IMAGES) and entry.file_size <= MAX_BYTES:
                                yield f"{file}!{entry.filename}", archive.read(entry)
                elif file.suffix.lower() in IMAGES and file.stat().st_size <= MAX_BYTES:
                    yield str(file), file.read_bytes()
            except (OSError, zipfile.BadZipFile, RuntimeError, NotImplementedError):
                yield str(file), None  # terkunci sandi atau rusak


def feature(data):
    """dHash dan dua miniatur ternormalisasi (utuh dan potong tengah)."""
    if data[4:12] in (b"ftypheic", b"ftypheix", b"ftypmif1"):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp, "a.heic"), Path(tmp, "a.jpg")
            source.write_bytes(data)
            subprocess.run(["sips", "-s", "format", "jpeg", str(source), "--out", str(target)],
                           check=True, capture_output=True)
            data = target.read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        if min(image.size) < 200:
            return None
        image.draft("RGB", (256, 256))
        image = ImageOps.exif_transpose(image).convert("RGB")
        gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
        thumbs = np.stack([np.asarray(x, float).ravel() for x in
                           (image.resize((32, 32)), ImageOps.fit(image, (32, 32)))])
    thumbs -= thumbs.mean(1, keepdims=True)
    thumbs /= np.linalg.norm(thumbs, axis=1, keepdims=True) + 1e-9
    bits = (gray[:, 1:] > gray[:, :-1]).ravel()
    return sum(int(bit) << i for i, bit in enumerate(bits)), thumbs


def match(references, paths):
    refs = []
    for name, data in candidates(references):
        if data is None:
            raise ValueError(f"Acuan tidak terbaca: {name}")
        refs.append((name, hashlib.sha256(data).hexdigest(), *feature(data)))
    if not refs:
        raise ValueError("Tidak ada foto acuan")
    table = np.stack([r[3] for r in refs])
    exact = {r[1]: r[0] for r in refs}
    own = {r[0] for r in refs}
    found, counts = [], dict(diperiksa=0, tidak_terbaca=0, beriphone=0)
    for name, data in candidates(paths):
        if name in own:
            continue
        try:
            info = metadata(data)
            iphone = info["model"].startswith("iPhone")
            sha = hashlib.sha256(data).hexdigest()
            x = None if sha in exact else feature(data)
        except Exception:  # berkas pihak ketiga bisa rusak dengan banyak cara; dihitung, bukan didiamkan
            counts["tidak_terbaca"] += 1
            continue
        counts["diperiksa"] += 1
        counts["beriphone"] += iphone
        kind, reference, score = "", "", ""
        if sha in exact:
            kind, reference, score = "identik", exact[sha], 1.0
        elif x is not None:
            similarity = np.maximum(table[:, 0] @ x[1][0], table[:, 1] @ x[1][1])
            best = int(similarity.argmax())
            distance = bin(x[0] ^ refs[best][2]).count("1")
            if similarity[best] > .93 or (distance <= 6 and similarity[best] > .80):
                kind, reference, score = "mirip", refs[best][0], round(float(similarity[best]), 3)
        if kind or iphone:
            found.append(dict(kandidat=name, jenis=kind or "iphone_tanpa_kecocokan", acuan=reference, skor=score,
                              sha256=sha, make=info["make"], model=info["model"], waktu_ambil=info["waktu_ambil"],
                              lebar=info["lebar"], tinggi=info["tinggi"]))
    return found, dict(counts, acuan=len(refs))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("lokasi", nargs="+")
    parser.add_argument("--acuan", nargs="+", default=[ROOT_DIR / "data/raw", *sorted((ROOT_DIR / "data/sumber").glob("*.zip"))])
    parser.add_argument("--keluaran", type=Path, default=ROOT_DIR / "data/provenance/kecocokan.csv")
    args = parser.parse_args()
    found, counts = match(args.acuan, args.lokasi)
    args.keluaran.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.keluaran, ["kandidat", "jenis", "acuan", "skor", "sha256", "make", "model", "waktu_ambil",
                              "lebar", "tinggi"], found)
    summary = {k: sum(f["jenis"] == k for f in found) for k in ("identik", "mirip", "iphone_tanpa_kecocokan")}
    print(counts, summary, f"Rincian: {args.keluaran}", sep="\n")


if __name__ == "__main__":
    main()
