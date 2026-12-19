"""Status asal foto: satu daftar status untuk semua catatan dataset. Lihat docs/PROVENANCE.md.

    python -m src.provenance    # periksa konsistensi catatan, hash, dan daftar per status
"""
import csv
import hashlib
from collections import Counter

from src.config import ROOT_DIR

STATUSES = {
    "original_camera_verified": "Original Camera Verified",
    "owner_attested_personal": "Owner-Attested Personal Photo",
    "historical_owner_attested": "Historical Source (Owner-Attested)",
    "separate_series_unverified": "Separate Series (Unverified)",
    "unknown_unverified": "Unknown / Unverified",
}
RECORDS = "data/kurasi_rumah/seleksi.csv"


def read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def annotate(frame, root=ROOT_DIR):
    """Tambahkan provenance_status per hash; foto tanpa catatan menjadi unknown_unverified."""
    path = root / RECORDS
    known = {r["sha256"]: r["status_provenance"] for r in read(path)} if path.exists() else {}
    if set(known.values()) - set(STATUSES):
        raise ValueError(f"Status provenance tidak dikenal di {path}: {sorted(set(known.values()) - set(STATUSES))}")
    result = frame.copy()
    result["provenance_status"] = result.sha256.map(known).fillna("unknown_unverified")
    return result


def check(root=ROOT_DIR):
    """Kembalikan (pelanggaran, baris catatan)."""
    rows = read(root / RECORDS)
    folder = (root / RECORDS).parent
    problems = [f"{r['id']}: status tidak dikenal '{r['status_provenance']}'"
                for r in rows if r["status_provenance"] not in STATUSES]
    # Klaim kamera terverifikasi tidak boleh ada tanpa berkas yang lolos impor kamera.
    register = root / "data/asli_kamera/registri.csv"
    imported = {r["sha256"] for r in read(register)} if register.exists() else set()
    problems += [f"{r['id']}: original_camera_verified tanpa bukti kamera" for r in rows
                 if r["status_provenance"] == "original_camera_verified" and r["sha256"] not in imported]
    for key in ("id", "sha256"):
        if len({r[key] for r in rows}) != len(rows):
            problems.append(f"{key} tidak unik")
    for status in STATUSES:
        listing = folder / "status" / f"{status}.csv"
        listed = {r["sha256"] for r in read(listing)} if listing.exists() else None
        if listed != {r["sha256"] for r in rows if r["status_provenance"] == status}:
            problems.append(f"daftar status/{status}.csv tidak sama dengan seleksi.csv")
    for r in rows:
        if r["file"]:
            copy = folder / r["file"]
            if not copy.is_file() or hashlib.sha256(copy.read_bytes()).hexdigest() != r["sha256"]:
                problems.append(f"{r['id']}: salinan hilang atau berubah ({r['file']})")
        if r["asal"].startswith("data/raw/"):
            source = root / r["asal"]
            if source.is_file() and hashlib.sha256(source.read_bytes()).hexdigest() != r["sha256"]:
                problems.append(f"{r['id']}: sumber berubah ({r['asal']})")
    return problems, rows


def main():
    problems, rows = check()
    counts = Counter(r["status_provenance"] for r in rows)
    for status, label in STATUSES.items():
        print(f"{counts[status]:4d}  {label}")
    if problems:
        raise SystemExit("\n".join(problems[:50]))
    print(f"{len(rows)} catatan konsisten")


if __name__ == "__main__":
    main()
