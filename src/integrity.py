"""Segel integritas dataset: manifest SHA-256, verifikasi, log audit berantai, tanda tangan.

    python -m src.integrity manifest --alasan "mengapa catatan berubah"
    python -m src.integrity verify [--wajib-ttd] [--sidik SHA256:...] [--root FOLDER]
    python -m src.integrity audit [--berkas SEBAGIAN_NAMA]
    python -m src.integrity sign --kunci ~/.ssh/tomato_segel
    python -m src.integrity export FOLDER_TUJUAN

Hanya pustaka standar. Panduan dan batasnya: docs/INTEGRITY.md.
"""
import argparse
import base64
import csv
import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

from src.config import ROOT_DIR
from src.provenance import RECORDS, check, read

IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".dng"}
DOCUMENTS = [
    "README.md", "docs/*.md", "docs/pemotretan/*.csv", "data/*.csv", "data/kurasi_rumah/*.md",
    "data/kurasi_rumah/*.csv", "data/kurasi_rumah/status/*.csv", "data/provenance/*.csv",
    "data/asli_kamera/registri.csv", "data/dataset_k2/*/asal_turunan.csv", "data/dataset_k2/*/bundle/*",
    "data/dataset_k2/final.json", "data/uji_terkunci.jsonl",
    "data/prepared/*/*", "data/training/*/bundle/*", "data/**/*.zip", "data/arsip_dataset/*.md",
    "data/arsip_dataset/*.csv", "data/arsip_dataset/*.json", "integrity/induk.csv", "src/config.py",
    "src/integrity.py", "src/provenance.py", "src/manifest.py", "src/dataset_split.py",
    "scripts/ingest_kamera.py", "scripts/audit_dataset.py", "scripts/pengumpulan_perbandingan.py", "scripts/slide_perbandingan.py", "src/preprocessing.py", "src/cv_study.py",
    "src/baselines.py",
]
TABLES = {
    "foto": ["lokasi", "id", "sha256", "ukuran_byte", "label", "status_provenance", "induk_sha256", "lapisan"],
    "turunan": ["lokasi", "sha256", "ukuran_byte", "induk_sha256", "lapisan"],
    "dokumen": ["lokasi", "sha256", "ukuran_byte"],
}
SIGNER, NAMESPACE = "pemilik", "tomato-vision-segel"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def content(root, location):
    """Byte sebuah lokasi; 'berkas.zip!entri' dibaca dari dalam ZIP. None bila tidak ada."""
    name, _, entry = location.partition("!")
    try:
        if not entry:
            return (root / name).read_bytes()
        with zipfile.ZipFile(root / name) as archive:
            return archive.read(entry)
    except (OSError, KeyError, zipfile.BadZipFile):
        return None


def photos_on_disk(root):
    return sorted(p.relative_to(root).as_posix() for p in (root / "data").rglob("*")
                  if p.is_file() and p.suffix.lower() in IMAGES)


def documents_on_disk(root):
    return sorted({p.relative_to(root).as_posix() for pattern in DOCUMENTS for p in root.glob(pattern)
                   if p.is_file() and not p.name.startswith(".")})


def source_location(record):
    """Tempat berkas diterima: data/raw/... atau entri di data/sumber/<zip>."""
    origin = record["asal"]
    if ":" in origin:
        archive, entry = origin.split(":", 1)
        return f"data/sumber/{archive}!{entry}"
    return origin


def optional(path):
    return read(path) if path.exists() else []


def inventory(root):
    """(foto, turunan, dokumen, masalah). Gambar tanpa hubungan induk dianggap masalah."""
    problems, foto = [], []
    records = read(root / RECORDS)
    for r in records:
        location = source_location(r)
        data = content(root, location)
        if data is None or sha(data) != r["sha256"]:
            problems.append(f"sumber hilang atau berbeda dari seleksi.csv: {location}")
            continue
        foto.append(dict(lokasi=location, id=r["id"], sha256=r["sha256"], ukuran_byte=len(data), label=r["label"],
                         status_provenance=r["status_provenance"], induk_sha256="tidak_diketahui",
                         lapisan="diterima"))
    known = {r["sha256"] for r in records}
    camera = {f"data/asli_kamera/{r['berkas']}": r for r in optional(root / "data/asli_kamera/registri.csv")}
    known |= {r["sha256"] for r in camera.values()}
    lineage = {}
    for table in root.glob("data/dataset_k2/*/asal_turunan.csv"):
        lineage.update({r["turunan"]: (r["sha256_asli"], "turunan_training_k2") for r in read(table)})
    for r in optional(root / "integrity/induk.csv"):
        lineage[r["lokasi"]] = (r["induk_sha256"], f"olahan: {r['proses']}")
    sources, turunan = {f["lokasi"] for f in foto}, []
    for location in photos_on_disk(root):
        if location in sources:
            continue
        data = content(root, location)
        digest = sha(data)
        if location in camera and camera[location]["sha256"] == digest:
            parent, layer = "kamera", "sumber_kamera"
        elif location in lineage:
            parent, layer = lineage[location]
            if parent != "tidak_diketahui" and parent not in known:
                problems.append(f"induk tidak dikenal untuk {location}: {parent}")
        elif digest in known:
            parent = digest
            layer = "training" if location.startswith("data/training/") else "salinan_identik"
        else:
            problems.append(f"gambar tanpa hubungan induk: {location} (catat di integrity/induk.csv)")
            continue
        turunan.append(dict(lokasi=location, sha256=digest, ukuran_byte=len(data), induk_sha256=parent,
                            lapisan=layer))
    dokumen = [dict(lokasi=p, sha256=sha((root / p).read_bytes()), ukuran_byte=(root / p).stat().st_size)
               for p in documents_on_disk(root)]
    return foto, turunan, dokumen, problems


def sync(root):
    """Catatan yang saling merujuk harus sepakat soal label, status, hash, dan jumlah."""
    problems, records = check(root)
    by_sha = {r["sha256"]: r for r in records}
    for r in records:
        named = re.sub(r"^(own_\d+|d200_\d+|seri_\d+)_", "", r["id"])
        if named != r["label"]:
            problems.append(f"label {r['id']} tidak sesuai namanya: {r['label']}")
    for r in optional(root / "data/annotations.csv"):
        record = by_sha.get(r["sha256"])
        if not record:
            problems.append(f"annotations.csv: hash tidak ada di seleksi.csv ({r['filepath']})")
        elif r["label"] != record["label"]:
            problems.append(f"annotations.csv: label {record['id']} berbeda ({r['label']})")
    numbered = {r["id"][:-len(r["label"]) - 1]: r for r in records}  # own_208_segar -> own_208
    for r in optional(root / "data/arsip_dataset/labels.csv"):
        record = numbered.get(r["id"]) or by_sha.get(r["sha256"])
        if record and (r["sha256"], r["label"], r["status_provenance"]) != (
                record["sha256"], record["label"], record["status_provenance"]):
            problems.append(f"labels.csv tidak sinkron dengan seleksi.csv: {r['id']}")
    for table in [*root.glob("data/prepared/*/manifest.csv"), *root.glob("data/training/*/bundle/manifest.csv")]:
        for r in read(table):
            record = by_sha.get(r["sha256"])
            if record and (r["label"] != record["label"] or
                           r.get("provenance_status", record["status_provenance"]) != record["status_provenance"]):
                problems.append(f"{table.parent.relative_to(root)}: label/status {record['id']} berbeda")
    readme = root / "data/kurasi_rumah/README.md"
    if readme.exists():
        counts = Counter(r["status_provenance"] for r in records)
        for status, number in re.findall(r"^\| (\w+) \| (\d+) \| `status/", readme.read_text(encoding="utf-8"), re.M):
            if counts[status] != int(number):
                problems.append(f"README kurasi menulis {number} {status}, seleksi.csv {counts[status]}")
    note = root / "docs/PROVENANCE.md"
    if note.exists():
        for name, value in re.findall(r"\| `(data/[^`]+)` \| `([0-9a-f]{64})` \|", note.read_text(encoding="utf-8")):
            data = content(root, name)
            if data is None or sha(data) != value:
                problems.append(f"PROVENANCE.md: sidik tidak cocok untuk {name}")
    return problems


def entry_hash(entry):
    body = {k: v for k, v in entry.items() if k != "hash"}
    return sha(json.dumps(body, sort_keys=True, ensure_ascii=False).encode())


def audit_log(root):
    """(entri, masalah rantai)."""
    path = root / "integrity/audit.jsonl"
    entries, previous, problems = [], "0" * 64, []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines() if path.exists() else [], 1):
        try:
            entry = json.loads(line)
            broken = entry["nomor"] != number or entry["sebelumnya"] != previous or entry["hash"] != entry_hash(entry)
        except (ValueError, KeyError):
            problems.append(f"log audit rusak pada baris {number}")
            break
        if broken:
            problems.append(f"rantai log audit putus pada entri {number}")
        entries.append(entry)
        previous = entry["hash"]
    return entries, problems


def differences(old, new):
    """Daftar perubahan antara dua inventaris {lokasi: baris}."""
    changes = []
    gone, added = set(old) - set(new), set(new) - set(old)
    for location in sorted(gone):
        twin = next((a for a in sorted(added) if new[a]["sha256"] == old[location]["sha256"]), None)
        if twin:
            added.remove(twin)
            changes.append(dict(berkas=location, jenis="berganti_nama", menjadi=twin,
                                sha_sebelum=old[location]["sha256"], sha_sesudah=new[twin]["sha256"]))
        else:
            changes.append(dict(berkas=location, jenis="dihapus", sha_sebelum=old[location]["sha256"],
                                sha_sesudah=None))
    changes += [dict(berkas=a, jenis="ditambahkan", sha_sebelum=None, sha_sesudah=new[a]["sha256"])
                for a in sorted(added)]
    for location in sorted(set(old) & set(new)):
        before, after = old[location], new[location]
        fields = {k: [before[k], str(after[k])] for k in ("label", "status_provenance", "induk_sha256", "id")
                  if k in before and before[k] != str(after[k])}
        if before["sha256"] != after["sha256"] or fields:
            changes.append(dict(berkas=location, jenis="diubah", sha_sebelum=before["sha256"],
                                sha_sesudah=after["sha256"], **({"rincian": fields} if fields else {})))
    return changes


def write_table(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build(root, reason):
    """Bangun ulang manifest; catat perubahan di log audit. Mengembalikan daftar perubahan."""
    if not reason.strip():
        raise ValueError("Alasan perubahan wajib diisi")
    folder = root / "integrity"
    entries, broken = audit_log(root)
    foto, turunan, dokumen, problems = inventory(root)
    problems = broken + problems + sync(root)
    if problems:
        raise ValueError("Manifest tidak dibuat:\n- " + "\n- ".join(problems[:30]))
    current = dict(foto=foto, turunan=turunan, dokumen=dokumen)
    changes = []
    for name, rows in current.items():
        before = {r["lokasi"]: r for r in optional(folder / f"{name}.csv")}
        changes += differences(before, {r["lokasi"]: r for r in rows})
    if not changes and (folder / "segel.json").exists():
        return []
    folder.mkdir(exist_ok=True)
    seal = folder / "segel.json"
    if seal.exists():  # segel dan tanda tangan lama disimpan, bukan dibuang
        history = folder / "riwayat"
        history.mkdir(exist_ok=True)
        number = len(entries)
        seal.rename(history / f"segel_{number:04d}.json")
        signature = folder / "segel.json.sig"
        if signature.exists():
            signature.rename(history / f"segel_{number:04d}.json.sig")
    for name, rows in current.items():
        write_table(folder / f"{name}.csv", TABLES[name], rows)
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    entry = dict(nomor=len(entries) + 1, waktu=now, alasan=reason.strip(), perubahan=changes,
                 sebelumnya=entries[-1]["hash"] if entries else "0" * 64)
    entry["hash"] = entry_hash(entry)
    with (folder / "audit.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    seal.write_text(json.dumps(dict(
        dibuat=now, audit_entri=entry["nomor"], audit_hash=entry["hash"],
        jumlah={name: len(rows) for name, rows in current.items()},
        status_foto=dict(sorted(Counter(r["status_provenance"] for r in foto).items())),
        sha256={name: sha((folder / f"{name}.csv").read_bytes()) for name in TABLES}), indent=2) + "\n",
        encoding="utf-8")
    return changes


def fingerprint(signers):
    blob = base64.b64decode(signers.read_text().split()[2])
    return "SHA256:" + base64.b64encode(hashlib.sha256(blob).digest()).decode().rstrip("=")


def signature_state(root, pinned=None):
    """(masalah, keterangan) untuk tanda tangan segel."""
    folder = root / "integrity"
    seal, signature, signers = folder / "segel.json", folder / "segel.json.sig", folder / "penandatangan"
    if not signature.exists() or not signers.exists():
        return [], "BELUM DITANDATANGANI"
    result = subprocess.run(["ssh-keygen", "-Y", "verify", "-f", str(signers), "-I", SIGNER, "-n", NAMESPACE,
                             "-s", str(signature)], input=seal.read_bytes(), capture_output=True)
    if result.returncode:
        return ["tanda tangan tidak cocok dengan segel"], "TIDAK SAH"
    found = fingerprint(signers)
    if pinned and found != pinned:
        return [f"ditandatangani kunci lain: {found}"], "KUNCI BERBEDA"
    return [], f"sah, kunci {found}" + ("" if pinned else " (cocokkan dengan sidik yang Anda simpan di luar proyek)")


def verify(root, pinned=None, require_signature=False):
    """(daftar pelanggaran, keterangan tanda tangan, segel)."""
    folder = root / "integrity"
    if not (folder / "segel.json").exists():
        return ["belum ada manifest"], "BELUM DITANDATANGANI", {}
    try:
        seal = json.loads((folder / "segel.json").read_text(encoding="utf-8"))
        tables = {name: read(folder / f"{name}.csv") for name in TABLES}
    except (OSError, ValueError) as error:
        return [f"manifest tidak terbaca: {error}"], "TIDAK DIPERIKSA", {}
    problems = [f"manifest {name}.csv berubah sejak disegel" for name in TABLES
                if sha((folder / f"{name}.csv").read_bytes()) != seal["sha256"][name]]
    entries, broken = audit_log(root)
    problems += broken
    if len(entries) != seal["audit_entri"] or not entries or entries[-1]["hash"] != seal["audit_hash"]:
        problems.append("log audit tidak sama dengan yang disegel")
    expected_photos = tables["foto"] + tables["turunan"]
    listed = {r["lokasi"] for r in expected_photos}
    new_photos = {p: sha((root / p).read_bytes()) for p in photos_on_disk(root) if p not in listed}
    renamed = set()
    for r in expected_photos:
        data = content(root, r["lokasi"])
        if data is None:
            twin = next((p for p, h in new_photos.items() if h == r["sha256"] and p not in renamed), None)
            if twin:
                renamed.add(twin)
                problems.append(f"foto berganti nama: {r['lokasi']} -> {twin}")
            else:
                problems.append(f"foto hilang: {r['lokasi']}")
        elif sha(data) != r["sha256"]:
            problems.append(f"foto berubah atau diganti: {r['lokasi']}")
    problems += [f"foto ditambahkan: {p}" for p in new_photos if p not in renamed]
    expected = {r["lokasi"]: r["sha256"] for r in tables["dokumen"]}
    on_disk = set(documents_on_disk(root))
    problems += [f"dokumen hilang: {p}" for p in sorted(set(expected) - on_disk)]
    problems += [f"dokumen ditambahkan: {p}" for p in sorted(on_disk - set(expected))]
    problems += [f"dokumen berubah: {p}" for p in sorted(on_disk & set(expected))
                 if sha((root / p).read_bytes()) != expected[p]]
    if (root / RECORDS).exists():
        records = {r["id"]: r for r in read(root / RECORDS)}
        sealed = {r["id"]: r for r in tables["foto"]}
        for key in sorted(set(records) | set(sealed)):
            a, b = sealed.get(key), records.get(key)
            if not a or not b:
                problems.append(f"catatan foto {'ditambahkan' if b else 'hilang'} di seleksi.csv: {key}")
                continue
            for field in ("label", "status_provenance", "sha256"):
                if a[field] != b[field]:
                    problems.append(f"{field} berubah: {key} {a[field]} -> {b[field]}")
        try:
            problems += [f"tidak sinkron: {p}" for p in sync(root)]
        except (KeyError, ValueError, OSError) as error:
            problems.append(f"catatan tidak dapat diperiksa: {error!r}")
    bad, note = signature_state(root, pinned)
    problems += bad
    if (require_signature or pinned) and note == "BELUM DITANDATANGANI":
        problems.append("segel belum ditandatangani")
    return problems, note, seal


def sign(root, key):
    folder = root / "integrity"
    problems, _, _ = verify(root)
    # Tanda tangan lama yang sudah tidak cocok boleh diganti; pelanggaran lain tidak boleh ditandatangani.
    problems = [p for p in problems if p != "tanda tangan tidak cocok dengan segel"]
    if problems:
        raise ValueError("Tidak menandatangani dataset yang gagal verifikasi:\n- " + "\n- ".join(problems[:20]))
    key = Path(key).expanduser()
    public = Path(f"{key}.pub").read_text().split()
    line = f"{SIGNER} {public[0]} {public[1]}\n"
    signers = folder / "penandatangan"
    if signers.exists() and signers.read_text() != line:
        raise ValueError("Kunci berbeda dari integrity/penandatangan; pindahkan berkas itu bila kunci memang diganti")
    (folder / "segel.json.sig").unlink(missing_ok=True)
    # stdin diteruskan agar ssh-keygen dapat meminta frasa sandi
    subprocess.run(["ssh-keygen", "-q", "-Y", "sign", "-f", str(key), "-n", NAMESPACE, str(folder / "segel.json")],
                   check=True)
    signers.write_text(line)
    return fingerprint(signers)


def export(root, destination):
    """Salin semua yang disegel ke folder baru, verifikasi salinannya, lalu jadikan hanya-baca."""
    problems, _, seal = verify(root)
    if problems:
        raise ValueError("Tidak mengekspor dataset yang gagal verifikasi:\n- " + "\n- ".join(problems[:20]))
    target = Path(destination).expanduser() / f"tomato-vision_segel_{seal['audit_entri']:04d}_{seal['audit_hash'][:12]}"
    if target.exists():
        raise ValueError(f"Sudah ada, tidak ditimpa: {target}")
    names = {r["lokasi"].partition("!")[0] for table in TABLES for r in read(root / "integrity" / f"{table}.csv")}
    names |= {p.relative_to(root).as_posix() for p in (root / "integrity").rglob("*") if p.is_file()}
    for name in sorted(names):
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, target / name)
    problems = verify(target)[0]
    if problems:
        raise ValueError("Salinan gagal verifikasi:\n- " + "\n- ".join(problems[:20]))
    for path in sorted(target.rglob("*"), reverse=True):
        path.chmod(0o555 if path.is_dir() else 0o444)
    target.chmod(0o555)
    return target, len(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("manifest")
    make.add_argument("--alasan", required=True)
    check_ = commands.add_parser("verify")
    check_.add_argument("--wajib-ttd", action="store_true")
    check_.add_argument("--sidik")
    check_.add_argument("--root", type=Path, default=ROOT_DIR)
    history = commands.add_parser("audit")
    history.add_argument("--berkas")
    signer = commands.add_parser("sign")
    signer.add_argument("--kunci", required=True)
    commands.add_parser("export").add_argument("tujuan")
    args = parser.parse_args()
    try:
        if args.command == "manifest":
            changes = build(ROOT_DIR, args.alasan)
            print(f"{len(changes)} perubahan dicatat; manifest di integrity/" if changes else
                  "Tidak ada perubahan; manifest tetap")
        elif args.command == "verify":
            problems, note, seal = verify(args.root.resolve(), args.sidik, args.wajib_ttd)
            if seal:
                print(f"Segel {seal['dibuat']} (audit #{seal['audit_entri']}): {seal['jumlah']}")
                print(f"Tanda tangan: {note}")
            if problems:
                raise ValueError(f"GAGAL, {len(problems)} pelanggaran:\n- " + "\n- ".join(problems[:60]))
            print("LULUS: foto, dokumen, label, status, dan log audit cocok dengan segel")
        elif args.command == "audit":
            entries, broken = audit_log(ROOT_DIR)
            for entry in entries:
                chosen = [c for c in entry["perubahan"] if not args.berkas or args.berkas in c["berkas"]]
                if not chosen:
                    continue
                print(f"#{entry['nomor']} {entry['waktu']} - {entry['alasan']} "
                      f"({dict(Counter(c['jenis'] for c in chosen))})")
                for c in chosen if args.berkas or len(chosen) <= 25 else chosen[:5]:
                    short = lambda value: value[:12] if value else "-"
                    print(f"   {c['jenis']:14} {c['berkas']}  {short(c['sha_sebelum'])} -> {short(c['sha_sesudah'])}"
                          + (f"  {c['rincian']}" if "rincian" in c else ""))
                if not args.berkas and len(chosen) > 25:
                    print(f"   ... {len(chosen) - 5} lagi (pakai --berkas untuk menyaring)")
            if broken:
                raise ValueError("\n".join(broken))
        elif args.command == "sign":
            print(f"Ditandatangani. Catat sidik ini di luar proyek: {sign(ROOT_DIR, args.kunci)}")
        else:
            target, count = export(ROOT_DIR, args.tujuan)
            print(f"{count} berkas disalin, terverifikasi, dan hanya-baca: {target}")
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error))


if __name__ == "__main__":
    main()
