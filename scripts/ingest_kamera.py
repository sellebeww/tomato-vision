"""Arsip foto asli iPhone: impor, periksa integritas, dan bangun dataset turunan.

    python -m scripts.ingest_kamera impor ~/Pictures/impor_k2/K2-* --pemotret "Nama"
    python -m scripts.ingest_kamera status
    python -m scripts.ingest_kamera periksa
    python -m scripts.ingest_kamera bangun            # draf, boleh diulang
    python -m scripts.ingest_kamera bangun --final    # sekali, sesudah target terpenuhi

Tiap folder impor bernama <sample_id>_<kondisi> (misalnya K2-001_segar) dan berisi empat foto:
kartu, A_samping, B_atas, C_putar, sesuai urutan potret. Panduan: docs/PEMOTRETAN.md.
Metadata kamera adalah bukti pendukung, bukan jaminan kriptografis: EXIF bisa diubah pihak lain.
"""
import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import subprocess
import tempfile
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.config import CLASS_NAMES, ROOT_DIR, resolve_path
from src.dataset_split import assign_group_splits
from src.manifest import enrich, group_near_duplicates, load_bundle, save_bundle
from src.preprocessing import upright_srgb

ARCHIVE = ROOT_DIR / "data/asli_kamera"
DATASET = ROOT_DIR / "data/dataset_k2"
# Hash semua foto lama (termasuk yang berkasnya tidak ada lagi) tidak boleh masuk sebagai foto kamera baru.
OLD_PHOTOS = (ROOT_DIR / "data/kurasi_rumah/seleksi.csv", ROOT_DIR / "data/arsip_dataset/labels.csv")
NOTES = ROOT_DIR / "docs/pemotretan/catatan_pemotretan.csv"
TARGET_FRUITS, TARGET_PER_CLASS = 45, 15  # 45 buah x 4 foto = 180 foto, 135 di antaranya untuk model
TARGET_PHOTOS = TARGET_FRUITS * 4
FINAL_RATIOS = (0.65, 0.15, 0.20)  # test: 3 dari 15 buah per kelas
START = date(2026, 11, 30)  # foto bertanggal lebih lama bukan bagian sesi K2
EXTENSIONS = {".jpg", ".jpeg", ".heic", ".heif"}
ANGLES = ["kartu", "A_samping", "B_atas", "C_putar"]
VERIFIED = "original_camera_verified"  # hanya diberikan kepada berkas yang lolos impor
FOLDER = re.compile(r"(K2-\d{3})_(segar|tidak_segar|busuk)")
FIELDS = ["sample_id", "label", "sudut", "berkas", "nama_asli", "sha256", "ukuran_byte", "make", "model",
          "software", "waktu_ambil", "zona_waktu", "lebar", "tinggi", "ada_gps", "pemotret", "diimpor_pada", "status_provenance"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metadata(data):
    """Baca EXIF dari byte JPEG atau HEIC apa adanya; nilai yang tidak ada dibiarkan kosong."""
    exif = Image.Exif()
    found = re.search(rb"Exif\x00\x00(?:MM\x00\*|II\*\x00)", data)
    if found:
        exif.load(data[found.start():])
    detail = exif.get_ifd(0x8769)
    width, height = detail.get(40962), detail.get(40963)
    if data[:2] == b"\xff\xd8":  # ukuran piksel nyata; angka di EXIF bisa tertinggal sesudah diperkecil
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
    text = lambda value: str(value or "").strip("\x00 ")
    return dict(make=text(exif.get(271)), model=text(exif.get(272)), software=text(exif.get(305)),
                waktu_ambil=text(detail.get(36867)), subdetik=text(detail.get(37521)),
                zona_waktu=text(detail.get(36881)), lebar=int(width or 0), tinggi=int(height or 0),
                ada_gps="ya" if exif.get_ifd(0x8825) else "tidak")


def pixel_size(path):
    """Ukuran piksel nyata, bukan klaim EXIF."""
    if path.suffix.lower() in {".heic", ".heif"}:
        # shortcut: HEIC dibaca lewat sips (macOS); pasang pillow-heif bila perlu OS lain
        text = subprocess.run(["sips", "-g", "pixelWidth", "-g", "pixelHeight", str(path)],
                              check=True, capture_output=True, text=True).stdout
        return tuple(int(value) for value in re.findall(r"pixel(?:Width|Height): (\d+)", text))
    with Image.open(path) as image:
        return image.size


def problems_with(info, today):
    """Alasan sebuah foto tidak diterima sebagai berkas asli iPhone sesi K2."""
    found = []
    if info["make"] != "Apple" or not info["model"].startswith("iPhone"):
        found.append("tanpa metadata perangkat iPhone")
    if info["software"] and not re.fullmatch(r"\d+(\.\d+)*", info["software"]):
        found.append(f"tag Software bukan versi iOS: {info['software']}")
    if max(info["lebar"], info["tinggi"]) < 2000:
        found.append("dimensi di bawah 2000 px (diperkecil atau diekspor)")
    try:
        taken = datetime.strptime(info["waktu_ambil"], "%Y:%m:%d %H:%M:%S").date()
        if not START <= taken <= today:
            found.append(f"waktu ambil {taken} di luar rentang {START} sampai {today}")
    except ValueError:
        found.append("tanpa DateTimeOriginal")
    return found


def read_register(archive):
    path = Path(archive) / "registri.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, fields, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def ingest(folders, photographer, archive=ARCHIVE, old_photos=OLD_PHOTOS, today=None):
    """Semua folder diperiksa dulu; satu masalah saja membatalkan seluruh impor."""
    archive, today = Path(archive), today or date.today()
    if not photographer.strip():
        raise ValueError("Nama pemotret wajib diisi")
    register = read_register(archive)
    known = {r["sha256"]: r for r in register}
    old = set()
    for listing in [old_photos] if isinstance(old_photos, (str, Path)) else old_photos:
        if Path(listing).exists():
            with Path(listing).open(newline="", encoding="utf-8") as handle:
                old |= {r["sha256"] for r in csv.DictReader(handle)}
    new, errors, batch = [], [], set()
    for folder in map(Path, folders):
        match = FOLDER.fullmatch(folder.name)
        if not match or not folder.is_dir():
            errors.append(f"{folder.name}: nama folder harus seperti K2-001_segar")
            continue
        sample, label = match.groups()
        photos = [p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS and not p.name.startswith(".")]
        if len(photos) != len(ANGLES):
            errors.append(f"{folder.name}: berisi {len(photos)} foto, harus {len(ANGLES)} ({', '.join(ANGLES)})")
            continue
        items = []
        for photo in photos:
            data = photo.read_bytes()
            info = metadata(data)
            sha = hashlib.sha256(data).hexdigest()
            try:
                info["lebar"], info["tinggi"] = pixel_size(photo)
                with tempfile.TemporaryDirectory() as tmp:
                    derive(photo, Path(tmp, "uji.jpg"))  # seluruh piksel harus bisa dibaca sekarang
            except (OSError, ValueError, subprocess.CalledProcessError):
                errors.append(f"{folder.name}/{photo.name}: gambar tidak terbaca")
                continue
            why = problems_with(info, today)
            if sha in old:
                why.append("sama dengan foto lama (509 foto)")
            if sha in batch:
                why.append("isi sama dengan foto lain dalam impor ini")
            batch.add(sha)
            errors += [f"{folder.name}/{photo.name}: {w}" for w in why]
            # SubSecTimeOriginal adalah pecahan detik: "1" (0,1) sesudah "09" (0,09), jadi diisi di kanan.
            items.append((info["waktu_ambil"], info["subdetik"].ljust(6, "0"), photo.name, photo, sha, info))
        for angle, (*_, photo, sha, info) in zip(ANGLES, sorted(items, key=lambda x: x[:3])):
            relative = f"{sample}/{label}/{photo.name}"
            if sha in known:
                if known[sha]["berkas"] != relative:
                    errors.append(f"{folder.name}/{photo.name}: sudah tercatat sebagai {known[sha]['berkas']}")
                continue
            if any(r["sample_id"] == sample and r["label"] == label and r["sudut"] == angle for r in register):
                errors.append(f"{folder.name}: {sample} {label} {angle} sudah ada dengan berkas lain")
            new.append((photo, dict(info, sample_id=sample, label=label, sudut=angle, berkas=relative,
                                    nama_asli=photo.name, sha256=sha, ukuran_byte=photo.stat().st_size,
                                    pemotret=photographer.strip(),
                                    diimpor_pada=datetime.now().astimezone().isoformat(timespec="seconds"),
                                    status_provenance=VERIFIED)))
    # Urutan kondisi harus nyata: segar lebih dulu daripada tidak_segar, lalu busuk.
    everything = register + [row for _, row in new]
    for sample in sorted({r["sample_id"] for r in everything}):
        spans = [[r["waktu_ambil"] for r in everything if r["sample_id"] == sample and r["label"] == c]
                 for c in CLASS_NAMES]
        spans = [s for s in spans if s]
        if any(max(a) >= min(b) for a, b in zip(spans, spans[1:])):
            errors.append(f"{sample}: waktu ambil tidak berurutan segar -> tidak_segar -> busuk")
    if errors:
        raise ValueError("Impor dibatalkan, tidak ada yang disalin:\n- " + "\n- ".join(errors))
    for photo, row in new:
        target = archive / row["berkas"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            partial = target.with_name("." + target.name + ".part")
            shutil.copyfile(photo, partial)  # salinan terputus tidak pernah memakai nama akhir
            partial.replace(target)
        if digest(target) != row["sha256"]:
            raise ValueError(f"Berkas arsip berbeda dari sumber, tidak ditimpa: {target}")
        target.chmod(0o444)
    if new:
        write_csv(archive / "registri.csv", FIELDS, register + [row for _, row in new])
    return [row for _, row in new]


def verify(archive=ARCHIVE):
    """Kembalikan daftar pelanggaran integritas; kosong berarti arsip cocok dengan registri."""
    archive = Path(archive)
    register = read_register(archive)
    found = []
    for row in register:
        path = archive / row["berkas"]
        if not path.is_file():
            found.append(f"hilang: {row['berkas']}")
        elif digest(path) != row["sha256"]:
            found.append(f"hash berubah: {row['berkas']}")
    listed = {r["berkas"] for r in register}
    found += [f"tidak tercatat: {p.relative_to(archive).as_posix()}" for p in sorted(archive.rglob("*"))
              if p.suffix.lower() in EXTENSIONS and p.relative_to(archive).as_posix() not in listed]
    return found


def derive(source, target):
    """Salinan training: orientasi diterapkan, sisi panjang 1120 px, tanpa EXIF (termasuk GPS)."""
    with tempfile.TemporaryDirectory() as tmp:
        if source.suffix.lower() in {".heic", ".heif"}:
            # shortcut: konversi HEIC memakai sips (macOS); pasang pillow-heif bila perlu OS lain
            converted = Path(tmp, "konversi.jpg")
            subprocess.run(["sips", "-s", "format", "jpeg", str(source), "--out", str(converted)],
                           check=True, capture_output=True)
            source = converted
        with Image.open(source) as image:
            image = upright_srgb(image)
            image.thumbnail((1120, 1120), Image.Resampling.LANCZOS)
            image.info.clear()
            image.save(target, "JPEG", quality=92)


def read_notes(path):
    """{(sample_id, kondisi): latar} dari catatan pemotretan yang diisi tangan."""
    path = Path(path)
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as handle:
        return {(r["sample_id"], r["kondisi"]): r["latar"].strip().casefold() for r in csv.DictReader(handle)
                if (r.get("latar") or "").strip()}


def confounds(register, notes):
    """Tanda bahwa kondisi pemotretan ikut membedakan kelas, sehingga model bisa belajar hal yang salah."""
    shots = sorted((r for r in register if r["sudut"] != "kartu"), key=lambda r: (r["waktu_ambil"], r["berkas"]))
    present = [c for c in CLASS_NAMES if any(r["label"] == c for r in shots)]
    if len(present) < 2:
        return []
    readers = {"perangkat": lambda r: r["model"], "tanggal potret": lambda r: r["waktu_ambil"][:10],
               "latar": lambda r: notes.get((r["sample_id"], r["label"]))}
    found = []
    for name, value_of in readers.items():
        owners = {}
        for r in shots:
            if value_of(r):
                owners.setdefault(value_of(r), set()).add(r["label"])
        if len(owners) > 1:
            found += [f"{name} '{value}' hanya muncul pada kelas {min(who)}"
                      for value, who in sorted(owners.items()) if len(who) == 1]
    sequence = [r["label"] for r in shots]
    if sum(a != b for a, b in zip(sequence, sequence[1:])) == len(present) - 1:
        found.append("kelas dipotret berurutan per blok, bukan selang-seling; cahaya atau latar bisa ikut berbeda")
    unnoted = {(r["sample_id"], r["label"]) for r in shots} - set(notes)
    if unnoted:
        found.append(f"latar belum dicatat untuk {len(unnoted)} buah-kondisi di catatan_pemotretan.csv")
    return found


def progress(archive=ARCHIVE, notes=NOTES):
    """Kemajuan menuju target 45 buah / 180 foto, tanpa mengubah apa pun."""
    register = read_register(archive)
    fruits = {r["sample_id"] for r in register}
    per_class = {c: len({r["sample_id"] for r in register if r["label"] == c}) for c in CLASS_NAMES}
    missing = []
    if len(fruits) < TARGET_FRUITS:
        missing.append(f"buah {len(fruits)} dari {TARGET_FRUITS}")
    missing += [f"kelas {c}: {n} dari {TARGET_PER_CLASS} buah" for c, n in per_class.items() if n < TARGET_PER_CLASS]
    if len(register) < TARGET_PHOTOS:
        missing.append(f"foto {len(register)} dari {TARGET_PHOTOS}")
    return dict(buah=len(fruits), buah_per_kelas=per_class, foto=len(register),
                foto_model=sum(r["sudut"] != "kartu" for r in register), siap_final=not missing,
                kurang=missing, peringatan=confounds(register, read_notes(notes)))


def freeze(out, pointer):
    frame, meta = load_bundle(out / "bundle")
    pointer.write_text(json.dumps(dict(folder=out.name, fingerprint=meta["fingerprint"],
                                       test_sha256=sorted(frame[frame.split == "test"].sha256),
                                       dibekukan=datetime.now().astimezone().isoformat(timespec="seconds")),
                                  indent=2))


def build(archive=ARCHIVE, dataset=DATASET, seed=42, final=False):
    """Dataset dari semua buah tercatat, dibagi per buah; foto kartu tidak ikut.

    final=True membekukan dataset dan test-nya sekali untuk seterusnya (perlu target 45 buah / 180 foto).
    """
    archive, dataset = Path(archive), Path(dataset)
    broken = verify(archive)
    if broken:
        raise ValueError("Arsip tidak utuh:\n- " + "\n- ".join(broken))
    register = read_register(archive)
    # Buah boleh punya satu atau beberapa kondisi; assign_group_splits menuntut 3 buah per kelas.
    chosen = sorted((r for r in register if r["sudut"] != "kartu"), key=lambda r: r["berkas"])
    if not chosen:
        raise ValueError("Belum ada foto yang diimpor")
    if final:
        state = progress(archive)
        if not state["siap_final"]:
            raise ValueError("Belum bisa dibekukan:\n- " + "\n- ".join(state["kurang"]))
    identity = "".join(r["sha256"] for r in chosen) + (f"final{seed}" if final else "")
    out = dataset / hashlib.sha256(identity.encode()).hexdigest()[:16]
    pointer = dataset / "final.json"
    if final and pointer.exists() and json.loads(pointer.read_text())["folder"] != out.name:
        raise ValueError(f"Dataset final sudah dibekukan ({pointer}); test tidak boleh dipilih ulang")
    if (out / "bundle").exists():
        load_bundle(out / "bundle")
        if final and not pointer.exists():
            freeze(out, pointer)
        return out
    rows, lineage = [], []
    for row in chosen:
        target = out / "images" / row["label"] / f"{row['sample_id']}_{row['sudut']}.jpg"
        target.parent.mkdir(parents=True, exist_ok=True)
        derive(archive / row["berkas"], target)
        path = str(target.relative_to(ROOT_DIR) if target.is_relative_to(ROOT_DIR) else target)
        rows.append(dict(filepath=path, sha256=digest(target), group_id=f"own:{row['sample_id'].lower()}",
                         label=row["label"], approved=True, source="own",
                         notes=f"turunan dari asli_kamera/{row['berkas']} sha256={row['sha256']}"))
        lineage.append(dict(turunan=path, sha256_turunan=rows[-1]["sha256"], asli=row["berkas"],
                            sha256_asli=row["sha256"], sample_id=row["sample_id"], label=row["label"],
                            sudut=row["sudut"], status_provenance=row["status_provenance"]))
    base, pairs = group_near_duplicates(enrich(pd.DataFrame(rows)))
    # Draf: split dihitung ulang tiap kali sampel bertambah. Final: dibekukan lewat final.json.
    ratios = FINAL_RATIOS if final else (0.7, 0.15, 0.15)
    result = assign_group_splits(base, seed, ratios).assign(provenance_status=VERIFIED)
    write_csv(out / "asal_turunan.csv", list(lineage[0]), lineage)
    save_bundle(result, {"mode": "own", "seed": seed, "classes": CLASS_NAMES, "dhash_distance": 4,
                         "final": final, "split_ratios": list(ratios),
                         "label_policy": "label diberikan pemotret per folder impor",
                         "group_policy": "satu buah satu grup, ditambah komponen dHash",
                         "provenance_counts": {VERIFIED: len(result)},
                         "limitation": "asal didukung EXIF iPhone, bukan bukti kriptografis"},
                folder=out / "bundle", pairs=pairs)
    if final:
        freeze(out, pointer)
    return out


def verify_research(bundle, archive=ARCHIVE):
    """Gerbang data penelitian: tiap baris harus bisa ditelusuri ke berkas kamera di arsip.

    Kolom status di manifest tidak dipercaya. Salinan training dibangun ulang dari berkas asli dan
    dibandingkan pikselnya; label dan ID buah harus sama dengan registri; tidak ada foto yang disisihkan.
    """
    archive, bundle = Path(archive), resolve_path(bundle)
    broken = verify(archive)
    if broken:
        raise ValueError("Arsip tidak utuh:\n- " + "\n- ".join(broken[:20]))
    frame, meta = load_bundle(bundle)
    lineage_file = bundle.parent / "asal_turunan.csv"
    if not lineage_file.is_file():
        raise ValueError(f"Bukan dataset penelitian terverifikasi: {lineage_file} tidak ada")
    with lineage_file.open(newline="", encoding="utf-8") as handle:
        lineage = {r["sha256_turunan"]: r["sha256_asli"] for r in csv.DictReader(handle)}
    register = {r["sha256"]: r for r in read_register(archive)
                if r["status_provenance"] == VERIFIED and r["sudut"] != "kartu"}
    problems, used = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for row in frame.to_dict("records"):
            source = register.get(lineage.get(row["sha256"]))
            if not source:
                problems.append(f"tanpa berkas kamera terverifikasi: {row['filepath']}")
                continue
            used.append(source["sha256"])
            if row["label"] != source["label"]:
                problems.append(f"label berbeda dari registri: {row['filepath']}")
            if row.get("original_group_id") != f"own:{source['sample_id'].lower()}":
                problems.append(f"ID buah berbeda dari registri: {row['filepath']}")
            fresh = Path(tmp, "ulang.jpg")
            derive(archive / source["berkas"], fresh)
            with Image.open(fresh) as a, Image.open(resolve_path(row["filepath"])) as b:
                if a.size != b.size or np.abs(np.asarray(a, np.int16) - np.asarray(b.convert("RGB"), np.int16)).mean() > 2:
                    problems.append(f"salinan training tidak sama dengan berkas aslinya: {row['filepath']}")
    if len(set(used)) != len(used) or set(used) != set(register):
        problems.append(f"manifest memuat {len(set(used))} dari {len(register)} foto kamera; "
                        "tidak boleh ada yang disisihkan atau diulang")
    if "original_group_id" in frame and frame.groupby("original_group_id").split.nunique().max() > 1:
        problems.append("satu buah tersebar di lebih dari satu split")
    if problems:
        raise ValueError("Bukan dataset penelitian terverifikasi:\n- " + "\n- ".join(problems[:20]))
    return frame, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    importer = commands.add_parser("impor")
    importer.add_argument("folder", nargs="+")
    importer.add_argument("--pemotret", required=True)
    commands.add_parser("periksa")
    commands.add_parser("status")
    commands.add_parser("bangun").add_argument("--final", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "impor":
            added = ingest(args.folder, args.pemotret)
            print(f"{len(added)} foto baru dicatat di {ARCHIVE / 'registri.csv'}")
        elif args.command == "periksa":
            found = verify()
            if found:
                raise ValueError("\n".join(found))
            print(f"{len(read_register(ARCHIVE))} berkas asli utuh")
        elif args.command == "status":
            print(json.dumps(progress(), indent=2, ensure_ascii=False))
        else:
            out = build(final=args.final)
            _, meta = load_bundle(out / "bundle")
            folder = (out / "bundle").relative_to(ROOT_DIR)
            print(f"Dataset {'FINAL' if args.final else 'draf'}: {out.relative_to(ROOT_DIR)}\n"
                  f"foto {meta['counts']}\nbuah {meta['groups']}")
            for pair in meta["near_duplicate_merges"]:
                print(f"PERIKSA, mirip sehingga buahnya digabung satu grup: {pair['first']} ~ {pair['second']}")
            print(f"Audit: python -m scripts.audit_dataset --bundle {folder}")
            if args.final:
                print(f"Studi (docs/EKSPERIMEN.md): python -m src.cv_study protocol --bundle {folder}")
    except ValueError as error:
        raise SystemExit(str(error))


if __name__ == "__main__":
    main()
