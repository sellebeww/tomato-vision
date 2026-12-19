# Dari foto asli sampai berkas pengumpulan

> **Catatan (Desember 2026).** Panduan ini mendokumentasikan alur studi CNN dari nol (`src.cv_study`). Penelitian sekarang membandingkan 21 model dan memakai data publik tambahan; lihat [PERBANDINGAN_MODEL.md](PERBANDINGAN_MODEL.md). Paket `submission/` sekarang berisi revisi untuk studi perbandingan, dibuat dengan `python -m scripts.pengumpulan_perbandingan susun` lalu `kemas`; paket lama dari studi CNN ini sudah dihapus. Perintah `scripts.buat_pengumpulan` di bawah hanya untuk studi CNN.

Alur untuk dataset kamera. Foto disiapkan menurut [PEMOTRETAN.md](PEMOTRETAN.md). Semua perintah dijalankan dari
root proyek.

## 0. Lingkungan

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-submission.txt
python -m unittest discover -s tests          # sekitar 6 menit; semua harus lulus sebelum mulai
```

Gunakan lingkungan ini untuk seluruh langkah. Versi paket berbeda dapat mengubah hasil training.

## 1. Impor dan pantau

```bash
python -m scripts.ingest_kamera impor ~/Pictures/impor_k2/K2-* --pemotret "Nama"
python -m scripts.ingest_kamera status        # kemajuan 45 buah / 180 foto dan peringatan bias pemotretan
python -m scripts.ingest_kamera periksa
```

Isi kolom `latar` di `docs/pemotretan/catatan_pemotretan.csv` setiap kali memotret. Tanggapi peringatan `status`
selagi buah masih ada; sesudah pengumpulan selesai, bias pemotretan tidak bisa diperbaiki.

## 2. Bekukan dataset

```bash
python -m scripts.ingest_kamera bangun --final
python -m scripts.audit_dataset --bundle data/dataset_k2/<id>/bundle
python -m src.integrity manifest --alasan "dataset kamera final"
```

`--final` mensyaratkan minimal 45 buah, 15 buah per kelas, dan 180 foto. Pembagiannya per buah (seed 42): test
sekitar 20% (3 dari 15 buah per kelas), val sekitar 15%, sisanya train. Sesudah dibekukan
(`data/dataset_k2/final.json`), foto tambahan tidak dapat membuat dataset final baru: selesaikan pengumpulan dulu.

Baca `outputs/audit_dataset/audit.json` sebelum training:

| Isi | Tindakan bila bermasalah |
|---|---|
| `research_data: false` | jangan lanjut; perbaiki penyebab yang disebut `provenance_check` |
| `near_duplicate_merges` | periksa pasangan foto: ID buah salah atau foto terlalu mirip |
| peringatan latar, hari, atau perangkat | satu kondisi pemotretan melekat pada satu kelas |
| `latar_saja` jauh di atas 0,33 | latar membocorkan kelas; laporkan, atau kumpulkan ulang |

## 3. Studi

```bash
STUDI=outputs/experiments/k2
BUNDLE=data/dataset_k2/<id>/bundle
python -m src.cv_study --root $STUDI protocol --bundle $BUNDLE   # bekukan fold, konfigurasi, seed
python -m src.cv_study --root $STUDI sweep --workers 2           # 3 konfigurasi x 5 fold x 3 seed
python -m src.cv_study --root $STUDI summarize
python -m src.cv_study --root $STUDI select
python -m src.cv_study --root $STUDI final                       # latih ulang pada seluruh development
python -m src.cv_study --root $STUDI test                        # SATU kali
```

`sweep` bisa dilanjutkan bila terputus; di macOS awali dengan `caffeinate -i` agar komputer tidak tidur.

**Perkiraan lama** (diukur 30 November 2026, Apple M1 8 GB, 135 foto sintetis berukuran sama, run 1 dan 3 epoch lalu
diekstrapolasi ke batas 40 epoch): satu run sekitar 2,1 menit (`regularized`) sampai 5,8 menit (`baseline_augmented`).
45 run cross-validation paling lama sekitar 3,3 jam berurutan atau 2,4 jam dengan 2 worker; `final` 3 seed paling lama
sekitar 17 menit. Early stopping dapat memperpendeknya. Ini perkiraan, bukan lama studi yang sudah dijalankan; angka
nyata ditulis penyusun ke laporan dan PPT dari catatan tiap run.

Acuan pretrained (opsional, hanya development, tidak mengubah seleksi; mengunduh bobot ImageNet sekali):
`python -m src.pembanding_pretrained --studi $STUDI`. Bila unduhan gagal dengan `CERTIFICATE_VERIFY_FAILED`,
jalankan dengan `SSL_CERT_FILE="$(python -c 'import certifi; print(certifi.where())')"`.

| Aturan | Penegak |
|---|---|
| Hanya foto yang tertelusur ke berkas kamera; label dan ID buah sama dengan registri; tidak ada foto disisihkan | `verify_research`, dijalankan `protocol`, `test`, dan penyusun berkas |
| Satu buah tidak pernah terpecah antar test, fold, atau training | split per buah, diperiksa ulang tiap bundle dimuat |
| Seleksi hanya dari CV; aturan ditulis sebelum training | `protocol.json`, `selection.json` |
| Test dinilai sekali, juga lintas folder studi | `test_evaluation.json` dan `data/uji_terkunci.jsonl` |
| `src.experiment` dan `src.evaluate` menolak data kamera | agar test tidak dinilai di luar studi |

Setelah melihat hasil test, jangan mengubah konfigurasi lalu menilai test yang sama lagi. Perubahan model memerlukan
buah baru sebagai test baru.

Konfigurasi yang dibandingkan ada di `K2_CONFIGS` ([src/cv_study.py](../src/cv_study.py)). Pembanding tanpa CNN
(proporsi kelas, warna, bingkai tepi) dihitung otomatis pada fold dan test yang sama.

## 4. Berkas pengumpulan

Periksa `tugas/identitas.json` (kelas, grup, nomor grup, anggota, daftar alat AI). Kolom `analisis_tim` dapat diisi paragraf
tim sendiri; paragraf itu ditambahkan ke bagian Analysis. Template resmi dicari di `tugas/template/` (salin dari
dosen; tidak masuk git).

```bash
python -m scripts.buat_pengumpulan susun --studi outputs/experiments/k2
# buka DOCX di outputs/pengumpulan/ dengan Word, periksa tata letak, Simpan Sebagai PDF (nama sama, folder sama)
python -m scripts.buat_pengumpulan kemas
```

`susun` bekerja di `outputs/pengumpulan/`. `kemas` mengisi `submission/` hanya dengan berkas yang dikumpulkan:

| Berkas (awalan `IS794-Deep Learning-<kelas>-<nomor grup>`) | Syarat tugas |
|---|---|
| `-Presentation.pptx` | PPT |
| `-Presentation.pdf` | salinan PDF slide, diekspor dari PowerPoint (opsional) |
| `-Code.ipynb` | notebook, sudah dijalankan dan berdiri sendiri (hanya butuh ZIP dataset) |
| `-Report.pdf` | laporan pada template dosen |
| `-Dataset.zip` | dataset |
| `-Presentation Final.zip` | semua berkas di atas, untuk diunggah |

`susun` melatih ulang model akhir satu kali di dalam notebook, jadi butuh waktu tambahan.

Teks Analysis dibentuk dari angka studi menurut aturan sederhana. Tim wajib membacanya, menambahkan penjelasan dari
pengamatan foto yang salah diklasifikasikan, dan memeriksa daftar rujukan.

## Foto lama untuk eksperimen historis

```bash
python -m src.manifest                      # bundle dari data/annotations.csv
python -m src.cv_study --root outputs/experiments/foto_lama protocol --bundle data/prepared/<id> --foto-lama
```

Opsi ini mereproduksi eksperimen historis, pada arsip gambar historis. Berkas untuk peninjauan mencatat bahwa bukti kamera belum tersedia. Studi akhir memakai 300 gambar, dan 45 hash uji juga terdapat pada evaluasi sebelumnya. Alur kajian data primer memakai K2 setelah data tersedia.

## Latihan tanpa foto kamera

`--latihan` pada `audit_dataset`, `cv_study protocol`, dan `buat_pengumpulan susun` menjalankan alur pada data lain.
Hasil latihan diberi tanda "LATIHAN", tidak boleh ditulis ke `submission/`, dan studi latihan ditolak sebagai berkas
pengumpulan.

## Batas

- Gerbang provenance bertumpu pada metadata iPhone saat impor. EXIF dapat dipalsukan; simpan foto asli di iPhone,
  foto kartu, dan salinan di Drive sebagai bukti pendukung.
- Test hanya 9 buah (27 foto) bila jumlahnya tepat 45. Interval kepercayaannya lebar, apa pun angkanya.
- Impor HEIC **belum diuji dengan foto asli tim**. Yang sudah diuji: berkas buatan `sips` dan pillow-heif (orientasi
  EXIF 1-8) dan satu berkas iPhone 11 publik. Uji 1-2 foto iPhone tim sebelum sesi pemotretan.
- Demo web belum bisa mengekspor studi K2: `src.export_web` hanya menerima dua studi lama.
- Hasil training tidak dijamin identik antar perangkat atau versi TensorFlow.
