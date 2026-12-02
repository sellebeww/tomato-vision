# Tomato Vision: paket dataset historis

> **Bukan dataset penelitian dan bukan untuk dikumpulkan.** Tidak satu pun foto di sini terverifikasi sebagai
> berkas kamera. Dataset penelitian dibuat dari foto asli lewat `docs/PEMOTRETAN.md`, dan paketnya dihasilkan oleh
> `python -m scripts.buat_pengumpulan`.

`labels.csv` mencatat 529 gambar (`source=own`): segar 191, tidak_segar 169, busuk 169.

| Awalan nama | Jumlah | Status provenance | Berkas di komputer ini |
|---|---:|---|---|
| `own_001`-`own_207` | 207 PNG | pernyataan pemilik 14 Oktober | tidak ada |
| `ref_001`-`ref_022` | 22 JPEG | pernyataan pemilik 14 Oktober | tidak ada |
| `own_208`-`own_507` | 300 JPEG | foto pribadi diolah AI menurut pemilik | di `data/raw/` |

Folder `images/` dan ZIP paket tidak ada di checkout ini. `validate_dataset` karena itu melaporkan berkas hilang;
angka yang diverifikasi dicatat di `report.json`.

## Penamaan

Satu pola untuk semua berkas: huruf kecil, nomor tiga digit, label di akhir.

```
own_001_segar.png          foto asli berformat PNG
ref_001_segar.jpeg         foto asli berformat JPEG
```

Kolom `id` (`own_001`, `own_061`, `ref_001`) sama dengan awal nama berkas dan unik.

## Susunan paket (saat dibuat)

```
labels.csv     tabel induk, satu baris per gambar
report.json    jumlah per sumber/kelas/split dan pemeriksaan integritas
images/        foto, semua di satu folder
TomatoVision_Dataset.zip   seluruh isi di atas dalam satu berkas
```

### Kolom `labels.csv`

| Kolom | Arti |
|---|---|
| `id`, `file` | pengenal unik dan path relatif gambar |
| `label` | `segar` / `tidak_segar` / `busuk`; kosong bila belum dikonfirmasi |
| `source` | `own` (foto asli) |
| `label_status` | `approved` (semua baris) |
| `source_note` | catatan asal foto dan asal label |
| `split` | `train`, `val`, `test`, atau `unassigned` |
| `group_id` | sesi/adegan; foto satu grup tidak boleh terpecah ke split berbeda |
| `approved` | `True` bila label sudah disetujui pemilik |
| `review_status` | `approved`, `pending_review`, atau `unlabeled` |
| `width`, `height`, `sha256` | ukuran piksel dan hash berkas |
| `suggested_label`, `model_prediction`, `model_confidence`, `needs_review`, `notes` | tinjauan foto impor (hanya `unlabeled`) |

## Aturan pemakaian

- Split dibuat per grup: train 403, val 75, test 51. Kolom `split` dan `group_id` di `labels.csv` disalin dari
  bundle yang dibuat saat itu.
- Foto tidak memiliki EXIF, sehingga asal pemotretan tidak dapat dibuktikan dari metadata; perangkat,
  tanggal, dan ID buah tidak tercatat per berkas.
- Proses pelabelan: label `own_061`–`own_207` berasal dari nama berkas dan belum
  diperiksa per foto; label 22 JPEG berasal dari inspeksi visual. Tidak
  ada klaim verifikasi fisik atau penilai kedua.
- Hasil model yang dilaporkan sebelumnya (`own_v1`–`own_v4_ref22`) memakai 82 foto lama.

## Meninjau label

- **Segar:** kulit utuh dan tegang; tetes air, pantulan, dan warna oranye tidak dengan sendirinya menunjukkan kerusakan.
- **Tidak segar:** keriput atau penyusutan terlihat, tanpa ciri busuk yang jelas.
- **Busuk:** bercak kerusakan membusuk, jaringan rusak, atau jamur tampak.
- Bila blur, jarak, bayangan, atau air menutupi ciri pembeda, tandai untuk ditinjau. Jangan
  menyetujui label hanya karena nama berkas atau prediksi model.

## Penambahan 300 foto (25 Nov 2026)

`own_208`–`own_507` berstatus **Personal Photo, AI-Processed (Owner-Attested)** (kolom
`status_provenance` di `labels.csv`). Menurut pernyataan pemilik 30 November 2026, foto diambil sendiri
dengan iPhone lalu dipoles di ChatGPT; percakapan dan berkas asli kamera tidak tersedia. Tidak ada bukti
teknis pemotretan, dan foto ini bukan data primer yang belum diproses. Berkas diterima sebagai ZIP dari
chatgpt.com dan tidak berubah (SHA-256) sejak impor 25 November. Nama asal dicatat di `source_note`.
Keterbatasan dan bukti: `docs/PROVENANCE.md`.

- Setiap buah satu `group_id` (`own:tomat_NNN`) agar tiga kondisi buah yang sama tidak terpisah antar split.
- Split per buah, acak dengan seed 20261125: 70 buah train, 15 val, 15 test (210/45/45 foto, tiap
  kelas seimbang). Test terkunci lama (6 foto) tidak diubah; model lama belum dievaluasi pada test baru.
- Total dataset: 529 foto (segar 191, tidak_segar 169, busuk 169); train 403, val 75, test 51.
- Foto berada di `data/raw/` (diabaikan git). Label dari nama berkas; belum diperiksa per foto oleh penilai kedua.
