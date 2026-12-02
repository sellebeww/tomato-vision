# Integritas dataset

Segel ini mendeteksi perubahan pada foto dan catatan. Ia **tidak** membuktikan asal foto; status asal
tetap diatur oleh [PROVENANCE.md](PROVENANCE.md).

## Lapisan data

| Lapisan | Lokasi | Isi |
|---|---|---|
| Sumber kamera | `data/asli_kamera/` | berkas asli iPhone; saat ini kosong |
| Diterima (diolah AI atau sintetis) | `data/raw/` (300), `data/sumber/*.zip` (209) | 509 foto sebagaimana diterima; induknya tidak diketahui |
| Salinan kurasi | `data/kurasi_rumah/` | salinan identik hasil seleksi |
| Training | `data/training/utama/` | salinan identik 117 foto dan bundle training |

Latih dari lapisan training:

```bash
python -m src.train --dataset data/training/utama/bundle --run outputs/experiments/utama
```

## Perintah

```bash
python -m src.integrity verify                        # periksa semuanya; kode keluar 1 bila gagal
python -m src.integrity audit [--berkas own_208]      # riwayat perubahan
python -m src.integrity manifest --alasan "..."       # segel ulang sesudah perubahan yang disengaja
python -m src.integrity sign --kunci ~/.ssh/tomato_segel
python -m src.integrity export /Volumes/NAMA_DRIVE    # salinan terverifikasi, hanya-baca
python -m src.integrity verify --root FOLDER_SALINAN
```

## Isi folder `integrity/`

| Berkas | Isi |
|---|---|
| `foto.csv` | 509 foto: lokasi, SHA-256, label, status, hash induk |
| `turunan.csv` | semua gambar lain di `data/` beserta hash induknya |
| `dokumen.csv` | README, dataset card, provenance, catatan CSV, bundle, ZIP sumber, kode pemeriksa |
| `audit.jsonl` | log berantai: waktu, alasan, berkas, hash sebelum dan sesudah |
| `segel.json` | hash ketiga manifest dan ujung log; berkas inilah yang ditandatangani |
| `riwayat/` | segel dan tanda tangan sebelumnya |

## Yang diperiksa `verify`

Foto berubah, hilang, bertambah, atau berganti nama; label, status, atau hash di `seleksi.csv` berubah;
dokumen berubah, hilang, atau bertambah; catatan saling tidak sinkron (`seleksi.csv`, `status/`,
`annotations.csv`, `labels.csv`, manifest bundle, tabel status README kurasi, sidik bukti di
PROVENANCE.md); log audit atau manifest diubah; tanda tangan tidak cocok.

`manifest` menolak menyegel bila catatan tidak sinkron, status "kamera terverifikasi" tanpa bukti, atau
ada gambar tanpa hubungan induk. Untuk gambar olahan baru, tambahkan baris di `integrity/induk.csv`:

```
lokasi,induk_sha256,proses
data/olahan/contoh.jpg,<sha256 foto induk atau tidak_diketahui>,crop dan resize
```

## Tanda tangan

Buat kunci sekali, **dengan frasa sandi**, dan jangan menyimpannya di dalam proyek:

```bash
ssh-keygen -t ed25519 -f ~/.ssh/tomato_segel -C tomato-vision
python -m src.integrity sign --kunci ~/.ssh/tomato_segel
```

Catat sidik `SHA256:...` yang dicetak di tempat di luar komputer ini (misalnya kirim ke dosen atau
anggota kelompok), lalu periksa dengan:

```bash
python -m src.integrity verify --sidik SHA256:...
```

Sesudah setiap `manifest`, segel baru perlu ditandatangani lagi.

## Batas

- Perubahan baru tercatat di log saat `manifest` dijalankan. Perubahan yang dibalik sebelum itu tidak
  meninggalkan jejak. Log dimulai 30 November 2026; riwayat sebelumnya hanya ada di folder cadangan.
- Tanpa tanda tangan dan `--sidik`, orang yang bisa menulis ke proyek dapat mengubah berkas lalu
  menyegel ulang. Rantai log hanya mendeteksi suntingan yang tidak menghitung ulang rantainya.
- Siapa pun yang memegang kunci dan frasa sandinya dapat menandatangani segel baru.
- Waktu di log dan segel berasal dari jam komputer.
- Kode pemeriksa berada di proyek yang sama. Untuk pemeriksaan independen, jalankan salinan kode dari
  arsip hanya-baca.
- Izin hanya-baca mencegah penimpaan tidak sengaja, bukan pemilik komputer.
- Di luar cakupan: berkas selain gambar dan daftar dokumen di atas, `outputs/`, `site/`, dan `models/`.
