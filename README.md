<p align="center"><img src="web/logo.png" alt="Tomato Vision" width="120"></p>

<h1 align="center">Tomato Vision</h1>

<p align="center"><b>Klasifikasi Tingkat Kesegaran Tomat (Segar, Tidak Segar, Busuk) Menggunakan Convolutional Neural Network (CNN) Berbasis TensorFlow yang Dilatih dari Nol</b></p>

<p align="center">
  <a href="https://colab.research.google.com/github/sellebeww/tomato-vision/blob/main/notebooks/tomato_vision_colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
  <a href="https://github.com/sellebeww/tomato-vision/actions/workflows/pages.yml"><img src="https://github.com/sellebeww/tomato-vision/actions/workflows/pages.yml/badge.svg" alt="Deploy demo"></a>
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/TensorFlow-2.16.1-orange" alt="TensorFlow 2.16.1">
</p>

<p align="center"><b>Demo online: <a href="https://sellebeww.github.io/tomato-vision/">sellebeww.github.io/tomato-vision</a></b></p>

<p align="center"><img src="docs/poster.png" alt="Poster Tomato Vision" width="560"></p>

Proyek kelompok **IS794 Deep Learning** (Kelas D, Grup 9 "Ubur Ubur Ikan Lele"), Program Studi Sistem Informasi, Universitas Multimedia Nusantara.

---

## Overview

Penilaian kesegaran tomat dengan mata bersifat subjektif. Proyek ini melatih **CNN dari bobot acak** (TensorFlow/Keras, tanpa pretrained) untuk menilai **kondisi visual** satu tomat dari fotonya: `segar`, `tidak_segar`, atau `busuk`. Keluarannya berupa dugaan kelas, probabilitas, dan penanda **perlu tinjauan**; bukan penilaian keamanan pangan.

- **Pertanyaan penelitian:** (1) apakah CNN dari nol dapat membedakan tiga kondisi tomat, dan (2) bagaimana mengujinya pada data kecil tanpa terkecoh oleh foto buah yang sama atau latar foto.
- **Data:** 300 foto dari 100 buah (tiga kondisi per buah), lihat [Dataset](#dataset).
- **Metode:** tiga kandidat CNN, validasi silang per buah (5 fold x 3 seed), tiga pembanding sederhana, dan uji terkunci yang dinilai **satu kali**.
- **Hasil utama:** CNN terpilih mencapai **65,9%** akurasi pada 45 foto uji terkunci (acak: 33,3%; pembanding terbaik: 48,9%).

### Key Features

- **Dari nol:** tanpa bobot pretrained; CPU saja sudah cukup.
- **Evaluasi tahan kebocoran:** satu buah tidak pernah berada di lebih dari satu split atau fold; pembanding "latar saja" mengukur seberapa jauh latar membocorkan label.
- **Protokol dibekukan:** aturan pemilihan model ditulis sebelum training dan data uji tidak dibuka sampai pemilihan selesai.
- **Privat:** demo web menjalankan model di browser lewat JavaScript, jadi foto tidak diunggah ke server mana pun.
- **Teruji:** kesamaan Keras, Python, dan JavaScript dicek otomatis di CI (selisih probabilitas < 1e-6).

## Key Contributions

- Protokol evaluasi yang jujur untuk data kecil: pembagian per buah, validasi silang bergrup, pembanding sederhana, dan uji kunci sekali pakai.
- Bukti bahwa **augmentasi** menentukan: tanpa augmentasi akurasi validasi silang tertahan di 33% (setara acak), dengan augmentasi 66,8%.
- Ekspor model Keras ke inferensi JavaScript murni yang terbukti sama dengan Keras, sehingga demo statis di GitHub Pages tetap privat.
- Audit data otomatis: duplikat, kebocoran antar split, bias latar, status asal foto (provenance), dan segel integritas berkas.

## Project Architecture / Research Workflow

```text
1 Dataset 3 kondisi/buah -> 2 Cek hash & label -> 3 Audit kebocoran & bias -> 4 Kunci data uji per buah -> 5 CV 5 fold x 3 seed
        -> 6 Pilih model (aturan awal) -> 7 Latih ulang di development -> 8 UJI SATU KALI -> 9 Analisis & pembanding -> 10 Demo CLI / web
```

```text
foto + label
     |
     v
 training TensorFlow/Keras  -->  model.keras  -->  python -m src.predict   (TensorFlow asli: lokal / Colab)
 (CPU, seed tetap)                    |
                                      | python -m src.export_web
                                      v
                        bobot float32 + graf (model.json, weights.bin)
                                      |
                                      v
                   inferensi JavaScript murni di browser (GitHub Pages)
```

| Tahap | Input | Output | Tools |
|---|---|---|---|
| Audit data | foto, label | laporan duplikat, kebocoran, bias | `scripts/audit_dataset.py` |
| Studi | dataset beku | pemilihan model, CV, uji terkunci | `src/cv_study.py` |
| Ekspor | model Keras | `site/` (JavaScript) | `src/export_web.py` |
| Pakai | foto baru | dugaan + probabilitas + tinjauan | `src/predict.py`, demo web |

## Installation

Python **3.11** (diuji: 3.11.9, macOS arm64). CPU saja; GPU tidak diperlukan.

```bash
git clone https://github.com/sellebeww/tomato-vision.git
cd tomato-vision
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

Tanpa instalasi: buka [notebook Colab](https://colab.research.google.com/github/sellebeww/tomato-vision/blob/main/notebooks/tomato_vision_colab.ipynb) (belum diuji di Colab; isinya sudah dijalankan lokal).

## Dataset

| | |
|---|---|
| Jumlah | **300 foto** dari **100 buah**, tiga kondisi per buah (`segar`, `tidak_segar`, `busuk`) |
| Pembagian | development 255 foto (85 per kelas) dan **uji terkunci 45 foto** (15 per kelas, 15 buah) |
| Format | JPG/PNG; label dan hash SHA-256 di `labels.csv` |
| Pembagian per buah | satu buah hanya berada di satu peran/fold |

**Asal foto (dicatat apa adanya):** menurut pernyataan pemilik, foto tomat diambil sendiri dengan iPhone lalu diolah dengan ChatGPT. Berkas asli kamera dan EXIF tidak tersedia, sehingga statusnya **Personal Photo, AI-Processed (Owner-Attested)** dan jumlah foto "Original Camera Verified" adalah 0. Kelayakannya sebagai data primer ditentukan dosen. Rincian: [docs/PROVENANCE.md](docs/PROVENANCE.md) dan [docs/DATASET.md](docs/DATASET.md).

Foto tidak ikut repo (`data/raw/` ada di `.gitignore`); hanya 6 foto validation yang diterbitkan sebagai contoh demo (`site/examples/`, tanpa EXIF).

## Training

```bash
# studi lengkap (perlu foto di data/raw/; --root = folder studi yang baru)
R=outputs/experiments/foto_lama
python -m src.cv_study --root $R protocol --foto-lama
python -m src.cv_study --root $R sweep
python -m src.cv_study --root $R summarize
python -m src.cv_study --root $R select
python -m src.cv_study --root $R final
python -m src.cv_study --root $R test       # menilai data uji terkunci SATU kali

# training satu kali dan prediksi
python -m src.pipeline --output outputs/experiments/saya_v1
python -m src.predict foto.jpg --run outputs/experiments/saya_v1/baseline
```

Seed 42, operasi deterministik, CPU. Setiap run menyimpan versi runtime, konfigurasi, snapshot source, dan hash data; direktori output harus baru (model lama tidak ditimpa). Rincian per langkah: [docs/EKSPERIMEN.md](docs/EKSPERIMEN.md). Hasil bit-per-bit lintas perangkat tidak dijamin.

## Results

### Studi akhir (300 foto, 100 buah)

Akurasi pada **45 foto uji terkunci** (dinilai satu kali):

| Model | Akurasi | Macro-F1 |
|---|---:|---:|
| Tebakan mayoritas | 33,3% | 0,167 |
| Latar saja | 37,8% | 0,364 |
| Fitur warna | 48,9% | 0,486 |
| **CNN baseline + augmentasi (terpilih)** | **65,9%** (+/- 9,0 antar seed) | **0,655** |

Validasi silang per buah (5 fold x 3 seed):

| Konfigurasi | Parameter | Akurasi validasi | Macro-F1 |
|---|---:|---:|---:|
| baseline | 423.619 | 33,2% | 0,286 |
| **baseline + augmentasi** | 423.619 | **66,8%** | 0,662 |
| regularized (GroupNorm) | 96.019 | 38,2% | 0,344 |

Confusion matrix uji terkunci (gabungan 3 seed; baris = sebenarnya, kolom = prediksi):

| | segar | tidak_segar | busuk |
|---|---:|---:|---:|
| **segar** | 27 | 7 | 11 |
| **tidak_segar** | 14 | 25 | 6 |
| **busuk** | 7 | 1 | 37 |

Recall: busuk 82%, segar 60%, tidak segar 56%. Uji ketahanan: buram 64,4%, gelap 54,8%, terang 53,3%.

**Pembahasan.** Augmentasi adalah faktor paling berpengaruh. Kelas busuk paling mudah dikenali (lesi jelas); segar dan tidak segar sering tertukar. **Batas klaim:** 45 foto uji dan 100 buah membuat hasil ini indikatif, bukan bukti kinerja pada foto baru; ketiga kondisi tiap buah berlatar hampir identik, dan asal foto belum terverifikasi kamera.

### Model pada demo web

Demo web saat ini menjalankan model dari eksperimen terpisah yang lebih awal (`own_v4_ref22`, 82 foto), bukan model studi akhir di atas. Angka bagian ini dihasilkan otomatis oleh `python -m scripts.sync_docs`; jangan diedit tangan.

<!-- model_info:start -->
Diambil otomatis dari [`site/model_info.json`](site/model_info.json) (model `baseline_augmented`, diekspor 9 Oktober 2026):

- Model: CNN `baseline`, 423.619 parameter, bobot web 1,69 MB. Dilatih dengan TensorFlow 2.16.1 / Keras 3.15.1.
- Ekspor vs Keras: selisih maksimum probabilitas 6.7e-07 (gerbang ekspor: 1.0e-04).
- JavaScript vs Keras (13 kasus uji, `tests/js_parity.mjs`): selisih maksimum keluaran jaringan **8.3e-07** (batas uji 1.0e-04); termasuk pengubahan ukuran foto, selisih probabilitas maksimum **5.8e-07** (batas 1.0e-02).
<!-- model_info:end -->

<!-- results:start -->
Diambil otomatis dari [`site/data/report.json`](site/data/report.json) (studi `own_v4_ref22`, model demo web). Data: 82 foto berlabel dari 12 sesi; satu split tetap berbasis sesi: 70 train, 6 validation (sesi B05_linen, B08_beton), 6 test terkunci (sesi B06_talenan, B07_baja, belum dinilai).

| Kandidat | Parameter | Akurasi train | Akurasi validation | Macro-F1 validation | Loss validation |
|---|---|---|---|---|---|
| **baseline_augmented** (terpilih) | 423.619 | 98,6% | 100,0% (6/6) | 1,000 | 0,100 |
| regularized | 96.019 | 75,7% | 66,7% (4/6) | 0,556 | 0,505 |

Aturan seleksi: macro-F1 validation tertinggi, lalu loss validation terendah. Validation juga dipakai untuk early stopping, jadi skornya optimistis; dengan hanya 6 foto, satu foto salah mengubah akurasi 16,7%. Angka ini indikasi awal, bukan bukti generalisasi.
<!-- results:end -->

| | |
|---|---|
| ![Halaman utama demo](docs/screenshots/demo-1-beranda.png) | ![Hasil prediksi](docs/screenshots/demo-2-prediksi.png) |
| **Halaman utama.** Ringkasan proyek dan status model. | **Prediksi.** Pilih foto; hasil berupa probabilitas per kelas. |
| ![Tab dataset](docs/screenshots/demo-3-dataset.png) | ![Tab evaluasi](docs/screenshots/demo-4-evaluasi.png) |
| **Dataset.** Distribusi kelas dan audit kebocoran. | **Evaluasi.** Akurasi, confusion matrix, dan batas klaim. |

### Memakai model

```bash
python -m src.predict foto.jpg                  # satu foto
python -m src.predict a.jpg b.png folder_foto/  # banyak foto dan/atau folder
python -m src.predict foto.jpg --json           # JSON lengkap
```

```text
foto.jpg
  Dugaan      : tidak_segar (83.6%) -> PERLU TINJAUAN
  Probabilitas: segar   0.0% | tidak_segar  83.6% | busuk  16.4%
```

Preprocessing dan ambang "perlu tinjauan" identik dengan demo web. Demo menerima JPG/PNG/WebP (hingga 20 foto, maks. 10 MB per foto) dan tidak memuat skrip atau font pihak ketiga.

**Keterbatasan:** bukan detektor tomat (objek merah lain bisa mendapat probabilitas tinggi), mudah gagal pada pencahayaan/latar/kamera berbeda, bukan jaminan keamanan pangan, dan belum siap produksi (`production_ready: false`).

## Project Structure

```text
src/             pipeline: manifest, split per buah, model, train, evaluate, cv_study, pembanding, predict, app lokal
site/            demo statis GitHub Pages (index.html, app.js, tomato-core.js, worker.js, model_info.json, data/)
models/release/  model Keras yang sama dengan bobot demo
notebooks/       tomato_vision_colab.ipynb
scripts/         audit_dataset, ingest_kamera, buat_pengumpulan, sync_docs, dan skrip pendukung
tests/           tes Python (unittest) dan tes JavaScript (js_parity, site_smoke)
configs/ docs/   konfigurasi; dataset card, provenance, integritas, panduan eksperimen, poster
tugas/           identitas tim dan template laporan
.github/         workflow CI + deploy GitHub Pages
```

**Tes** (dari root repo, venv aktif):

```bash
python -m unittest discover -s tests -v   # semua tes Python
node tests/js_parity.mjs                  # paritas JavaScript vs Keras
python -m scripts.sync_docs --check       # README sesuai site/model_info.json
```

**CI** ([pages.yml](.github/workflows/pages.yml)): setiap push yang menyentuh `site/` atau README menjalankan tes paritas JavaScript dan pemeriksaan README, lalu men-deploy demo ke GitHub Pages. Pages harus diaktifkan sekali: **Settings > Pages > Source: GitHub Actions**.

## Tim

| Nama | NIM |
|---|---|
| Vassel Goleyu (ketua) | 00000138850 |
| Leonarto | 00000126969 |
| Javier | 00000124728 |
| Gary | 00000081808 |
| Revelyne Nadya | 00000134182 |

## Acknowledgments

- **Big Data Lab, Program Studi Sistem Informasi, Universitas Multimedia Nusantara (UMN).**
- Dosen pengampu IS794 Deep Learning, Kelas D: Monika Evelin Johan, S.Kom., M.M.S.I.
- AI tools: Claude Code (Anthropic) membantu audit proyek serta menulis kode pipeline, evaluasi, pengujian, dan dokumentasi.

## Contact

Untuk pertanyaan atau masalah, buka [issue di GitHub](https://github.com/sellebeww/tomato-vision/issues).

## License

Repo ini belum memiliki berkas lisensi, jadi hak penggunaan belum diberikan secara eksplisit. Foto tomat adalah milik tim dan tidak dipublikasikan penuh. Model dilatih dari bobot acak, tanpa dataset publik atau bobot pretrained.
