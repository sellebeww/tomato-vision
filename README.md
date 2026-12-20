<p align="center"><img src="web/logo.png" alt="Tomato Vision" width="120"></p>

<h1 align="center">Tomato Vision</h1>

<p align="center"><b>Tomato Vision: Perbandingan Model Klasifikasi Kesegaran Tomat (Segar, Tidak Segar, Busuk) dari Fitur Klasik, CNN dari Nol, dan Transfer Learning</b></p>

<p align="center">
  <a href="https://colab.research.google.com/github/sellebeww/tomato-vision/blob/main/notebooks/tomato_vision.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
  <a href="https://github.com/sellebeww/tomato-vision/actions/workflows/pages.yml"><img src="https://github.com/sellebeww/tomato-vision/actions/workflows/pages.yml/badge.svg" alt="Deploy demo"></a>
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/TensorFlow-2.16.1-orange" alt="TensorFlow 2.16.1">
</p>

<p align="center"><b>Demo online: <a href="https://sellebeww.github.io/tomato-vision/">sellebeww.github.io/tomato-vision</a></b></p>

Proyek kelompok **IS794 Deep Learning** (Kelas D, Grup 9 "Ubur Ubur Ikan Lele"), Program Studi Sistem Informasi, Universitas Multimedia Nusantara.

---

## Ringkasan proyek

Penilaian kesegaran tomat dengan mata bersifat subjektif. Proyek ini **membandingkan 20+ model** untuk menilai **kondisi visual** satu tomat dari fotonya: `segar`, `tidak_segar`, atau `busuk`. Model dibagi tiga keluarga: **klasik** (fitur warna dan tepi), **CNN dari nol**, dan **transfer learning** (backbone ImageNet beku + regresi logistik atau SVM). Model terbaik dijalankan langsung di browser. Keluarannya berupa dugaan kelas, probabilitas, **indeks kesegaran 0–100**, **peta fokus** (bagian foto yang membuat model menilai begitu), dan penanda **perlu tinjauan**; bukan penilaian keamanan pangan.

**Pertanyaan penelitian.** Keluarga model mana yang paling baik membedakan tiga kondisi visual tomat dari 300 foto, bila semua foto dari buah yang sama selalu berada dalam satu fold? Seberapa jauh hasilnya bertahan pada foto tomat dari sumber lain?

| Temuan | Isi |
|---|---|
| Pemenang | Transfer learning (fitur backbone ImageNet beku + regresi logistik): macro-F1 sekitar 0,79 pada validasi silang per buah. CNN dari nol menyusul (0,74); dengan momentum BatchNorm bawaan Keras (0,99) hanya 0,21, dan ablasi menunjukkan kenaikannya terutama dari momentum 0,9 (0,70 tanpa augmentasi), bukan dari augmentasi. Model klasik pada fitur warna dan tepi paling tinggi 0,47. |
| Peringkat | Lima model transfer learning teratas berselisih kurang dari satu simpangan baku. Urutan di antara mereka bukan bukti peringkat. |
| Generalisasi | Model dari 300 foto sendiri sudah cukup baik pada foto meja pihak lain (akurasi seimbang 0,87) tetapi menuduh 52% tomat kebun sehat sebagai rusak dan hanya mengenali 25% crop tomat busuk Roboflow. Tiga dataset publik CC BY 4.0 (3.104 gambar) dipakai bersama lewat **label parsial**; hasilnya dinilai pada foto yang tidak ikut latih. |
| Pembeda | (1) Label dari sumber berbeda dilatih sebagai **himpunan** (“Rotten” = tidak segar atau busuk) dengan EM, bukan dipaksa jadi satu kelas. (2) **Peta fokus** di browser plus uji kuantitatif pada 895 foto berkotak: bagian terpenting jatuh di dalam tomat pada 16% foto vs tebakan acak 11%, jadi hanya sedikit di atas acak. (3) **Indeks kesegaran** ordinal 0–100. (4) Uji lintas sumber “sumber baru” dengan kriteria yang ditetapkan sebelum dijalankan. |
| Demo web | MobileNetV2 + regresi logistik, 8,8 MB, berjalan di browser tanpa unggah foto. |

Catatan keputusan desain, riwayat revisi, kontribusi tim, dan batas verifikasi tersedia di [Catatan Proses Kreatif](docs/PROSES_KREATIF.md). Rincian perbandingan: [docs/PERBANDINGAN_MODEL.md](docs/PERBANDINGAN_MODEL.md).

## Keputusan desain dan eksperimen

- **Kelompokkan gambar berdasarkan ID buah.** Tiap buah punya tiga foto (satu per kondisi) dan selalu berada di satu fold. Validasi silang 5 lipatan × 3 pengacakan; tidak ada uji terkunci yang bersih karena 45 foto uji lama sudah pernah dinilai.
- **Banyak model, hiperparameter tetap.** Semua nilai ditulis di kode sebelum dijalankan; tidak ada tuning pada CV. Aturan pilih: macro-F1 tertinggi, bila selisih kurang dari satu simpangan baku pilih log loss lebih rendah, lalu parameter lebih sedikit.
- **Periksa jalan pintas.** Model yang hanya melihat latar (tepi gambar) dipakai sebagai acuan; skornya mendekati tebakan acak.
- **Uji di domain lain.** Model dinilai pada foto dari tiga dataset publik (blok uji tidak ikut latih), dan varian “tanpa sumber itu” menilai sumber baru yang sungguhan.
- **Label sebagai himpunan.** Dataset kualitas Khatun dkk. hanya mengenal Fresh/Rotten; karena “Rotten” campuran keriput dan berjamur, ia dilatih sebagai {tidak_segar, busuk} lewat EM (`src/lintas_sumber.py`).
- **Uji apakah model melihat tomatnya.** Peta fokus (occlusion) dinilai dengan pointing game pada foto rumah kaca CC0 berkotak (`src/peta_fokus.py`); hasilnya tipis di atas acak dan ditulis apa adanya.
- **Jalankan prediksi di browser.** Bobot Keras diekspor ke graf JavaScript; paritas Keras vs JavaScript diperiksa dengan tes (`tests/js_parity.mjs`, batas 1e-4).
- **Tandai prediksi yang perlu ditinjau.** Ambang dikalibrasi dari prediksi out-of-fold (bukan data latih).

## Alur

```text
300 foto (100 buah x 3) --> fitur (warna/tepi | backbone ImageNet beku) --> 20+ model --> CV per buah --> aturan pilih
        |                                                                                     |
        +--> + 3 dataset publik (label parsial, EM) --> uji lintas sumber
        +--> model terbaik --> Keras --> graf JS --> demo web (indeks kesegaran, peta fokus)
```

| Tahap | Perintah | Keluaran |
|---|---|---|
| Fitur | `python -m src.perbandingan_model fitur` | warna + 5 backbone (butuh internet sekali) |
| CNN dari nol | `python -m src.perbandingan_model cnn --ulang 1` | prediksi out-of-fold per fold (lambat) |
| Bandingkan | `python -m src.perbandingan_model hitung` | `perbandingan_model.json` / `.md` |
| Data eksternal | `python -m src.gabung_eksternal` | percobaan awal: CV dengan/tanpa crop ParsaVictor |
| Foto Khatun + CC0 | `uv run --no-project --with pyarrow==16.1.0 --with pillow --with scipy --with "numpy<2" python -m src.data_khatun` | crop, `manifest.csv`, kotak CC0 |
| Lintas sumber | `python -m src.lintas_sumber fitur && python -m src.lintas_sumber hitung` | `lintas_sumber.json` (varian, pemenang, tanpa-satu-sumber) |
| Rakit + ekspor | `python -m src.model_terbaik` | model Keras, `site/`, `models/release/` |
| Uji domain lain | `python -m src.uji_eksternal` | `uji_eksternal.json` |
| Peta fokus | `python -m src.peta_fokus` | `peta_fokus.json`, `tests/fixtures/focus_parity.json` |
| Paritas JS | `node tests/js_parity.mjs --write-info` | `site/model_info.json` |

## Instalasi

Python **3.11** (diuji: 3.11.9, macOS arm64). CPU saja; GPU tidak diperlukan.

```bash
git clone https://github.com/sellebeww/tomato-vision.git
cd tomato-vision
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

Tanpa instalasi: buka [notebook Colab](https://colab.research.google.com/github/sellebeww/tomato-vision/blob/main/notebooks/tomato_vision.ipynb) (belum diuji di Colab; isinya sudah dijalankan lokal).

## Dataset

**Foto sendiri (300 foto, 100 buah).** Tiga kondisi per buah (`segar`, `tidak_segar`, `busuk`); label dan hash SHA-256 di `data/arsip_dataset/labels.csv`. Menurut catatan pemilik, foto sumber diambil dengan iPhone lalu diolah dengan AI. Berkas kamera dan rincian pengolahan belum tersedia untuk verifikasi; jumlah foto kamera terverifikasi adalah 0. Skor di proyek ini adalah bukti eksperimen historis, bukan hasil pada data primer terverifikasi. [Catatan asal gambar](docs/PROVENANCE.md) · [Dokumentasi dataset](docs/DATASET.md)

**Data eksternal (bukan foto sendiri).** Tiga dataset publik, semuanya dibaca dari Hugging Face karena Kaggle tidak bisa diunduh tanpa kredensial:

| Dataset | Lisensi | Dipakai untuk |
|---|---|---|
| [Unified Tomato Detection and Ripeness Dataset](https://huggingface.co/datasets/ParsaVictor/tomato-ripeness-detection) (Parsa Karkooti, 2026), gabungan enam dataset Roboflow; label kematangan | CC BY 4.0 | 1.010 crop latih; 1.248 crop uji |
| Khatun, Razzak, Islam, Uddin (2023), *Data in Brief* 51:109688, [Mendeley Data](https://doi.org/10.17632/s42kpg8h37.1), lewat cermin Project-AgML: 1.986 foto meja Fresh/Rotten dan 1.000 foto kebun Immature/Mature | CC BY 4.0 | 2.094 gambar latih; 892 gambar uji |
| Tomato Detection (Kaggle, andrewmvd; foto rumah kaca Wang dkk., *Agronomy* 2025), 895 foto dengan 4.930 kotak, lewat cermin Project-AgML | CC0 | hanya menguji peta fokus |

Pemetaan label ke skala kita adalah **asumsi**; label diperlakukan sebagai himpunan kelas yang sah (rincian di [docs/DATASET.md](docs/DATASET.md)). Arsip tidak disimpan di git (`data/eksternal/`).

## Hasil

<!-- results:start -->
Diambil otomatis dari [`site/data/perbandingan.json`](site/data/perbandingan.json). Dari 21 model, transfer learning (fitur ImageNet beku + regresi logistik) paling baik: macro-F1 0,74 sampai 0,79 untuk lima backbone, yang hampir sama. Model di demo (MobileNetV2 + data eksternal) 0,76. CNN dari nol terbaik 0,74; dengan momentum BatchNorm bawaan Keras (0,99) hanya 0,21, dan ablasi tanpa augmentasi dengan momentum 0,9 sudah 0,70. Model klasik terbaik 0,47.

| Model | Keluarga | Macro-F1 | Selang 95% |
|---|---|---:|---|
| DenseNet121 + regresi logistik | transfer learning (fitur beku) | 0,794 | 0,75 – 0,84 |
| EfficientNetB0 + regresi logistik | transfer learning (fitur beku) | 0,789 | 0,73 – 0,83 |
| MobileNetV2 + regresi logistik | transfer learning (fitur beku) | 0,779 | 0,74 – 0,83 |
| ConvNeXt-Tiny + regresi logistik | transfer learning (fitur beku) | 0,774 | 0,73 – 0,83 |
| **MobileNetV2 + regresi logistik + data eksternal** (dipakai di demo) | dipakai di demo | 0,762 | 0,73 – 0,81 |
| ResNet50 + regresi logistik | transfer learning (fitur beku) | 0,745 | 0,70 – 0,80 |
| CNN dari nol (+ augmentasi) | CNN dari nol | 0,737 | 0,69 – 0,78 |
| ConvNeXt-Tiny + SVM RBF | transfer learning (fitur beku) | 0,681 | 0,63 – 0,73 |
| Random Forest | klasik (fitur warna) | 0,474 | 0,43 – 0,51 |
| hanya melihat latar | acuan | 0,346 | 0,33 – 0,38 |
| tebak kelas terbanyak | acuan | 0,167 | 0,17 – 0,17 |

Model yang dipakai di demo ditandai. 5 model teratas berselisih kurang dari 1 simpangan baku, jadi urutan di antaranya bukan bukti peringkat.

**Uji ke sumber foto lain** (foto yang tidak ikut latih; “sumber baru” = dilatih tanpa sumber itu):

| Uji | Ukuran | n | Hanya foto sendiri | Sumber baru | Model dipakai |
|---|---|---:|---:|---:|---:|
| Foto meja dari pihak lain | akurasi seimbang segar vs bukan segar | 648 | 87,4% | 88,0% | 95,7% |
| Crop tomat busuk dari Roboflow | akurasi seimbang busuk vs bukan | 1248 | 61,1% | 57,8% | 89,4% |
| Tomat kebun yang sehat | tidak dituduh rusak | 244 | 48,4% | 95,5% | 100,0% |

**Apakah model melihat tomatnya?** Pada 895 foto rumah kaca (4930 kotak, tidak dipakai melatih) bagian yang paling memengaruhi dugaan jatuh di dalam tomat pada 16% foto (selang 95% 14–19%); tebakan acak 11%. Di atas tebakan acak, tetapi tipis dan beresolusi kasar (sel 5×5), jadi peta ini alat bantu telaah, bukan bukti model memahami tomat.

- Data: 300 foto dari 100 buah (tiap buah 3 kondisi). Asal foto belum terverifikasi; skor adalah bukti eksperimen, bukan jaminan.
- Skor dari validasi silang per buah (5 lipatan × 3 pengacakan; CNN dari nol hanya 1 pengacakan karena lambat dilatih). Tidak ada uji terkunci yang bersih.
- Tambahan 3104 gambar dari 3 dataset publik (CC BY 4.0) berlabel lain: kematangan dan segar/busuk, bukan skala tiga tingkat. Label itu dipetakan sebagai asumsi dan dilatih sebagai himpunan (label parsial).
- Angka “sumber baru” dihitung dengan melatih tanpa sumber itu. Angka model akhir memakai foto uji yang tidak ikut latih, tetapi dari sumber yang sudah dikenal. Dataset Khatun tidak punya ID buah, jadi blok 12 foto dipakai sebagai kelompok. Bila foto uji yang punya kembaran mirip di data latih dibuang, akurasi seimbang foto meja tetap 0,95–0,96, jadi optimisme dari pendekatan ini kecil.
- Kelas “tidak segar” hanya punya contoh pasti dari foto sendiri; di sumber lain ia hanya muncul sebagai salah satu pilihan label “bukan segar”.
<!-- results:end -->

### Jalankan versi TensorFlow

```bash
python -m src.predict foto.jpg                  # satu foto
python -m src.predict a.jpg b.png folder_foto/  # banyak foto dan/atau folder
python -m src.predict foto.jpg --json           # JSON lengkap
```

Preprocessing dan ambang "perlu tinjauan" identik dengan demo web. Demo menerima JPG/PNG/WebP (hingga 20 foto, maks. 10 MB per foto) dan tidak memuat skrip atau font pihak ketiga.

### Model web

<!-- model_info:start -->
Diambil otomatis dari [`site/model_info.json`](site/model_info.json) (model `mobilenet_v2_lr`, diekspor 18 Desember 2026):

- Model: `mobilenet_v2_lr` (arsitektur `mobilenet_v2_lr`), 2.261.827 parameter, bobot web 8,84 MB. Dilatih dengan TensorFlow 2.16.1 / Keras 3.15.1.
- Ekspor vs Keras: selisih maksimum probabilitas 3.8e-06 (gerbang ekspor: 1.0e-04).
- JavaScript vs Keras (13 kasus uji, `tests/js_parity.mjs`): selisih maksimum keluaran jaringan **7.6e-06** (batas uji 1.0e-04); termasuk pengubahan ukuran foto, selisih probabilitas maksimum **5.2e-06** (batas 1.0e-02).
<!-- model_info:end -->

**Keterbatasan:** bukan detektor tomat (objek merah lain bisa mendapat probabilitas tinggi), mudah gagal pada pencahayaan/latar/kamera berbeda, bukan jaminan keamanan pangan, dan belum siap produksi (`production_ready: false`).

### Studi historis CNN dari nol

Studi CNN dari nol pada 300 foto sendiri (100 grup) tetap ada di `outputs/experiments/foto_lama/`, karena studi perbandingan memakai fold dan tensornya. Alur data kamera ada di [docs/EKSPERIMEN.md](docs/EKSPERIMEN.md).

## Struktur proyek

```text
src/             perbandingan_model, gabung_eksternal, lintas_sumber, peta_fokus, data_khatun, model_terbaik, uji_eksternal, export_web, predict, cv_study (studi CNN lama), app lokal
site/            demo statis GitHub Pages (index.html, app.js, tomato-core.js, worker.js, model_info.json, data/)
models/release/  model Keras yang sama dengan bobot demo
data/eksternal/  data berlisensi dari sumber lain (ZIP tidak masuk git)
notebooks/       tomato_vision.ipynb (salinan Code.ipynb pengumpulan)
scripts/         pengumpulan_perbandingan, slide_perbandingan, audit_dataset, ingest_kamera, sync_docs, dan skrip pendukung
tests/           tes Python (unittest) dan tes JavaScript (js_parity, site_smoke)
configs/ docs/   konfigurasi; dataset card, provenance, integritas, panduan eksperimen, poster
tugas/           identitas tim dan template laporan
```

**Tes** (dari root repo, venv aktif):

```bash
python -m unittest discover -s tests -v   # semua tes Python
node tests/js_parity.mjs                  # paritas JavaScript vs Keras
python -m scripts.sync_docs --check       # README sesuai site/model_info.json dan perbandingan.json
```

## Tim

| Nama | NIM |
|---|---|
| Vassel Goleyu (ketua) | 00000138850 |
| Leonarto | 00000126969 |
| Javier | 00000124728 |
| Gary | 00000081808 |
| Revelyne Nadya | 00000134182 |

## Poster dan kredit

<p align="center"><img src="docs/poster.png" alt="Poster Tomato Vision yang merangkum dataset, metode, hasil, dan batas eksperimen" width="560"></p>

- **Big Data Lab, Program Studi Sistem Informasi, Universitas Multimedia Nusantara (UMN).**
- Dosen pengampu IS794 Deep Learning, Kelas D: Monika Evelin Johan, S.Kom., M.M.S.I.
- AI tools: Claude Code (Anthropic) membantu audit proyek serta menulis kode pipeline, evaluasi, pengujian, dan dokumentasi.

## Kontak

Untuk pertanyaan atau masalah, buka [issue di GitHub](https://github.com/sellebeww/tomato-vision/issues).

## Lisensi

Repo ini belum memiliki berkas lisensi, jadi hak penggunaan belum diberikan secara eksplisit. Dataset foto sendiri tidak dipublikasikan penuh. Model memakai bobot ImageNet dari Keras Applications (backbone MobileNetV2, Apache 2.0) dan gambar dari dataset CC BY 4.0 dan CC0 di atas; atribusi sumber ada di bagian Dataset.
