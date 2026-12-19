# Dataset card dan protokol pengumpulan

**Status 2 Desember 2026.** Bukti foto primer iPhone belum tersedia. Studi pengumpulan memakai 300 gambar dalam 100 grup. Asal foto bergantung pada pernyataan pemilik. Berkas foto awal belum tersedia untuk diperiksa. Set kurasi 117 gambar dan demo historis 82 gambar memakai pembagian terpisah. [Provenance](PROVENANCE.md) dan [audit proyek](audit/AUDIT_PROYEK_2026-12-02.md) merinci status masing-masing.

## Riwayat pernyataan pemilik pada 14 Oktober 2026

Pemilik mengonfirmasi seluruh 82 foto unik sebagai foto sendiri di rumah,
menggunakan iPhone 13. Saat itu berkas dicatat di `data/raw/`
(60 PNG dan 22 JPEG); `data/annotations.csv` telah diperbarui ke jalur tersebut.
Sumber lama tetap tersedia agar bundle/model historis dapat dibaca.
Seluruh 22 JPEG telah diperiksa satu per satu secara visual dan diberi label segar.
Alasan tiap label tidak lagi disimpan sebagai berkas di proyek. Anotasi aktif kini menerima
82 foto untuk split 70/6/6; 22 label tersebut adalah anotasi visual,
bukan verifikasi kondisi fisik. Semua JPEG tetap satu grup training. Asal dinyatakan langsung oleh pemilik. Berkas sumber kini tidak tersedia untuk audit. ID buah lintas sesi dan kriteria label terperinci
belum terdokumentasi. Tanggal pemotretan tidak tercatat dan jumlah buah tidak
dapat dipastikan. Kendala nyata: terkadang lupa memotret secara rutin.

Uraian bertanggal lebih
lama di bawah merupakan riwayat proyek, termasuk pemakaian label JPEG sebelum
status review diperbaiki; riwayat pendukung untuk model demo lama.

## Sumber dan tujuan

Target adalah kondisi visual satu buah tomat, bukan varietas, tingkat kematangan,
atau keamanan konsumsi. Tomat hijau tidak otomatis tidak segar/busuk.
Data publik dan dummy lama tidak digunakan.

- Folder `data/reference_import/`: 26 file JPEG, 22 unik; empat salinan identik
  dikecualikan tanpa dihapus. Label dan ID buahnya belum dikonfirmasi.
  Nama berkas: `tomat_ref_01`–`tomat_ref_22`; salinan identik berakhiran `_salinan1`.
- Folder `data/raw/`: 60 foto PNG berlabel, 20 per kelas, dalam 10 kelompok
  (`set01`–`set10`).

Foto yang berasal dari buah sama atau skenario sama berbagi satu `group_id`.
Jumlah foto bukan jumlah buah independen, dan augmentasi tidak menambah jumlah
buah independen.

## Kriteria label

| Kelas | Kriteria pengamatan | Hal yang tidak cukup untuk menentukan label |
|---|---|---|
| segar | Kulit relatif kencang, bentuk utuh, tanpa pembusukan tampak | Warna merah saja |
| tidak_segar | Keriput, layu, kehilangan kekencangan tanpa pembusukan nyata | Usia/hari saja |
| busuk | Pembusukan/lesi jaringan atau jamur yang jelas | Warna gelap akibat bayangan |

Foto ambigu: jangan setujui. Catat pengamatan nyata dan diskusikan kriteria
dengan pihak yang berwenang. Foto saja tidak selalu dapat membedakan tekstur/kerusakan
internal. Jangan memaksa semua tahap berdasarkan urutan hari. Sebaiknya dua orang
menilai sebagian foto secara terpisah dan menyelesaikan perbedaan sebelum split dibekukan.

## ID buah dan independensi

Satu buah fisik memakai satu `group_id` sepanjang pengamatan, termasuk ketika
berubah kelas. Semua sudut/hari buah yang sama harus berada pada split yang sama.
Jika identitas tidak dapat dipastikan, kelompokkan secara konservatif; jangan
mengarang ID berbeda. Kemiripan dHash hanya alat bantu, bukan bukti identitas.

Pipeline memeriksa SHA-256, hash piksel, dan dHash 64-bit (jarak <=4), lalu
memisahkan kelompok secara deterministik. Pembagian menargetkan 70/15/15;
jumlah foto dapat berbeda karena ukuran kelompok. Setiap split wajib memuat
semua kelas. Hanya 1–2 buah tidak cukup untuk tiga split independen.

## Pengumpulan berikutnya

Prioritaskan lebih banyak **buah dan sesi pemotretan independen**, bukan banyak
foto hampir sama. Sebagai target perencanaan awal, kumpulkan 30–50 buah yang
beragam dan ratusan foto seimbang, lalu nilai kurva belajar dan error.
Ini bukan ambang yang menjamin akurasi.

Gunakan latar, pencahayaan, kamera, jarak, sudut, bentuk, ukuran, dan varietas
yang bervariasi pada SEMUA kelas. Jangan memotret semua tomat busuk di satu
latar dan semua segar di latar lain. Pertahankan buah utuh terlihat jelas.
Sediakan sesi baru yang tidak dipakai merancang model sebagai uji eksternal.

Model tidak punya kelas non-tomat; gambar benda lain bisa tetap diberi
probabilitas tinggi. Jangan memakai demo sebagai detektor umum.

## Kapan layak dilaporkan sebagai hasil?

Label dikonfirmasi; kelompok independen; seluruh kelas terwakili;
hasil test beserta confusion matrix, macro-F1, jumlah kelompok, dan
contoh kesalahan dilaporkan; perbedaan train/validation diperiksa. Uji brightness
dan blur hanya pemeriksaan awal robustness, bukan sertifikasi.
Kalibrasi hanya menggunakan validation. Run baru mempertahankan softmax mentah
jika validation kurang dari 20 gambar per kelas atau lima kelompok.

Gunakan aplikasi lokal untuk melengkapi `data/annotations.csv`, kemudian jalankan
pipeline. Jangan memasukkan augmentasi ke validation/test.

## Ekspansi dataset 7 Oktober 2026

Dataset lokal diperluas dengan **360 gambar augmentasi (120 per kelas)** di
`data/augmented/own_v3_360/`. Inventaris gabungannya ada di
`data/augmented/own_v3_360/annotations.csv`: **420 gambar**, terdiri dari 60 foto
asli berlabel dan 360 variasi training. Sebanyak 22 foto yang belum disetujui
tetap berada di inventaris asli dan tidak digunakan. Augmentasi tidak menambah
jumlah buah atau sesi independen dan tidak membuktikan peningkatan akurasi.

Kesalahan grup `set01`–`set10` pada 60 anotasi asli diperbaiki mengikuti audit
`data/sessions.csv` (11 sesi); anotasi sebelumnya dicadangkan di
`data/annotation_backups/`. Pipeline umum dan pratinjau aplikasi sekarang
menggabungkan ID buah, sesi pemotretan, dan kemiripan gambar sebelum split.
Jika tabel sesi tersedia, setiap foto yang disetujui wajib memiliki sesi.
Enam foto test terkunci di protokol `own_v2` tetap dipertahankan; gambar yang
berbagi grup dengan test menyebabkan pipeline berhenti, bukan memindahkannya.

| Bagian | Foto asli | Variasi hasil generate | Grup sesi |
|---|---:|---:|---:|
| Training | 48 | 360 | 7 |
| Validation | 6 | 0 | 2 |
| Test terkunci | 6 | 0 | 2 |

Variasi menggunakan flip horizontal, rotasi ringan, translasi, zoom, kontras,
dan pencahayaan dari fungsi augmentasi training yang sama. Warna kelas tidak
diganti dan kerusakan buah tidak direkayasa. Label diwarisi dari foto asal.
Manifest menyimpan SHA-256 gambar, hash piksel, parent, label, grup, sesi,
dan `source=augmented`. Ekspor memeriksa keunikan piksel, menulis ke direktori
sementara, dan menolak menimpa output yang sudah ada.

Untuk membuat ekspor baru yang dapat diulang (gunakan folder output baru):

```bash
python -m src.manifest
python -m src.export_augmentation \
  --dataset data/prepared/7d208f30a6b6e8d7 \
  --output data/augmented/ekspansi_baru --per-class 120 --size 224 --seed 42
```

`manifest.csv` pada folder ekspor berisi 360 variasi; `annotations.csv` berisi
inventaris gabungan. `parent_dataset/` menyimpan split asli yang sudah dibekukan.
Jangan split ulang CSV gabungan. Training bawaan membaca `parent_dataset/`
dan menghasilkan variasi baru secara online setiap epoch; tidak perlu
memasukkan file hasil ekspor lagi karena itu akan menggandakan augmentasi.

```bash
python -m src.train --dataset data/augmented/own_v3_360/parent_dataset \
  --run outputs/experiments/latihan_baru --architecture regularized \
  --epochs 20 --samples-per-class 120
```

Run ini menilai validation untuk memilih bobot, tanpa mengevaluasi test atau
mengganti model demo secara otomatis. Hasil validation hanya berasal dari
enam foto dan belum cukup untuk klaim akurasi di kondisi baru.

### Hasil training lokal

Dua kandidat telah dilatih dengan augmentasi online dan split sesi yang sama.
Model `regularized` (20 epoch, bobot terbaik epoch 15) memperoleh **66,7%
akurasi validasi (4/6)**, macro-F1 **0,656**, dan loss **0,538**. Pembanding
`baseline_augmented` berhenti pada epoch 19 (bobot epoch 9), dengan akurasi dan
macro-F1 yang sama, tetapi loss **0,904**. Konfigurasi pembanding disimpan di
`configs/augmented_baseline.json` dan dapat dipakai dengan `src.train --config`.

Kandidat `regularized` dipilih berdasarkan macro-F1 lalu loss validasi; artefak
ada di `outputs/experiments/own_v3_augmented/regularized/`, dan perbandingan
lengkap di `outputs/experiments/own_v3_augmented/summary.md`. Ini eksperimen
eksploratif, bukan bukti peningkatan akurasi independen: validasi hanya dua sesi
dan juga dipakai untuk early stopping. Test terkunci tidak dievaluasi dan model
demo tidak diganti. Penambahan foto dari buah/sesi baru masih diperlukan.

### Paket dataset tunggal (`data/arsip_dataset/`)

Seluruh 229 gambar kini ada dalam satu paket dengan satu tabel induk,
`labels.csv`, dan satu pola nama (huruf kecil, nomor tiga digit, label di
akhir). Rincian kolom, aturan pemakaian, dan panduan meninjau label ada di
`data/arsip_dataset/README.md`.

| Nama berkas (semua di `images/`) | Jumlah |
|---|---|
| `own_001`–`own_207` | 207 PNG |
| `ref_001`–`ref_022` | 22 JPEG |

Semua 229 foto adalah milik pemilik, diambil sendiri (pernyataan pemilik), berlabel, dan
tercatat `source=own`. Distribusi kelas: segar 91, tidak_segar 69, busuk 69. Foto tidak memiliki
EXIF, jadi asal pemotretan tidak dapat dibuktikan dari metadata. Label `own_061`–`own_207` berasal
dari nama berkas dan belum diperiksa per foto; label 22 JPEG dari inspeksi visual.

`python -m src.manifest` memuat seluruh 229 foto. Split per grup dengan
test terkunci (6 foto): train 193, val 30, test 6.
Eksperimen `own_v1`–`own_v4_ref22` memakai bundle 82 foto yang tersimpan beku di
`outputs/experiments/`. Belum ada pengukuran peningkatan akurasi dari 147 foto tambahan.

Pemeriksaan konsistensi paket:

```bash
python -m scripts.validate_dataset          # nama, hash, split, grup, berkas yatim
python -m unittest tests.test_dataset_package
```

Folder `data/reference_import/` berisi 22 foto unik (dan 4 salinan identik). Semuanya
dipakai untuk diagnostik model `own_v3_augmented/regularized`: 18 prediksi busuk dan 4 tidak segar,
14 ditandai perlu review. Hasil ini bukan akurasi karena label kondisi buah belum dikonfirmasi
pemilik, dan prediksi tidak dijadikan label training (kolom `suggested_label`, `model_prediction`,
`notes` di `labels.csv`). Semua foto impor disimpan dalam satu grup sesi konservatif karena
identitas buah antar tanggal belum pasti.

## Penggabungan foto menurut pernyataan pemilik pada 9 Oktober 2026

Atas arahan pemilik, 22 foto unik di `data/reference_import/` digabung ke dataset
berlabel sebagai **segar** (sesuai saran visual; kondisi tiap foto tidak diperiksa
satu per satu oleh pemilik). Semua foto berada di satu grup/sesi
`R_reference_meja_kayu` karena identitas buah antar tanggal tidak pasti, sehingga
berpindah split bersama-sama. Anotasi sebelumnya dicadangkan di
`data/annotation_backups/e15e301bf6d4a65f.csv`.

Manifest baru: `data/prepared/ff822adef8db3ae5` (82 foto asli). Enam foto test
terkunci tidak berubah dan validation tetap 6 foto; seluruh 22 foto baru masuk
training (segar 38, tidak_segar 16, busuk 16; 8 grup). Karena satu latar dan satu
grup, tambahan ini memperberat kelas segar di training tetapi tidak menambah
jumlah buah/sesi independen. Hasil lama (60 sumber, 48/6/6) belum dilatih ulang
dengan data ini.


## Penambahan 300 foto (25 November 2026)

300 foto dari `100_Tomat_300_Foto` (100 buah × segar/tidak_segar/busuk) ditambahkan sebagai
`own_208`–`own_507`. Satu buah = satu grup (`own:tomat_NNN`), split per buah 70/15/15 (seed 20261125);
test terkunci lama tidak berubah. Status asalnya ada di bagian berikut; klaim awal "data primer" dan
"tidak diedit" sudah dicabut. Studi `foto_lama` kemudian memakai seluruh 300 gambar ini.

## Audit asal dan seleksi (30 November 2026)

Seluruh 509 foto dari tiga sumber diperiksa ulang. Dataset kurasi terbaru ada di
`data/kurasi_rumah/` (rincian di `README.md` dan `seleksi.csv` di folder itu). Bagian ini
menggantikan status dataset pada uraian bertanggal lebih lama.

### Status provenance

| Sumber | Foto | Status | Bukti kamera |
|---|---:|---|---|
| `data/raw/` (`own_208`–`own_507`) | 300 | Sumber historis berdasarkan pernyataan pemilik | tidak ada |
| Dataset_Tomat_200_Revisi_Rumah | 200 | Sumber historis berdasarkan pernyataan pemilik | tidak ada |
| Seri_Tomat_Sintetis | 9 | Seri terpisah, sumber tidak terverifikasi | tidak tersedia |

Original Camera Verified: 0. Bukti akuisisi primer perlu dilengkapi. Riwayat sumber 500 gambar bergantung pada pernyataan pemilik. Sembilan gambar berasal dari seri terpisah. Definisi dan bukti ada di [PROVENANCE.md](PROVENANCE.md). Bundle dari `python -m src.manifest` mencatat
`provenance_status` per foto.

### Sesi kamera K2 (disiapkan 30 November 2026, belum ada foto)

Dataset akhir yang berbukti pemotretan dibangun hanya dari sesi baru ini. Prosedur lengkap:
[PEMOTRETAN.md](PEMOTRETAN.md).

| Lapisan | Lokasi | Status |
|---|---|---|
| Berkas asli iPhone (hanya-baca) dan registri hash | `data/asli_kamera/` | 0 foto |
| Salinan training tanpa EXIF, asal turunan, bundle | `data/dataset_k2/<id>/` | belum dibangun |
| Foto lama per status | `data/kurasi_rumah/status/` | 500 berdasarkan pernyataan pemilik, 9 dari seri terpisah |

```bash
python -m scripts.ingest_kamera impor ~/Pictures/impor_k2/K2-* --pemotret "Nama"
python -m scripts.ingest_kamera status
python -m scripts.ingest_kamera bangun --final     # 45 buah, 15 per kelas, 180 foto
```

Dataset K2 disiapkan untuk studi data primer setelah bukti pemotretan tersedia. Alurnya ada di [EKSPERIMEN.md](EKSPERIMEN.md).

Impor menolak berkas tanpa metadata iPhone, hasil ekspor yang diperkecil, tanggal di luar sesi, foto
lama, foto ganda, dan urutan kondisi yang tidak masuk akal. Metadata adalah bukti pendukung, bukan
jaminan: EXIF dapat diubah, sehingga foto kartu, salinan berkas asli, dan catatan harian tetap diperlukan.

### Set utama saat ini

Set `utama`: **117 foto, 39 per kelas, 39 buah** (tiga kondisi per buah), hanya dari `data/raw/`,
status Sumber historis berdasarkan pernyataan pemilik. Split per buah: train 81, val 18, test 18.
Bundle training: `data/training/utama/bundle` (isi foto dan split sama dengan
`data/prepared/ca0d617efe5a252c`, memakai salinan di lapisan training).
Integritas foto dan catatan: [INTEGRITY.md](INTEGRITY.md); periksa dengan `python -m src.integrity verify`.

```bash
python -m src.train --dataset data/training/utama/bundle --run outputs/experiments/utama
```

Di luar set utama: 44 foto cadangan (layak, ditahan agar seimbang), 61 menunggu konfirmasi pemilik,
78 ditolak (kuning/jingga atau berlekuk dalam). Set `pendamping` (127) dan `sintetis` (9) terpisah.
Kriteria: satu tomat utuh, merah sampai merah-jingga, bulat, lonjong, atau sedikit bergaris, kondisi
terbaca; teras dan kebun diterima. Penilaian oleh satu penilai (asisten AI). Set kurasi 117 gambar ini berbeda dari studi akhir 300 gambar.


## Data eksternal berlisensi (bukan foto sendiri)

Dipakai untuk menguji dan memperkuat model di luar 300 foto sendiri. **Bukan** foto yang diambil tim; jangan disebut sebagai foto sendiri.

| | |
|---|---|
| Nama | Unified Tomato Detection and Ripeness Dataset (Parsa Karkooti, 2026) |
| Sumber | https://huggingface.co/datasets/ParsaVictor/tomato-ripeness-detection, berkas `tomato_ripeness_crops.zip` (427.498.287 byte) |
| Lisensi | CC BY 4.0 (wajib mencantumkan sumber asli dan dataset gabungan ini) |
| Asal | Enam dataset Roboflow Universe, semuanya CC BY 4.0: Tomato Defects (Universitas Hasanuddin), tomato-sxsc7 (Dai Tran Van), tomato_count_project (canberk), tomato-v1 (papapeto), tomato-detection-sorting, tomato-classification |
| Isi | Crop satu tomat per gambar (160 px) dalam kelas `raw`, `half_ripe`, `ripe`, `rotten`; split train/val/test dari penyusun dataset, sudah dibersihkan dari salinan dekat |
| Disimpan di | `data/eksternal/parsavictor_unified/` (ZIP tidak masuk git) |

Unduh ulang:

```bash
mkdir -p data/eksternal/parsavictor_unified
curl -L -o data/eksternal/parsavictor_unified/tomato_ripeness_crops.zip \
  https://huggingface.co/datasets/ParsaVictor/tomato-ripeness-detection/resolve/main/tomato_ripeness_crops.zip
```

**Pemetaan label (asumsi, bukan label kesegaran asli).** `rotten` menjadi `busuk`; `raw`, `half_ripe`, `ripe` menjadi `segar`. Kelas `tidak_segar` tidak punya padanan. Tomat hijau (`raw`) bukan otomatis tidak segar, tetapi label eksternal tidak membedakannya dari kondisi lain.

**Cara pemakaian.** Crop split test dan sebagian val dipakai hanya untuk menilai; 1.010 crop dari split train ikut melatih (lihat "Pemakaian bersama" di bawah). Crop test tidak pernah ikut melatih.

### Khatun dkk. 2023: foto kualitas dan kematangan

| | |
|---|---|
| Nama | Tomato Maturity Detection and Quality Grading Dataset (T. Khatun, A. Razzak, Md. S. Islam, M. S. Uddin), Mendeley Data V1, doi:10.17632/s42kpg8h37.1 |
| Artikel | "An extensive real-world in field tomato image dataset involving maturity classification and recognition of fresh and defect tomatoes", *Data in Brief* 51:109688 (2023) |
| Lisensi | CC BY 4.0 |
| Dibaca dari | Cermin Hugging Face oleh Project-AgML: `Project-AgML/tomato_quality_classification` dan `Project-AgML/tomato_maturity_classification`, konfigurasi `raw` (bukan versi augmentasi) |
| Isi dipakai | Kualitas: 1.986 foto tomat di meja (1.350 `Fresh`, 636 `Rotten`), satu sampai beberapa buah. Kematangan: 1.000 foto tomat di kebun (500 `Immature`, 500 `Mature`) |
| Disimpan di | `data/eksternal/khatun_2023/` (ZIP crop tidak masuk git; `manifest.csv` memuat SHA-256 tiap foto asli) |

```bash
mkdir -p data/eksternal/agml_dl && cd data/eksternal/agml_dl
B=https://huggingface.co/datasets/Project-AgML
curl -L -o kualitas_raw.parquet   $B/tomato_quality_classification/resolve/main/raw/train-00000-of-00001.parquet
curl -L -o kematangan_raw.parquet $B/tomato_maturity_classification/resolve/main/raw/train-00000-of-00001.parquet
curl -L -o deteksi_cc0.parquet    $B/tomato_detection_kaggle/resolve/main/data/train-00000-of-00001.parquet
cd ../../.. && uv run --no-project --with pyarrow==16.1.0 --with pillow --with scipy --with "numpy<2" python -m src.data_khatun
```

`pyarrow` sengaja tidak dipasang di `.venv`: bersama TensorFlow dan pandas, `model.predict` macet. Konversi dijalankan di lingkungan terpisah.

**Pemetaan label sebagai himpunan.** Setelah melihat fotonya, `Rotten` ternyata campuran tomat keriput (lebih dekat ke `tidak_segar`) dan tomat berjamur atau gelap (`busuk`). Karena itu label tidak dipaksa menjadi satu kelas:

| Sumber | Label asli | Himpunan kelas yang sah |
|---|---|---|
| Foto sendiri | segar / tidak_segar / busuk | satu kelas pasti |
| ParsaVictor | raw, half_ripe, ripe | {segar} |
| ParsaVictor | rotten | {busuk} |
| Khatun kualitas | Fresh | {segar} |
| Khatun kualitas | Rotten | {tidak_segar, busuk} |
| Khatun kematangan | Immature, Mature | {segar} (buah sehat; kematangan bukan kesegaran) |

Himpunan dilatih dengan EM (`src/lintas_sumber.py`): bobot gambar dibagi ke tiap kelas yang sah menurut posterior model saat itu. Foto kualitas dipotong otomatis ke area warna tomat (heuristik HSV, bukan detektor; 1.979 dari 1.986 berhasil, sisanya dipakai utuh). ID buah tidak tersedia, sehingga pembagian latih/uji memakai **blok 12 foto berurutan** per label sebagai kelompok (pendekatan; foto buah yang sama bisa saja tersebar di blok berbeda). Uji kepekaan membuang foto uji yang punya kembaran mirip di data latih; akurasi seimbang foto meja tetap 0,95–0,96 (rincian di [PERBANDINGAN_MODEL.md](PERBANDINGAN_MODEL.md#batas-klaim)).

### Tomato Detection (Kaggle, CC0): hanya untuk menguji peta fokus

| | |
|---|---|
| Nama | Tomato Detection, diunggah di Kaggle oleh andrewmvd; foto rumah kaca dari studi Wang dkk., "SWMD-YOLO", *Agronomy* 15:1593 (2025) |
| Dibaca dari | `Project-AgML/tomato_detection_kaggle` (Hugging Face), lisensi CC0 1.0 |
| Isi | 895 foto (500×400 atau 400×500 px), 4.930 kotak pembatas tomat, buah matang dan mentah dengan daun sebagai latar rumit |
| Dipakai untuk | `src/peta_fokus.py`: apakah bagian foto yang paling memengaruhi dugaan jatuh di dalam tomat. **Tidak** dipakai melatih; tidak ada label kesegaran |

### Pemakaian bersama dan batasnya

- Varian dan kriteria pemenang ditulis di docstring `src/lintas_sumber.py` sebelum dijalankan. Pemenang: foto sendiri + ParsaVictor + Khatun kualitas + Khatun kematangan, bobot 0,3 per gambar eksternal (3.104 gambar).
- 30% blok Khatun dan crop test ParsaVictor tidak pernah ikut melatih, termasuk model akhir. Varian yang tidak memuat suatu sumber menilai sumber itu sebagai domain baru.
- Hasil: model dari 300 foto sendiri sudah cukup baik pada foto meja pihak lain (akurasi seimbang 0,87) tetapi menuduh 52% tomat kebun sehat sebagai rusak. Crop "rotten" Roboflow hampir tidak dikenali tanpa contohnya (0,58 saat sumbernya baru). Angka rinci: tab "Perbandingan model" di situs dan `outputs/experiments/perbandingan_model/lintas_sumber.json`.
- Tidak satu pun dataset ini berasal dari Kaggle secara langsung: Kaggle tidak bisa diunduh tanpa kredensial. Dataset deteksi aslinya di Kaggle; dibaca dari cerminan Hugging Face.
