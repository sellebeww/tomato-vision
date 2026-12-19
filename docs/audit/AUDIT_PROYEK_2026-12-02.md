# Audit proyek Tomato Vision

2 Desember 2026, Asia/Jakarta

**Kesiapan.** Aplikasi dan model dapat dijalankan untuk demonstrasi dan peninjauan eksperimen historis. Paket pengumpulan belum memenuhi syarat dokumentasi data primer iPhone. Registri proyek tidak berisi foto asli kamera yang dapat diverifikasi. Setiap materi yang masih memperlihatkan gambar eksperimen mencantumkan status eksperimen historis atau menunjuk ke penjelasan sumber paket.

## Cakupan

Inventaris awal mencatat **1.545 berkas** di root dan subfolder, termasuk berkas lokal yang diabaikan Git. Pemeriksaan mencakup **2.309 kemunculan gambar** lepas, di dalam arsip ZIP dan paket Office, serta keluaran PNG notebook. Terdapat **612 hash gambar unik**. Jumlah ini juga mencakup salinan, grafik, logo, tangkapan layar, dan turunan terkompresi. Gambar dalam halaman PDF ditelaah dari render halaman dan berkas sumbernya. Media dengan hash yang tidak cocok ke registri ditelusuri dari konteks dan metadata, sejauh bukti memungkinkan.

| Jalur | Pemeriksaan |
|---|---|
| Root, `.github/`, `configs/` | README, persyaratan runtime, ignore, konfigurasi training, dan alur CI |
| `src/`, `scripts/`, `web/`, `site/`, `tests/`, `notebooks/` | Entrypoint, validasi sumber, pembagian data, training, prediksi, label UI, ekspor dan dokumentasi. Inventaris juga mencakup salinan kode per run |
| `data/raw/`, `data/sumber/`, `data/kurasi_rumah/`, `data/provenance/` | Foto, ZIP sumber, daftar status, hash, dan bukti kamera |
| `data/arsip_dataset/`, `data/prepared/`, `data/training/`, CSV di `data/` | Manifest arsip, anotasi, ID sesi, status dan split. Foto arsip lama yang hilang dicatat |
| `models/`, `outputs/experiments/`, `outputs/web_tomat_primer_v1/` | Metadata model, kandidat dan pemilihan, prediksi, hasil test, CV, kurva dan pembanding. Pemeriksaan ulang skor memakai prediksi yang sudah tersimpan |
| `outputs/assignment_audit/`, `outputs/browser/`, `outputs/pengumpulan/` | Catatan tugas, artefak demo, EDA, tabel, gambar, laporan dan salinan paket |
| `docs/`, `docs/pemotretan/`, `docs/audit/`, `tugas/`, `integrity/` | Dokumen, poster, screenshot, catatan pemotretan, template, metadata, dan segel |
| `submission/` hingga `poster_sumber/` | PDF laporan 9 halaman, PPTX dan PDF 19 slide, notebook, dua ZIP, PNG/PDF poster satu halaman, HTML dan aset poster |

Daftar nama berkas dan inventaris SHA-256 gambar awal pernah disimpan lokal di `outputs/cadangan/audit_2026-12-02/` (`inventaris_berkas_awal.csv`, `inventaris_gambar_awal.csv`); folder cadangan itu dihapus pada 19 Desember 2026 atas permintaan pemilik. `.git/`, dependensi `.venv/`, serta cache interpreter atau renderer dikecualikan dari audit konten proyek. Riwayat Git digunakan untuk memeriksa deklarasi lama dan memulihkan pemetaan seperti nama sumber galeri. `assets/`, `images/`, `reports/` dan `results/` tidak ada sebagai folder tingkat root. Aset, gambar, laporan, dan hasil di lokasi aktualnya masuk inventaris.

## Sumber data dan status bukti

| Dataset atau aset | Status |
|---|---|
| 300 JPEG `data/raw/` | Menurut pemilik, foto sumber diambil dengan iPhone. Arsip kamera, EXIF, dan rincian riwayat gambar belum tersedia. Semua 300 cocok dengan hash studi dan paket |
| ZIP revisi 200 gambar | Asal bergantung pada pernyataan pemilik. Catatan lama menyebut sebagian berasal dari teman, tanpa pemetaan per gambar. Kepemilikan dan perangkat belum terverifikasi |
| ZIP seri sintetis 9 gambar | Asal tidak terverifikasi. Tersimpan terpisah dari studi 300 gambar |
| Arsip historis 229 foto awal | Hanya catatan dan hash lama tersedia. Berkas sumber tidak ditemukan. Asal tercatat menurut pernyataan pemilik. Riwayat pengolahan belum diketahui |
| Demo publik `own_v4_ref22` | Model historis berbasis 82 gambar dan 12 sesi tercatat. Berkas sumber 82 gambar itu tidak tersedia. Enam thumbnail yang dulu diterbitkan dipindahkan ke arsip lokal bersama pemetaan nama sumber |
| Kurasi `utama` | Subset 117 dari 300 gambar olahan, 39 per kelas. Split 81 latih, 18 validasi, 18 uji. Dataset tersendiri dari studi pengumpulan 300 |
| K2 | Belum ada arsip `data/asli_kamera/`, registri, bundle final, atau foto kartu pemotretan. Baris pada catatan pemotretan adalah rencana akuisisi |
| Logo, ikon, grafik, screenshot | Aset antarmuka dan keluaran analisis. Screenshot yang menampilkan contoh historis telah dipindahkan dari dokumentasi publik atau disimpan sebagai hasil tes lokal |

**Data primer** di proyek ini adalah foto asli iPhone dan pengamatan kondisi yang benar-benar dikumpulkan langsung oleh tim. Catatan pengamatan dan pernyataan pemilik memiliki fungsi berbeda. Label dari nama berkas atau penilaian visual belakangan, salinan tanpa EXIF, turunan gambar, augmentasi, dan hasil evaluasi harus mencatat sumber serta prosesnya. Registri 509 gambar menyatakan **500 gambar historis berdasarkan deklarasi pemilik**, **9 gambar dari seri terpisah**, dan **0 foto kamera terverifikasi**. Hash membuktikan kecocokan berkas dengan catatan. Bukti yang tersedia belum menetapkan siapa yang memotret atau riwayat gambar sebelum diterima.

Foto stok atau sumber pihak lain tidak ditemukan dengan bukti yang cukup untuk menetapkan identitas per gambar. Penemuan ini tidak menetapkan seluruh gambar sebagai karya tim. Batas utama mencakup asal 200 gambar, 229 arsip absen, riwayat gambar sebelum diterima, dan kondisi fisik buah sebelum atau sesudah pengolahan. Lihat [catatan sumber dan riwayat deklarasi](../PROVENANCE.md).

## Konsistensi eksperimen dan visualisasi

- Studi pengumpulan `foto_lama` memuat 300 gambar dalam 100 grup, tiga label per grup, dan 255 development serta 45 uji. Seluruh hash dicocokkan ke gambar sumber. Tidak ada grup tercatat yang melintasi peran atau fold. Label dan ID grup belum diuji terhadap bukti buah fisik.
- Seluruh 45 gambar uji juga terdapat dalam `predictions_test.csv` dua kandidat studi `tomat_primer_v1`. Protokol membekukan set untuk studi akhir, tetapi penggunaan ulang membatasi independensi eksternal. Bukti ada pada `outputs/experiments/foto_lama/frame.csv` dan `outputs/experiments/tomat_primer_v1/{baseline,regularized_lr001}/predictions_test.csv`.
- Perhitungan ulang prediksi tersimpan pada seed 42, 43, dan 44 memberikan akurasi rerata **65,93%** dan macro-F1 **0,65474**. Confusion matrix gabungan berisi 89 benar dari 135 prediksi dengan urutan kelas segar, tidak segar, busuk. **31/45** adalah hasil setelah probabilitas tiga seed dirata-ratakan per gambar. Laporan, slide, dan poster mempertahankan angka sumber dan unit yang dilaporkan.
- Ringkasan CV baseline 33,2%, baseline + augmentasi 66,8%, dan regularized 38,2% sesuai `cv_summary.json` dan `ablation_table.md`. Bukti terbatas pada konfigurasi yang diuji. `site/` memakai studi berbeda dengan validation 6 gambar dan belum menilai test historis tersebut. Salinan demo `tomat_primer_v1` memakai 300 gambar dan sebelumnya masih menampilkan catatan kelas/sesi milik demo 82 gambar serta menyatakan test belum dinilai. Tampilan lokalnya diperbaiki berdasarkan split dan evaluasi tersimpan.
- Kemiripan piksel median 79,6% dalam grup dan 1,7% pada pembanding antargrup berurutan mengikuti perhitungan yang dipakai laporan. Pola tersebut menimbulkan risiko model menangkap jejak pengolahan. Kemampuan mendeteksi pembusukan alami masih perlu diuji dengan foto kamera yang terverifikasi.
- Studi dan dokumentasi membedakan literatur tentang kematangan dan kebocoran data dari hasil eksperimen proyek. Karya Khan membahas kematangan dengan convolutional transformer. Ramos dan rekan membahas kebocoran pada dataset visual. [Khan dkk.](https://arxiv.org/abs/2307.01530) [Ramos dkk.](https://arxiv.org/abs/2508.17416)

## Perubahan

- **Dokumentasi.** README, dataset card, laporan Markdown historis, panduan demo, provenance, catatan kurasi dan audit tugas kini membedakan studi 300, subset 117, demo 82, dan rencana K2. Aset lama dan keterangan asalnya disimpan di arsip lokal yang diabaikan Git.
- **Aplikasi dan ekspor.** UI lokal menampilkan status sumber setiap gambar secara terpisah dari persetujuan label. Galeri publik lokal dinonaktifkan dan enam thumbnail dipindahkan. Ekspor web secara default tidak mengikutkan contoh. Opsi galeri menolak studi lama tanpa arsip kamera dan turunan terverifikasi. Impor biasa masih menyimpan byte unggahan untuk pelabelan dan workflow K2 tetap menangani verifikasi kamera.
- **Pengumpulan.** Poster mengganti montase dengan penanda dokumentasi primer yang masih perlu dilengkapi. Laporan memberi keterangan sumber historis pada contoh. Presentasi memberi penanda di sampul, halaman pengumpulan, dan halaman hasil uji. Notebook serta ZIP dataset membawa penjelasan yang sama. ZIP presentasi dibangun ulang dengan README status. Berkas di dalamnya dicocokkan byte-per-byte dengan pasangan lepas di `submission/`. Paket historis ditandai `research_data=false` pada keluaran penyusun. Skor, label, bobot dan berkas sumber tetap mengikuti artefak eksperimen.
- **Tes.** Smoke test berhenti bergantung pada nama foto Oktober yang sudah absen. Data dipilih dari inventaris saat ini. CLI studi menolak `--foto-lama` atau `--latihan` tanpa bundle agar permintaan itu tidak jatuh ke workflow historis yang berbeda.

## Yang masih diperlukan untuk kesiapan data primer

Gunakan [alur pemotretan K2](../PEMOTRETAN.md) untuk memasukkan berkas iPhone yang belum diolah, mencatat pemotret, ID buah, kondisi, sesi, dan hash sumber. Hubungkan setiap turunan latihan atau publikasi ke foto induknya. Siapkan set uji terpisah berisi buah dan sesi baru, lalu jalankan ulang evaluasi sebelum mengganti hasil historis di paket. Tanpa berkas tersebut, foto ilustrasi hasil olahan masih dapat ditinjau sebagai bukti eksperimen historis dengan status yang tercantum pada paket.

## Validasi

- SHA-256 sumber, turunan, catatan dan segel diverifikasi melalui `src.provenance` dan `src.integrity`. Segel lokal belum ditandatangani.
- Rangkaian `unittest` menjalankan 107 tes dengan 106 lulus dan satu dilewati karena foto arsip paket lama absen. Foto galeri lama dipakai dari arsip hanya sebagai input pengujian paritas. Pemeriksaan inferensi mendalam, sinkronisasi README, paritas JavaScript pada kedua bundle, serta smoke test browser publik, API lokal dan browser lokal lulus. Delapan bundle lokal yang tersedia lolos pemeriksaan hash dan split.
- Dataset ZIP memuat 300 gambar yang sesuai dengan CSV dan studi. CRC ZIP valid. Notebook penelitian lolos validasi struktur dan output tersimpan. Tidak dilakukan training ulang pada data uji historis, dan notebook demo belum diuji di runtime Colab.
- PDF poster, laporan, dan presentasi dirender dan diperiksa secara visual. Berkas Word dan PowerPoint diekspor lokal. Demo dan paket yang diperiksa adalah salinan workspace.
