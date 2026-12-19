# Khatun dkk. 2023 (crop + manifest)

Isi: `manifest.csv` (berkas, bagian, label asli, kelompok blok, SHA-256 foto asli, ukuran asli, kotak potong) dan, tidak masuk git, `khatun_crops.zip`.

Sumber asli: Khatun, T., Razzak, A., Islam, Md. S., Uddin, M. S. (2023). *Tomato Maturity Detection and Quality Grading Dataset*, Mendeley Data V1, doi:10.17632/s42kpg8h37.1.
Artikel: "An extensive real-world in field tomato image dataset involving maturity classification and recognition of fresh and defect tomatoes", *Data in Brief* 51:109688.
Lisensi: CC BY 4.0. Dibaca dari cermin Hugging Face Project-AgML (`tomato_quality_classification`, `tomato_maturity_classification`, konfigurasi `raw`).

Ini BUKAN foto yang diambil tim. Foto kualitas dipotong otomatis ke area warna tomat dan diperkecil (maks. 384 px); lihat `src/data_khatun.py` dan docs/DATASET.md.
