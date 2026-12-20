# Perbandingan model

Ringkasan singkat. Angka lengkap: `outputs/experiments/perbandingan_model/perbandingan_model.json` (lokal) dan tabel di [README](../README.md#hasil). Kode: `src/perbandingan_model.py`, `src/gabung_eksternal.py` (percobaan awal), `src/lintas_sumber.py`, `src/peta_fokus.py`, `src/model_terbaik.py`, `src/uji_eksternal.py`.

## Pertanyaan dan desain

Keluarga model mana yang paling baik menilai kesegaran tomat dari **300 foto (100 buah × 3 kondisi)**?

- **Semua 300 foto dipakai.** 45 foto "uji terkunci" lama sudah pernah dinilai, jadi tidak ada holdout yang bersih. Skor semuanya dari validasi silang per buah: 5 lipatan × 3 pengacakan, satu buah selalu satu fold.
- **Hiperparameter tetap**, ditulis di kode sebelum dijalankan, tanpa tuning pada CV.
- **Aturan pilih**: macro-F1 rerata tertinggi; bila selisih ke yang lain kurang dari satu simpangan baku antar fold, pilih log loss lebih rendah, lalu parameter lebih sedikit.
- Model: klasik (regresi logistik, SVM RBF, kNN, Naive Bayes, LDA, Random Forest, Extra Trees, Gradient Boosting pada fitur warna dan tepi), CNN dari nol (3 konfigurasi lama), transfer learning (MobileNetV2, EfficientNetB0, ResNet50, DenseNet121, ConvNeXt-Tiny, semuanya beku, dengan kepala regresi logistik atau SVM RBF), dan dua acuan (tebak kelas terbanyak, model yang hanya melihat tepi gambar).

## Temuan

1. **Transfer learning beku unggul**: macro-F1 0,75 sampai 0,79 dengan regresi logistik. Lima model teratas berselisih kurang dari satu simpangan baku, jadi urutannya bukan bukti peringkat. MobileNetV2 dipilih untuk demo karena log loss terendah dan paling ringan dijalankan di browser.
2. **CNN dari nol sangat peka terhadap momentum BatchNorm**: dengan momentum bawaan Keras 0,99 dan tanpa augmentasi 0,21 (di bawah tebakan acak 0,33); ablasi tanpa augmentasi dengan momentum 0,9 sudah 0,70; ditambah augmentasi 0,74 (+0,04, di bawah satu simpangan baku 0,06); varian teregularisasi 0,38. Dengan ~15 batch per epoch, rata-rata BatchNorm 0,99 tertinggal dari bobot sehingga validasi menebak satu kelas. Ablasi `baseline_bn09` disimpan di `ablasi` pada `perbandingan_model.json`, di luar tabel 21 model. CNN hanya dinilai satu pengacakan (lambat dilatih), model lain tiga.
3. **Model klasik paling tinggi 0,47.** Acuan "hanya melihat latar" 0,35, mendekati tebakan acak, jadi latar tidak membocorkan kelas pada fold ini.
4. **Generalisasi ke sumber lain bergantung sumbernya.** Model yang hanya memakai 300 foto sendiri: pada foto meja pihak lain (Khatun dkk., 648 foto uji) akurasi seimbang segar vs bukan-segar 0,87 (AUROC 0,94); pada tomat kebun sehat hanya 48% tidak dituduh rusak; pada 1.248 crop Roboflow, hanya 25% `rotten` dikenali (akurasi seimbang 0,61).
5. **Label dari sumber lain dilatih sebagai himpunan.** “Rotten” di dataset Khatun campuran keriput dan berjamur, jadi dipetakan ke {tidak_segar, busuk} dan dilatih dengan EM (`PartialHead`). Gabungan semua sumber (bobot 0,3 per gambar eksternal, 3.104 gambar) menang menurut aturan yang ditulis sebelum dijalankan: skor uji 0,950 (rerata akurasi seimbang Roboflow 0,89, akurasi seimbang foto meja 0,96, tomat kebun sehat 100%), dengan CV foto sendiri 0,762 vs 0,779 (turun 0,017, di bawah satu SD fold 0,054, jadi lolos syarat tetapi tidak gratis).
6. **Domain benar-benar baru.** Resep pemenang dilatih tanpa satu sumber: Roboflow 0,58 (AUROC 0,74), foto meja 0,88, tomat kebun sehat 95,5%. Crop “rotten” Roboflow hampir tidak dikenali tanpa contohnya sendiri.
7. **Peta fokus (occlusion 5×5)** dinilai dengan pointing game pada 895 foto rumah kaca CC0 (4.930 kotak): sel terpenting jatuh di dalam tomat pada 16% foto (selang 95% 14–19%) vs tebakan acak 11%. Tipis di atas acak; peta ini alat telaah, bukan bukti model memahami tomat.
8. **Kalibrasi dan “perlu tinjauan”** dari prediksi out-of-fold foto sendiri: suhu 1,50; ambang 0,727 menerima 58% foto dengan akurasi 90% pada foto yang diterima (CV foto sendiri). Indeks kesegaran = 100 × (P segar + ½ P tidak segar), turunan probabilitas.

## Batas klaim

- Asal 300 foto belum terverifikasi (`research_data=false`); skor adalah bukti eksperimen historis.
- Kemiripan piksel dalam satu grup tinggi (median 79,6%): model kuat bisa menangkap jejak pengolahan gambar, bukan pembusukan.
- Hanya 100 buah. Selisih antar model yang kurang dari satu simpangan baku bukan bukti peringkat. Dengan 20+ model, pemenang cenderung terlihat sedikit terlalu bagus.
- `tidak_segar` hanya punya contoh pasti dari foto sendiri; di sumber lain ia hanya salah satu isi himpunan {tidak_segar, busuk}. Pemetaan label eksternal adalah asumsi.
- Blok 12 foto berurutan dipakai sebagai kelompok di dataset Khatun (ID buah tidak ada); foto buah yang sama bisa jatuh di blok berbeda. Uji kepekaan (`python -m src.lintas_sumber kembaran`): foto uji yang punya kembaran di data latih (kosinus fitur MobileNetV2 ≥ 0,95 / 0,90 / 0,85) dibuang, akurasi seimbang foto meja 0,958 / 0,948 / 0,953 (semua 648 foto: 0,957; sisa 609 / 343 / 103 foto), tomat kebun sehat tetap 100%. Optimisme dari pembagian blok tampak kecil.
- Pemotongan otomatis ke area warna tomat adalah heuristik HSV (1.979 dari 1.986 berhasil); foto yang gagal dipakai utuh.
- Angka “model dipakai” berasal dari sumber yang sudah dikenal; hanya baris “sumber baru” yang menilai domain baru.
- SVM memakai softmax skor keputusan, bukan kalibrasi Platt bawaan sklearn (probabilitasnya terbalik pada data sekecil ini); log loss SVM tidak terkalibrasi.
- Model demo `production_ready: false`.

## Mengulang

```bash
python -m src.perbandingan_model fitur
python -m src.perbandingan_model cnn --ulang 1     # ~2 jam di CPU
python -m src.perbandingan_model hitung
python -m src.gabung_eksternal                     # percobaan awal, butuh data/eksternal (lihat DATASET.md)
uv run --no-project --with pyarrow==16.1.0 --with pillow --with scipy --with "numpy<2" python -m src.data_khatun
python -m src.lintas_sumber fitur && python -m src.lintas_sumber hitung
python -m src.model_terbaik && python -m src.uji_eksternal && python -m src.peta_fokus
node tests/js_parity.mjs --write-info
```

Bila `urllib` gagal memverifikasi SSL saat mengunduh bobot ImageNet di macOS, setel `SSL_CERT_FILE=$(python -c "import certifi;print(certifi.where())")`.
