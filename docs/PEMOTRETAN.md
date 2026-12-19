# Panduan sesi pemotretan K2 (iPhone)

Sesi baru, buah baru, tanggal sebenarnya. Foto K2 tidak menggantikan atau mengaku sebagai foto lama.

## 1. Sampel

Satu ID (`K2-001` dan seterusnya) untuk satu buah. Pilih salah satu cara:

- **Cepat, satu hari (target proyek):** beli buah yang kondisinya sudah berbeda, minimal 15 buah per kondisi:
  **45 buah, 180 foto** (45 kartu dan 135 foto untuk model). Tiap buah mendapat ID sendiri dan satu kondisi. Potret ketiga kondisi pada sesi
  yang sama, selang-seling, dengan latar, cahaya, dan jarak yang sama. Bila tiap kondisi punya latar
  atau hari sendiri, model bisa belajar latar, bukan kondisi.
- **Bertahap:** buah yang sama diikuti dari segar sampai busuk dengan ID yang sama.

Dataset final mensyaratkan 45 buah, 15 per kondisi, dan 180 foto. Draf untuk memeriksa alur baru bisa dibangun bila train,
val, dan test masing-masing mendapat ketiga kondisi: pada cara cepat sekitar 20 buah seimbang, pada cara
bertahap minimal 3 buah. Merah sampai merah-jingga; bulat, lonjong, atau sedikit bergaris. Satu wadah berlabel ID
per buah. Jangan menempel stiker pada buah.

## 2. Kondisi

Periksa tiap hari dan potret saat kondisinya teramati, bukan menurut jumlah hari. Jangan menekan,
melukai, membasahi, atau mengubah gambar untuk memunculkan suatu kondisi.

| Folder | Yang terlihat |
|---|---|
| `segar` | kulit relatif kencang, utuh, tanpa pembusukan |
| `tidak_segar` | keriput atau layu jelas pada badan buah (bukan hanya dekat tangkai), tanpa pembusukan |
| `busuk` | lesi pembusukan atau jamur yang jelas |

Ragu antara dua kelas: tunggu sehari. Label ditentukan sekali, saat impor.

## 3. Empat foto per buah per kondisi, urut

| Urutan | Sudut | Cara |
|---|---|---|
| 1 | `kartu` | tomat dan kertas tulisan tangan: ID, kondisi, tanggal (bukti, tidak ikut training) |
| 2 | `A_samping` | sekitar 30 derajat dari meja, tangkai terlihat |
| 3 | `B_atas` | tegak lurus dari atas |
| 4 | `C_putar` | buah diputar 180 derajat atau menghadap bagian yang berubah |

Sudut diberikan berdasarkan urutan waktu potret. Foto buram: potret ulang urutan dari foto itu sampai
selesai, dan masukkan hanya empat foto yang benar ke folder impor.

Cahaya jendela tidak langsung atau satu lampu yang sama, tanpa flash. Satu tomat utuh mengisi sekitar
40-70% sisi pendek bingkai. Latar polos, tidak merah. Setiap latar harus muncul di ketiga kelas.

## 4. Pengaturan iPhone

- Format: High Efficiency (HEIC) atau Most Compatible (JPEG), keduanya diterima. Resolusi bawaan.
- Tanpa filter, tanpa mode Potret, Photographic Styles standar, Live Photo dimatikan.
- Jangan crop atau edit. Simpan atau transfer berkas asli kamera secara langsung agar metadata ikut tersalin.
- Tanggal dan waktu iPhone otomatis.
- Lokasi: bila aktif, GPS tersimpan di berkas asli (registri hanya mencatat ada atau tidak). Salinan
  training tidak membawa EXIF.

## 5. Pindahkan ke Mac

Pakai kabel dengan **Image Capture**, atau AirDrop dengan **Options > All Photos Data**. Dari aplikasi
Foto di Mac, pakai **File > Export > Export Unmodified Original**.

Susun satu folder per buah per kondisi, masing-masing berisi tepat empat foto:

```
~/Pictures/impor_k2/K2-001_segar/IMG_0001.HEIC ... IMG_0004.HEIC
~/Pictures/impor_k2/K2-002_segar/...
```

## 6. Impor, periksa, bangun

Jalankan dari root proyek dengan lingkungan Python proyek.

```bash
python -m scripts.ingest_kamera impor ~/Pictures/impor_k2/K2-* --pemotret "Nama Pemotret"
python -m scripts.ingest_kamera status          # kemajuan dan peringatan bias pemotretan
python -m scripts.ingest_kamera periksa
python -m scripts.ingest_kamera bangun --final   # sekali, sesudah semua buah masuk
python -m src.integrity manifest --alasan "impor sesi kamera <tanggal>"
```

Baris terakhir menyegel foto baru ([INTEGRITY.md](INTEGRITY.md)); tandatangani sesudahnya.

- `impor` memeriksa semua folder lebih dulu. Satu masalah membatalkan semuanya tanpa menyalin apa pun.
  Aman dijalankan ulang untuk folder yang sudah tercatat. Pemotret berbeda: jalankan terpisah.
- `periksa` menghitung ulang SHA-256 seluruh arsip.
- `status` menandai perangkat, tanggal, atau latar yang hanya muncul pada satu kondisi, serta pemotretan per blok
  kondisi. Perbaiki selagi buah masih ada. Latar dibaca dari `catatan_pemotretan.csv`.
- `bangun` memakai semua buah tercatat (tiga foto per buah per kondisi) dan membagi train/val/test per buah.
  Tanpa `--final` hasilnya draf.

| Ditolak bila | Arti |
|---|---|
| tanpa metadata perangkat iPhone | EXIF tidak menyebut Apple iPhone |
| gambar tidak terbaca | berkas rusak atau salinan terputus |
| tag Software bukan versi iOS | berkas pernah disimpan oleh aplikasi lain |
| dimensi di bawah 2000 px | diperkecil, tangkapan layar, atau hasil ekspor |
| tanpa DateTimeOriginal, atau di luar rentang | bukan foto sesi ini |
| sama dengan foto lama | berkas dari 509 foto sebelumnya |
| waktu tidak berurutan | segar harus lebih dulu daripada tidak_segar, lalu busuk |
| sudah ada atau sudah tercatat | foto dipakai dua kali atau dilabeli ulang |

Bila ditolak, perbaiki sumbernya. Jangan mengubah EXIF atau jam perangkat.

## 7. Hasil

| Lokasi | Isi | Boleh diubah |
|---|---|---|
| `data/asli_kamera/<ID>/<kondisi>/` | berkas asli dari iPhone | tidak (hanya-baca) |
| `data/asli_kamera/registri.csv` | ID, label, sudut, hash, perangkat, waktu, zona, ukuran, pemotret | hanya oleh `impor` |
| `data/dataset_k2/<id>/images/` | salinan training JPEG 1120 px tanpa EXIF | bisa dibangun ulang |
| `data/dataset_k2/<id>/asal_turunan.csv` | tiap salinan ke hash berkas aslinya | tidak |
| `data/dataset_k2/<id>/bundle/` | manifest dan split untuk training | tidak |
| `docs/pemotretan/catatan_pemotretan.csv` | latar dan pengamatan, diisi tangan | ya |
| `data/dataset_k2/final.json` | dataset final dan hash test yang dibekukan | tidak |

Ketiga folder data tidak masuk git.

Split draf dihitung ulang setiap sampel bertambah. Dataset final dan test-nya dibekukan satu kali; langkah
sesudahnya ada di [EKSPERIMEN.md](EKSPERIMEN.md).

## 8. Bukti untuk diperiksa dosen

Foto yang lolos impor berstatus `original_camera_verified` ([PROVENANCE.md](PROVENANCE.md)); foto lain
tidak dapat dinaikkan ke status itu dengan mengubah catatan.

Metadata mendukung klaim asal, tetapi EXIF bisa diubah, jadi bukan bukti tunggal. Perkuat dengan:

1. Foto `kartu` pada setiap buah dan kondisi.
2. Pada hari yang sama, unggah berkas asli dan `registri.csv` ke Google Drive (waktu unggah dicatat
   layanan, di luar kendali berkas). Jangan memakai opsi yang mengompres foto.
3. Biarkan foto asli di aplikasi Foto iPhone sampai penilaian selesai.
4. Isi catatan harian. Catat siapa pemotretnya, termasuk teman.

## Keamanan

Pisahkan buah berjamur dalam wadah tertutup. Jangan dimakan atau dicium, cuci tangan sesudah
memegang, dan buang dalam kantong tertutup.
