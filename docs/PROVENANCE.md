# Provenance dataset tomat (30 November 2026)

Dokumen ini memisahkan **deklarasi pemilik** dari **bukti teknis**. Status per foto ada di
`data/kurasi_rumah/seleksi.csv`; konsistensinya diperiksa dengan `python -m src.provenance`.

## Status

| Kode (`status_provenance`) | Nama | Syarat |
|---|---|---|
| `original_camera_verified` | Original Camera Verified | berkas asli kamera tersimpan, lolos pemeriksaan metadata iPhone saat impor, hash tercatat. EXIF dapat diubah, jadi ini bukan verifikasi kriptografis |
| `owner_attested_personal` | Owner-Attested Personal Photo | pemilik menyatakan foto sendiri; tidak ada bukti kamera; tidak dinyatakan diolah AI |
| `personal_ai_processed_owner_attested` | Personal Photo, AI-Processed (Owner-Attested) | pemilik menyatakan foto sendiri yang kemudian diolah AI; tidak ada bukti kamera |
| `ai_generated` | AI-Generated | dinyatakan sintetis |
| `unknown_unverified` | Unknown / Unverified | tidak ada deklarasi maupun bukti; bawaan untuk foto yang belum dicatat |

Kenaikan ke `original_camera_verified` hanya lewat impor berkas asli (`docs/PEMOTRETAN.md`).

## Status saat ini

| Sumber | Foto | Status | Dasar |
|---|---:|---|---|
| `data/raw/` (`own_208`-`own_507`) | 300 | Personal Photo, AI-Processed (Owner-Attested) | deklarasi 30 Nov |
| Dataset_Tomat_200_Revisi_Rumah | 200 | Personal Photo, AI-Processed (Owner-Attested) | deklarasi 30 Nov; lihat catatan foto teman |
| Seri_Tomat_Sintetis | 9 | AI-Generated | nama arsip |

Original Camera Verified: **0**.

Set eksperimen: `utama` 117 (39 per kelas, dari `data/raw/`), `pendamping` 127 (Dataset 200), `sintetis` 9.
Sisanya cadangan, menunggu konfirmasi, atau ditolak karena kriteria visual.

Di luar 509 foto: 229 foto lama (`own_001`-`own_207`, `ref_001`-`ref_022`) dicatat
`owner_attested_personal` di `data/arsip_dataset/labels.csv` berdasarkan pernyataan 14 Oktober.
Berkasnya tidak ada di komputer ini, tidak diaudit, dan belum ditanyakan apakah pernah diolah AI.

## Deklarasi pemilik

Disampaikan 30 November 2026 pukul 11:00 dalam percakapan kerja proyek (kutipan apa adanya):

> "Saya menyatakan bahwa foto-foto tomat tersebut awalnya saya ambil sendiri menggunakan kamera
> iPhone. Setelah itu, foto dimasukkan ke ChatGPT untuk proses polishing atau pengolahan. Namun,
> percakapan beserta gambar yang diunggah sudah dihapus dan berkas asli kamera tidak lagi tersedia."

Penerapan oleh pencatat (koreksi bila salah): deklarasi dikenakan pada 300 foto `data/raw/` dan
Dataset 200, tidak pada Seri sintetis.

Nama dan tanda tangan pemilik: ______________________  Tanggal: ________  (belum ditandatangani)

### Riwayat keterangan

| Waktu | Isi (ringkasan) |
|---|---|
| 25 Nov 13:00 | 300 foto: dokumentasi asli yang diambil sendiri, agar dipertahankan tanpa manipulasi |
| 25 Nov 15:42 | Dataset 200: sebagian foto dari teman; juga disebut foto sendiri |
| 30 Nov 10:10 | foto yang didokumentasikan adalah hasil pemotretan sendiri, bukan buatan AI |
| 30 Nov 10:17 | 300 foto: semua dipotret sendiri; Dataset 200: foto sendiri diolah ChatGPT |
| 30 Nov 11:00 | deklarasi di atas: dipotret dengan iPhone lalu dipoles di ChatGPT |
| 30 Nov malam | menegaskan foto dipotret sendiri dengan HP; memutuskan memakai foto lama untuk pengumpulan dengan status AI-Processed dan satu keterangan di AI Tools |

Keterangan 25 November dan 30 November pukul 10:10 tidak menyebut pengolahan AI untuk 300 foto.
Status memakai keterangan terakhir. Kutipan lengkap: `data/provenance/keterangan_pemilik.csv`.

## Bukti teknis yang tersisa

| Bukti | Yang ditunjukkan | Yang tidak ditunjukkan |
|---|---|---|
| Riwayat unduhan Chrome | `100_Tomat_300_Foto.zip` (62.443.823 byte) diunduh 25 Nov 12:25 dari percakapan ChatGPT 6b0662da; ZIP Dataset 200 (15:09 versi awal, 15:33 revisi) dan Seri (18:57) dari 6b067afa; ZIP revisi dan Seri diunduh lagi 30 Nov 09:58 | isi percakapan, unggahan, cara gambar dibuat |
| Atribut karantina macOS | ke-300 berkas `data/raw/` membawa id unduhan yang sama dengan ZIP 300 foto; diekstrak atau disalin 25 Nov 13:07 | waktu pemotretan |
| SHA-256 catatan impor 25 Nov | ke-300 berkas tidak berubah sejak impor | keadaan sebelum impor |
| Dua ZIP yang masih ada | 200 + 9 entri cocok SHA-256; waktu entri 25 Nov 15:25 dan 15:53 | waktu pemotretan |
| Nama ZIP dan berkas | 100 folder buah x 3 kondisi; folder `fresh/unfresh/rotten`; kata "Sintetis" pada Seri | keaslian |
| Waktu berkas di disk | kapan berkas ditulis di komputer ini | waktu pemotretan |
| Metadata gambar | tidak ada EXIF, XMP, atau penanda C2PA pada 509 foto | tidak membuktikan asli maupun sintetis |

Rincian per foto: `data/kurasi_rumah/bukti_teknis.csv`. Tidak ada bukti teknis pemotretan kamera.

## Hal yang dapat ditanyakan penguji

Bukan kesimpulan tentang asal, tetapi perlu diketahui sebelum dataset dipakai:

- Pada tiap buah di `data/raw/`, bingkai foto segar, tidak segar, dan busuk nyaris identik (median
  sekitar 80% piksel hampir sama; antar buah berbeda sekitar 9%). Seri sintetis menunjukkan pola serupa.
  Belum ada penjelasan pemilik yang dicatat.
- Judul percakapan sumber Dataset 200 dan Seri: "Pembuatan Dataset Tomat realistis".
- Foto Dataset 200 mana yang berasal dari teman tidak teridentifikasi.

## Pemakaian untuk pengumpulan

300 foto `data/raw/` dipakai lewat `src.cv_study protocol --foto-lama`. Penyusun menambahkan status foto, baris
ChatGPT di AI Tools, dan hasil perbandingan piksel antarkondisi (dihitung ulang saat menyusun) ke laporan. Foto
berstatus `ai_generated` atau tak dikenal ditolak.

## Keterbatasan

- Asal kamera, perangkat, tanggal potret, dan pemotret tiap foto tidak dapat diverifikasi.
- Jenis dan besar pengolahan AI tidak diketahui. Pengolahan dapat mengubah ciri kondisi (keriput, lesi,
  warna), sehingga label dan akurasi model belum tentu berlaku pada foto kamera.
- Pencarian berkas asli (30 Nov) tidak menemukan apa pun. Sumber ChatGPT dinyatakan sudah dihapus dan
  tidak dicari lagi.
- Foto-foto ini bukan data primer yang belum diproses. Kelayakannya untuk IS794 ditentukan dosen.

## Paragraf pengungkapan untuk laporan

> Dataset utama terdiri atas 117 foto (39 per kelas) dari 39 buah tomat. Menurut pernyataan pemilik,
> foto diambil sendiri dengan iPhone lalu diolah menggunakan ChatGPT. Berkas asli kamera dan
> percakapan pengolahan tidak tersedia, sehingga asal kamera dan jenis perubahannya tidak dapat
> diverifikasi (status: Personal Photo, AI-Processed, Owner-Attested). Bukti yang tersisa hanya jalur
> unduhan berkas dan kecocokan hash sejak 25 November 2026. Hasil evaluasi tidak dapat digeneralisasi
> ke foto kamera tanpa pengujian pada foto asli.

## Penyimpanan bukti

`data/provenance/` memuat tautan dan kutipan pribadi sehingga tidak masuk git. Salin folder itu ke
penyimpanan kedua: riwayat Chrome dan log sesi sumbernya dapat terhapus otomatis. Sidik SHA-256 berkas
bukti saat dicatat:

| Berkas | SHA-256 |
|---|---|
| `data/provenance/bukti_unduhan.csv` | `7c1d491a42b7faaaa94a32c140ad3a627642c5dd4051d46d22d574624572bf65` |
| `data/provenance/keterangan_pemilik.csv` | `2c655c8e52e89844125d0376d8bc4a380dc3c5ee99ada1aabef5c8b31374ef63` |
| `data/kurasi_rumah/bukti_teknis.csv` | `715e651999e158a721523257914a6954dfe0432cca53e4c3f9ef56820812862e` |
