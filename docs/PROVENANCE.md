# Asal gambar dataset tomat

Proyek mencatat pernyataan pemilik dan bukti teknis secara terpisah. Berkas asli kamera dan
catatan pemotretan untuk kumpulan historis belum tersedia. Jumlah foto kamera terverifikasi
adalah **0**.

| Sumber | Gambar | Keterangan |
|---|---:|---|
| `data/raw/` (`own_208`–`own_507`) | 300 | Menurut keterangan pemilik yang dicatat pada 30 November 2026, foto sumber diambil dengan iPhone lalu diolah dengan AI. Berkas kamera dan rincian pengolahan belum tersedia untuk verifikasi. |
| Dataset Tomat 200 Revisi Rumah | 200 | Asal bergantung pada pernyataan pemilik. Catatan sebelumnya menyebut sebagian dari teman. Pemetaan per gambar belum tersedia. |
| Seri terpisah | 9 | Sumber belum terverifikasi. Seri ini berada di luar studi pengumpulan. |

Set kurasi utama memuat 117 gambar dari `data/raw/`. Set pendamping memuat 127 gambar dari
Dataset 200. Studi pengumpulan memakai semua 300 gambar `data/raw/` dengan pembagian tersendiri.
Sebanyak 229 gambar yang dicatat pada Oktober memiliki pernyataan pemilik, tetapi berkasnya
belum ditemukan untuk audit ulang.

Catatan lama juga menerapkan keterangan pengolahan AI pada Dataset 200, dengan
asal dan pemetaan tiap gambar yang belum dikonfirmasi. Riwayat keterangan dan
konteks pencatatannya tersimpan di versi `docs/PROVENANCE.md` pada commit
`fa2cfdf`. Lihat [Catatan Proses Kreatif](PROSES_KREATIF.md) untuk bukti revisi
proyek dan batas atribusi kontribusi tim.

## Bukti teknis

| Bukti | Yang dapat diperiksa |
|---|---|
| Catatan penerimaan berkas | Gambar masuk sebagai arsip ZIP pada 25 November 2026. Waktu penerimaan berbeda dari waktu pemotretan. |
| Hash SHA-256 saat impor | Hash 300 gambar cocok dengan catatan impor. |
| Dua ZIP sumber | Hash 209 entri cocok dengan catatan sumber. |
| Metadata gambar | Catatan pemeriksaan 509 gambar tidak menemukan EXIF, XMP, atau penanda C2PA. |

Pada studi 300 gambar, median piksel yang hampir sama adalah **79,6%** dalam satu grup dan
**1,7%** antargrup. Latar, posisi buah, dan pencahayaan yang mirip dapat memengaruhi hasil.
Kinerja pada foto kamera tanpa olahan masih perlu diuji dengan buah dan sesi baru.

Rincian hash dan berkas sumber ada di `data/kurasi_rumah/bukti_teknis.csv`. Gunakan
`python -m src.provenance` untuk memeriksa konsistensi registri. Alur memverifikasi berkas asli dan
catatan pemotretan ada di [PEMOTRETAN.md](PEMOTRETAN.md).

| Berkas | SHA-256 |
|---|---|
| `data/kurasi_rumah/bukti_teknis.csv` | `d4fd48cd248a7cefdaa000edb3b665b3c9e3996bd06b4db68c838b0c07f1fa0b` |
