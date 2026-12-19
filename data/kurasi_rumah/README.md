# Dataset kurasi tomat rumah, versi 2 (audit 30 November 2026)

## Pemakaian

`utama/<label>/` adalah set utama: 117 foto, 39 per kelas, dari 39 buah (tiga kondisi per buah).
Bundle siap latih: `data/training/utama/bundle` (kolom `provenance_status`).
Integritas: `docs/INTEGRITY.md`.

```bash
python -m src.train --dataset data/training/utama/bundle --run outputs/experiments/utama
python -m src.integrity verify
```

Asal set `utama` dan `pendamping` didasarkan pada pernyataan pemilik. Set `sintetis`
berasal dari arsip seri terpisah. Jumlah Original Camera Verified adalah 0. Bukti akuisisi primer belum tersedia. `perlu_konfirmasi/` menunggu keputusan pemilik.

| Set terpilih | segar | tidak_segar | busuk | Total |
|---|---:|---:|---:|---:|
| utama | 39 | 39 | 39 | 117 |
| pendamping | 43 | 37 | 47 | 127 |
| sintetis | 3 | 3 | 3 | 9 |

| Split set utama | segar | tidak_segar | busuk | Total |
|---|---:|---:|---:|---:|
| train | 27 | 27 | 27 | 81 |
| val | 6 | 6 | 6 | 18 |
| test | 6 | 6 | 6 | 18 |

## Status provenance

Rujukan lengkap (definisi, deklarasi pemilik, bukti, keterbatasan): `docs/PROVENANCE.md`.

| status_provenance | Foto | Daftar |
|---|---:|---|
| original_camera_verified | 0 | `status/original_camera_verified.csv` |
| owner_attested_personal | 0 | `status/owner_attested_personal.csv` |
| historical_owner_attested | 500 | `status/historical_owner_attested.csv` |
| separate_series_unverified | 9 | `status/separate_series_unverified.csv` |
| unknown_unverified | 0 | `status/unknown_unverified.csv` |

Kolom di `seleksi.csv`: `deklarasi_pemilik` (keterangan) terpisah dari `bukti_teknis` (dapat diperiksa),
ditambah `dasar_status`, `bukti_kamera`, `proses_pengolahan`, dan `keterbatasan`. `bukti_teknis.csv`
memuat rincian hash, ZIP, dan karantina per foto.

Pencarian berkas asli pada 30 November (folder pengguna dan semua ZIP di dalamnya, 1.117 gambar) tidak
menemukan berkas kamera. Pencarian ditutup.

## Kriteria

Satu tomat utuh; merah sampai merah-jingga; bulat, lonjong, atau sedikit bergaris; kondisi terbaca jelas.
Latar teras, balkon, dan kebun diterima. Keputusan adalah penilaian visual satu penilai (asisten AI),
sebagian dari lembar pratinjau, belum diperiksa orang kedua.

| Alasan | Arti | data_raw | Dataset_200 |
|---|---|---:|---:|
| warna_kuning_jingga | kuning atau jingga, bukan merah sampai merah-jingga | 42 | 2 |
| bentuk_berlekuk_dalam | lekukan dalam atau tidak beraturan, lebih dari sedikit bergaris | 36 | 0 |
| warna_merah_muda | merah muda; perlu keputusan pemilik apakah termasuk tomat rumah | 42 | 11 |
| kondisi_ambigu | tanda tidak segar lemah (hanya dekat tangkai, kusam, atau satu bercak) | 22 | 12 |
| kondisi_tidak_terlihat | tomat kurang dari sekitar 15% sisi gambar; kondisi tidak terbaca | 0 | 42 |
| ada_objek_lain | ada buah/sayur lain atau lebih dari satu tomat | 0 | 6 |
| penyeimbang_kelas | layak, tetapi pasangan tidak_segar buahnya belum pasti; ditahan agar kelas seimbang | 44 | 0 |

Satu foto bisa punya lebih dari satu alasan.

## Hasil per sumber

**data_raw**

| Keputusan | segar | tidak_segar | busuk | Total |
|---|---:|---:|---:|---:|
| dipakai | 39 | 39 | 39 | 117 |
| cadangan | 22 | 0 | 22 | 44 |
| perlu_konfirmasi | 13 | 35 | 13 | 61 |
| ditolak | 26 | 26 | 26 | 78 |

**Dataset_Tomat_200_Revisi_Rumah**

| Keputusan | segar | tidak_segar | busuk | Total |
|---|---:|---:|---:|---:|
| dipakai | 43 | 37 | 47 | 127 |
| cadangan | 0 | 0 | 0 | 0 |
| perlu_konfirmasi | 2 | 16 | 5 | 23 |
| ditolak | 25 | 11 | 14 | 50 |

**Seri_Tomat_Sintetis**

| Keputusan | segar | tidak_segar | busuk | Total |
|---|---:|---:|---:|---:|
| dipakai | 3 | 3 | 3 | 9 |
| cadangan | 0 | 0 | 0 | 0 |
| perlu_konfirmasi | 0 | 0 | 0 | 0 |
| ditolak | 0 | 0 | 0 | 0 |

## Perubahan dari versi 1

| Versi 1 | Versi 2 | Foto |
|---|---|---:|
| dipakai | cadangan | 30 |
| dipakai | dipakai | 180 |
| ditolak | cadangan | 14 |
| ditolak | dipakai | 73 |
| ditolak | ditolak | 128 |
| ditolak | perlu_konfirmasi | 84 |

Versi 1 disimpan utuh di `../tomato-vision_cadangan_2026-11-30/kurasi_rumah_v1`. Daftar per foto ada di `seleksi.csv`
(kolom `keputusan_v1` dan `alasan_v1`).

## Batasan

- Set utama hanya mencakup tomat merah bulat, lonjong, dan sedikit bergaris.
- Dataset_Tomat_200 tidak punya ID buah; `group_id` satu per foto.
- 229 foto lama (own_001-own_207, ref_001-ref_022) tidak ditemukan di komputer ini.
- Tidak ada berkas yang bisa dikenali sebagai kiriman teman.
- Set utama 117 gambar berbeda dari studi pengumpulan `foto_lama` yang memakai 300 gambar.
