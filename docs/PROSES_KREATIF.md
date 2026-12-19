# Catatan proses kreatif Tomato Vision

Tomato Vision adalah proyek kelompok IS794 Deep Learning, Kelas D, Grup 9. Vassel Goleyu, ketua tim yang tercatat, menyatakan bahwa gagasan, konsep, dan arahan kreatif proyek berasal darinya dan bahwa ia terlibat langsung dalam pengerjaan. Rincian keputusan per anggota perlu dikonfirmasi bersama tim. Catatan ini disusun pada 11 Desember 2026 dari riwayat repositori, berkas kerja, dan keterangan pemilik.

## Jejak yang dapat diperiksa

| Tanggal | Bukti | Yang tercatat |
|---|---|---|
| 14 Oktober 2026 | Commit `e470f36` | Versi Git paling awal dalam repositori ini sudah memuat klasifikasi tiga kondisi tomat dengan CNN dan demo web statis. |
| 2 Desember 2026 | Commit `b2935f2` | Studi pengumpulan 300 gambar, pembagian grup, pembanding, audit data, dan poster ditambahkan. Uji studi melibatkan 45 gambar. |
| 2 Desember 2026 | Commit `38b12a8`, `feb8f43`, `fa2cfdf` | Poster direvisi pada spasi, nama dosen, ukuran logo UMN, dan ringkasan sumber gambar. |
| 11 Desember 2026 | [README proyek](../README.md) dan [catatan asal gambar](PROVENANCE.md) | Peninjauan saat ini memperjelas perbedaan antara studi pengumpulan, demo, dan keterangan tentang pengolahan gambar. |

Kelima commit itu mencantumkan Vassel Goleyu sebagai penulis dalam metadata Git. Commit tersebut tidak bertanda tangan dan metadata dapat diatur oleh pengguna Git. Riwayat merekam perubahan berkas; asal ide dan pembagian kerja memerlukan keterangan atau bukti tambahan dari tim.

## Keputusan yang tampak pada karya

| Keputusan proyek | Wujud yang bisa ditunjukkan |
|---|---|
| Menilai kondisi visual satu buah dengan tiga label | Form unggahan, definisi label, dan hasil per kelas pada [demo](../site/index.html). |
| Menunjukkan keraguan model | Label “perlu tinjauan” dan alasan peninjauan pada hasil demo. [Logika antarmuka](../site/app.js) |
| Menguji apakah latar berperan | Pembanding latar saja mencapai 37,8% dan pembanding fitur warna 48,9% pada studi yang sama. [Hasil dan protokol](../README.md#hasil) |
| Menjalankan prediksi pada perangkat pengguna | Model Keras diekspor untuk inferensi di browser. [Skrip ekspor](../src/export_web.py) |
| Menyatukan metode dan hasil dalam satu poster | Palet merah–hijau, susunan panel dataset dan hasil, serta riwayat perbaikan tipografi. [Poster](poster.png) |

Bahan kerja yang tersedia secara lokal mencakup HTML poster di `submission/poster_sumber/`, presentasi PPTX dan laporan revisi di `submission/` (sumber DOCX di `outputs/pengumpulan_perbandingan/`; paket lama studi CNN sudah dihapus), [notebook](../notebooks/tomato_vision_colab.ipynb), serta protokol, tabel validasi silang, dan prediksi uji di `outputs/experiments/foto_lama/`. Riwayat poster dapat ditelusuri melalui `git log -- docs/poster.png`. Sketsa atau draft pra-Git yang bisa dikaitkan ke keputusan tertentu belum ditemukan di inventaris yang ditinjau.

## Evaluasi kualitas dan keaslian

| Temuan | Tindakan atau catatan |
|---|---|
| Pengulangan judul panjang, slogan generik, dan campuran bahasa di README atau demo membuat karakter proyek sulit terlihat. | Ringkasan dan pembuka demo sekarang menekankan satu foto, tiga kondisi, pembanding latar, dan tinjauan prediksi. |
| Klaim “uji satu kali” mudah terbaca sebagai uji independen. Angka demo dan studi pengumpulan juga berasal dari dataset berbeda. | README memberi kedua studi konteks masing-masing. Angka 65,9% dan macro-F1 0,655 adalah rerata tiga seed, sedangkan 31 dari 45 menggunakan prediksi setelah penggabungan ketiga seed. Semua 45 gambar sudah pernah dinilai pada eksperimen sebelumnya. |
| Kemiripan latar, posisi, dan pencahayaan dalam grup dapat membuat tiga label terlihat seperti variasi satu gambar. | Median piksel yang nyaris sama sebesar 79,6% dalam grup dan 1,7% pada pembanding antargrup berurutan. Ukuran ini menunjukkan kemiripan visual; penjelasan asal dan jenis olahan bergantung pada bukti lain. [Catatan asal gambar](PROVENANCE.md) |
| Laporan PDF mengaitkan hasil dengan buah, perangkat, dan kondisi pemotretan, sementara perangkat dan kondisi belum dapat diverifikasi. | Rujukan yang tepat adalah kumpulan gambar historis yang diuji. Catatan pendamping paket menjelaskan batas tersebut dan sumber laporan diperbaiki untuk ekspor berikutnya. |
| Metadata Office bisa menciptakan kesan riwayat yang lebih panjang dari bukti yang tersedia. | PPTX dan DOCX mencantumkan nama grup sebagai pembuat dan pengubah terakhir. Tanggal internal PPTX menunjuk 2013 dan DOCX menunjuk Agustus 2026. Gunakan berkas tersebut sebagai sumber yang dapat diperiksa, dan gunakan commit bertanggal untuk kronologi revisi yang tercatat. Metadata PDF menyebut perangkat lunak ekspor. |

Tampilan yang seragam atau kalimat generik tidak cukup untuk menyimpulkan siapa yang mengerjakan sebuah bagian. Untuk asal foto, catatan verifikasi teknis saat ini mencakup 509 gambar dan menunjukkan kecocokan hash sumber. Registri mencatat 0 foto kamera terverifikasi. [Audit teknis sebelumnya](audit/AUDIT_PROYEK_2026-12-02.md)

## Penggunaan AI dan kontribusi anggota

Menurut keterangan pemilik yang dicatat pada 30 November 2026, foto sumber studi 300 gambar diambil dengan iPhone lalu diolah dengan AI. Berkas asli dan rincian pengolahan belum tersedia untuk diperiksa. Kredit proyek juga mencatat bantuan Claude Code untuk audit, pipeline, evaluasi, pengujian, dokumentasi, dan penyusunan berkas. Peninjauan 11 Desember menggunakan bantuan AI untuk audit dan penyuntingan dokumentasi serta teks antarmuka.

Untuk setiap kontribusi yang akan dikonfirmasi bersama tim, gunakan satu baris berikut. Catat keterangan yang diberikan belakangan sebagai ingatan, dengan tanggal pencatatan yang sebenarnya.

| Anggota | Ide, keputusan, atau revisi yang dikerjakan | Perkiraan tanggal pengerjaan | Bukti asli atau versi yang dapat diperiksa | Dikonfirmasi oleh dan tanggal |
|---|---|---|---|---|
|  |  |  |  |  |

Bukti yang dapat dilampirkan mencakup sketsa asli, draft bertanggal, catatan diskusi, revisi desain, dan file kerja. Simpan tiap artefak bersama versi atau tanggal asalnya. Satu contoh yang paling mudah ditunjukkan dari berkas saat ini adalah urutan revisi poster Desember, disandingkan dengan HTML sumber dan poster akhir.
