# Audit ketentuan IS794 (30 November 2026)

Dasar: `outputs/assignment_audit/assignment_text.txt` (teks PDF tugas).

| Ketentuan | Status | Yang menutupnya |
|---|---|---|
| Data primer hasil akuisisi sendiri | **Berisiko**: 300 foto berstatus pribadi menurut pernyataan pemotret, sudah diolah AI, tanpa berkas kamera; kondisi tiap buah kemungkinan terbentuk saat pengolahan | keputusan dosen ([rincian](../PROVENANCE.md)) |
| Minimal 100 gambar | 300 foto (100 buah), dengan catatan status di atas | `src.cv_study protocol --foto-lama` |
| Model neural network | Siap: tiga konfigurasi CNN dari nol | `src/model.py`, `src/cv_study.py` |
| Evaluasi relevan | Siap: akurasi, macro-F1, confusion matrix, ECE, interval, pembanding, uji latar dan gangguan | `src.cv_study test` |
| Deployment (nilai tambah) | CLI dan aplikasi lokal memuat model studi; demo web masih model historis | `src.predict`, `src.app` |
| PPT, IPYNB, laporan PDF, dataset | Penyusun siap; berkas dibuat sesudah studi. PDF diekspor dari Word bila LibreOffice tidak ada | `scripts.buat_pengumpulan` |
| Template laporan resmi | Diisi langsung pada template dosen | `tugas/template/` |
| 5-10 rujukan atau lebih | 14 rujukan di penyusun. [8]-[14] dicocokkan ke sumber 30 November ([9] halaman 1251-1258 versi CVF, versi IEEE 1800-1807); [1]-[7] diperiksa sebelumnya. Nomor belum urut kemunculan (gaya IEEE) | `REFERENCES` |
| Judul unik antar kelompok | Tim memeriksa daftar judul kelas | - |
| Format nama ZIP | Otomatis dari kelas dan `nomor_grup` di `tugas/identitas.json` | `kemas` |
| Presentasi Week 7 | PDF presentasi dan laporan ada di Downloads (9 Oktober, Group 9), memuat angka lama (60 foto) yang sudah ditarik | tim memastikan versi yang dikumpulkan |
| Tenggat Submission 2 | Dokumen tugas hanya menyebut "sebelum minggu 13", tanpa tanggal: **perlu dicek manual** | - |
| Identitas kelompok | Kelas D, Group 9, 5 anggota | `tugas/identitas.json` |
| Pemahaman dan kontribusi anggota | Tanggung jawab tim; PPT berisi catatan pembicara singkat | - |

Syarat yang belum terpenuhi tidak dianggap terpenuhi karena jumlah berkas lama. Foto sintetis tidak dipakai.
