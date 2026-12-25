# Rencana dan status FoodLens

Terakhir diperbarui: 25 Desember 2026.

## 1. Target app

User memotret makanan atau minuman apa saja yang umum dimakan, lalu app:

- mengenali setiap item di foto, termasuk makanan Indonesia dan minuman, bukan hanya 101 jenis Food-101;
- menaksir porsi tiap item dari foto (dalam gram);
- menghitung kalori dan nutrisinya dari database gizi.

User hanya perlu mengoreksi kalau tebakan model salah.

## 2. Rencana awal dan yang akhirnya dipakai

| Bagian | Rencana awal | Yang dipakai | Kenapa |
|---|---|---|---|
| Pengenal makanan dan minuman (E7) | CLIP atau SigLIP kecil, sekitar 300 label | SigLIP 2 ViT-B, 686 label, dibandingkan dengan EfficientNet-B0 pada foto yang sama | SigLIP 2 sudah kenal nama makanan dalam bahasa Inggris dan Indonesia sebelum dilatih. |
| Banyak item dalam satu foto | Detector siap pakai (OWLv2 atau Grounding DINO) | YOLO11n yang dilatih sendiri dengan satu kelas, "makanan" | Jauh lebih ringan, jadi app jalan tanpa GPU. |
| Taksiran porsi (E8) | EfficientNet-B0 di Nutrition5k | Sama, ditambah foto HP makanan asli (SNAPMe). Hasilnya memperbesar atau memperkecil porsi biasa | Nutrition5k difoto kamera tetap di kantin. Model yang hanya belajar dari situ meleset jauh di foto HP. |
| Nilai gizi | USDA FNDDS dan TKPI | Sama, 699 makanan, minuman dan tambahan. 5.944 makanan lain dari kedua tabel bisa ditambah lewat kotak cari | Makanan yang tidak dikenali model tetap bisa dihitung. |
| App | Streamlit | FastAPI dan halaman web sendiri | Lebih cepat, enak dipakai di HP, dan bisa seret atau tempel foto. |
| Data Indonesia yang tidak ada di dataset mana pun | Foto sendiri | 2.159 foto dari Wikimedia Commons, dicek satu per satu | Bisa langsung dikerjakan; foto sendiri tetap dibutuhkan untuk tes. |

## 3. Pembagian tugas

Tabel ini adalah pembagian yang disepakati di awal. Kontribusi tiap anggota yang sebenarnya ditulis tim di lampiran report.

| Anggota | Bagian | Tugas | Hasil |
|---|---|---|---|
| Sean | Pengenal makanan dan app | E7: melatih pengenal makanan pada gabungan dataset. App: hasil per item, tebakan lain, kotak cari. Menggabungkan semua bagian di app. | `foodlens/recognizer.py`, `training/train_recognizer.py`, `app.py`, `web/` |
| Josea | Porsi, banyak item, deploy | E8: regresi berat makanan di Nutrition5k. Detector untuk memotong tiap makanan di foto. Deploy online dan ukur waktu respon. | `foodlens/portion.py`, `foodlens/detector.py`, `training/train_portion.py`, `training/train_detector.py` |
| Rheinald | Data gizi dan evaluasi | Daftar label dengan nama Indonesia. Mapping tiap label ke FNDDS atau TKPI dengan berat porsi. Test set, skrip evaluasi, user test, kompilasi report dan slide. | `nutrition/`, `training/evaluate_app.py`, rekap user test, report |

**Dikerjakan bersama:** memotret dan menimbang makanan untuk test set, user test, menulis bagian report masing-masing, dan presentasi.

## 4. Status

| Bagian | Status | Hasil |
|---|---|---|
| Eksperimen E1 sampai E6 di Food-101 | Selesai | Terbaik E6, EfficientNet-B0: 82,7% di 25.250 foto tes |
| Daftar makanan dan nilai gizi | Selesai | 699 entri, ditambah 5.944 makanan lain untuk kotak cari |
| Pengenal makanan (E7) | Selesai | 87,1% benar dari 686 pilihan, 95,6% ada di tiga tebakan pertama (56.178 foto tes) |
| Detector | Selesai | F1 0,89 untuk hidangan di meja, 0,74 untuk makanan di satu piring |
| Berat makanan (E8) | Selesai | Meleset rata-rata 16% di foto kamera tetap, 42% di foto HP |
| App baru | Selesai | Banyak makanan dalam satu foto, berat otomatis, kotak cari, Indonesia dan Inggris |
| Tes seluruh app | Selesai | Kalori meleset rata-rata 53% per foto dan 27% per hari pada makanan asli 30 orang |
| Slide dan video demo | Selesai | `report/` |
| Report | Tinggal bagian tim | hasil user test dan kontribusi tiap anggota |
| User test | Belum | formulir sudah siap |

**Target awal dan hasilnya**

| Target awal | Hasil | Tercapai |
|---|---|---|
| Sekitar 300 makanan dan minuman | 686, termasuk 181 masakan Indonesia dan 64 minuman | Ya |
| Nama benar minimal 70%, ada di tiga tebakan pertama minimal 85% | Satu hidangan per foto: 76 sampai 91% dan 90 sampai 97%. Piring dengan beberapa makanan: 55% dan 77%. Diukur di foto publik, belum di foto kita sendiri | Sebagian |
| Berat meleset di bawah 30% | 42% di foto HP | Belum |
| Beberapa makanan dalam satu foto jadi beberapa item | Bisa, tapi piring campur masih sering jadi satu item | Sebagian |
| Koreksi cukup satu atau dua klik | Ganti nama, ubah gram, tambah dan hapus item | Ya |
| App online, hasil keluar dalam 3 detik | Sekitar 1 detik di laptop tanpa GPU, tapi belum online | Sebagian |
| User test 10 sampai 15 orang | Belum dilakukan | Belum |

## 5. Yang masih harus dikerjakan bersama

1. **User test** dengan 10 sampai 15 orang. Tiap peserta memotret tiga makanannya sendiri, lalu membetulkan jawaban app. Catat tebakan pertama, jumlah koreksi, waktu, dan pendapat peserta.
2. **Test set foto sendiri.** Tiap anggota memotret makanan sehari-hari dan menimbang sebagian. Foto ini hanya untuk tes, tidak untuk training.
3. **Report:** isi hasil user test dan kontribusi tiap anggota.
4. **Presentasi:** latihan 10 menit dengan slide dan demo langsung.

## 6. Risiko yang masih ada

| Risiko | Penanganan |
|---|---|
| Piring campur, misalnya nasi rames, sering dibaca sebagai satu makanan | Tambah foto piring campur dengan kotak di tiap bagian, lalu latih detector lagi. Sementara itu user bisa menambah sendiri. |
| Porsi di foto HP masih meleset | Gram selalu ditampilkan dan bisa diubah. Kalau ada waktu, latih lagi dengan foto HP sendiri yang ditimbang. |
| Dataset foto yang lisensinya tidak jelas | Model hanya untuk tugas kuliah, tidak untuk dijual. Semua sumber dan lisensinya ada di README. |
| Hosting online | Belum dilakukan. App butuh sekitar 2 GB RAM, jadi hosting gratis harus dicek dulu. |

## 7. Cara kerja di GitHub

- Tiap anggota kerja di branch sendiri (misalnya `rheinald/user-test`) dan merge lewat pull request yang dicek satu anggota lain.
- Commit pakai akun GitHub masing-masing supaya kontribusinya tercatat.
- Checkpoint training disimpan di Kaggle. Yang masuk repo hanya model final.
