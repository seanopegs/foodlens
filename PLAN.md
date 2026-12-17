# Rencana kerja FoodLens sampai app jadi

## 1. Target dan kondisi sekarang

**Target app akhir.** User memotret makanan atau minuman apa saja yang umum dimakan, lalu app:

- mengenali setiap item di foto, termasuk makanan Indonesia dan minuman, bukan hanya 101 jenis Food-101;
- menaksir porsi tiap item dari foto (dalam gram);
- menghitung kalori dan nutrisinya dari database gizi.

User hanya perlu mengoreksi kalau tebakan model salah. App bisa dibuka online dari HP.

**Kenapa app sekarang sering salah.**

- Model hanya mengenal 101 jenis makanan, kebanyakan masakan Barat. Makanan di luar daftar, seperti rendang, soto atau gado-gado, tetap dipaksa menjadi salah satu dari 101 jenis itu.
- Akurasi 81,7% diukur pada foto Food-101. Foto nyata berbeda: pencahayaan, sudut, piring, dan sering ada beberapa makanan sekaligus.
- Satu foto hanya menghasilkan satu nama makanan, padahal satu piring sering berisi nasi, lauk dan sayur.
- Porsi selalu dianggap porsi standar sampai user mengubahnya.

## 2. Pendekatan teknis

| Komponen | Pendekatan | Alasan |
|---|---|---|
| 1. Pengenal makanan dan minuman | Model vision-language pretrained (CLIP atau SigLIP, versi kecil) yang di-fine-tune pada gabungan dataset makanan. Labelnya daftar sekitar 300 makanan dan minuman yang bisa ditambah tanpa training ulang. | Model jenis ini sudah mengenali banyak makanan tanpa dilatih khusus, dan daftar labelnya bisa diperluas. Masuk materi contrastive learning dan transfer learning. |
| 2. Banyak item dalam satu foto | Detector open-vocabulary (OWLv2 atau Grounding DINO) mencari kotak tiap makanan, lalu tiap potongan dikenali oleh komponen 1. | Satu piring sering berisi beberapa makanan. |
| 3. Taksiran porsi | CNN regresi (EfficientNet-B0, seperti E4) dilatih di Nutrition5k untuk menaksir berat makanan dalam gram dari foto. Faktor porsi = berat taksiran dibagi berat porsi standar. | Porsi terisi otomatis; tombol porsi hanya dipakai kalau taksirannya salah. |
| 4. Database gizi | Setiap label dipetakan ke USDA FNDDS (makanan internasional dan minuman) atau Tabel Komposisi Pangan Indonesia (TKPI), lengkap dengan berat porsi standar. | Nilai gizi makanan Indonesia lebih tepat dari TKPI. |
| 5. App | Hasil ditampilkan per item: nama, gram, kalori. Kalau model ragu, muncul tiga pilihan teratas dan kotak cari untuk semua makanan di daftar. | Koreksi cukup satu atau dua klik. |

Di report, model baru dicatat sebagai eksperimen lanjutan: **E7** (pengenal open-vocabulary) dan **E8** (porsi), dengan E4 sebagai pembanding. E5 dan E6 dari progress report tetap dijalankan kalau kuota GPU masih cukup, tapi prioritasnya di bawah E7 dan E8.

## 3. Data yang dibutuhkan

| Kebutuhan | Sumber | Catatan |
|---|---|---|
| Makanan umum | Food-101 (sudah ada), ISIA Food-500 atau UEC Food-256 | Food-500 perlu mendaftar dulu; cek aksesnya di minggu 1. |
| Makanan Indonesia | Dataset makanan Indonesia di Kaggle atau Hugging Face | Cek lisensi dan kualitas labelnya. |
| Minuman | Dataset minuman kalau ada, ditambah foto sendiri | CLIP atau SigLIP sudah lumayan mengenali minuman umum tanpa banyak data. |
| Berat porsi | Nutrition5k: foto dari atas, berat dan kalori tiap piring | Isinya makanan kafetaria Amerika, jadi harus dicek di foto kita sendiri. |
| Nilai gizi | USDA FNDDS 2021-2023 (sudah dipakai) dan TKPI (panganku.org) | Simpan sumber tiap angka supaya bisa ditelusuri. |

**Test set foto nyata.** Ini ukuran paling jujur untuk menilai app. Tiap anggota memotret sekitar 100 makanan dan minuman sehari-hari (total sekitar 300 foto), memberi label manual, dan menimbang sebagian dengan timbangan dapur (minimal 50 foto). Test set ini tidak boleh dipakai untuk training.

## 4. Pembagian tugas

Daftar label versi pertama: sekitar 300 makanan dan minuman, yaitu 101 dari Food-101 yang sudah ada, sekitar 150 makanan Indonesia dan Asia, dan sekitar 50 minuman.

| Anggota | Bagian | Tugas | Hasil |
|---|---|---|---|
| Sean | Pengenal makanan dan app | E7: fine-tune CLIP atau SigLIP pada gabungan dataset. App baru: hasil per item, tiga pilihan teratas, kotak cari. Menggabungkan semua bagian di app. | `foodlens/recognizer.py`, checkpoint E7, app baru |
| Josea | Porsi, banyak item, deploy | E8: regresi berat makanan di Nutrition5k. Detector untuk memotong tiap makanan di foto. Deploy online dan ukur waktu respon. | `foodlens/portion.py`, `foodlens/detector.py`, link app online |
| Rheinald | Data gizi dan evaluasi | Daftar label dengan nama Indonesia. Mapping tiap label ke FNDDS atau TKPI dengan berat porsi. Koordinasi test set, skrip evaluasi, user test, kompilasi report dan slide. | `nutrition/foods.csv`, `evaluate.py`, rekap user test, report final |

**Dikerjakan bersama.**

- Tiap anggota memotret sekitar 100 makanan dan minuman untuk test set, dan menimbang sebagian.
- Semua ikut sesi user test.
- Tiap anggota menulis bagian report sesuai tugasnya, mempresentasikannya, dan mengisi AI Usage Log untuk bagiannya.

**Kontrak antar bagian.** Disepakati di minggu 1 supaya tiap bagian bisa dikerjakan paralel tanpa saling menunggu.

- `nutrition/foods.csv`: satu baris per label, dengan kolom `label`, `nama`, `kategori` (makanan atau minuman), `sumber` (FNDDS atau TKPI), `kode_sumber`, `porsi_g`, `kkal_100g`, `protein_100g`, `karbo_100g`, `lemak_100g`.
- `recognizer.predict(gambar, k=3)` mengembalikan daftar `(label, probabilitas)`.
- `detector.detect(gambar)` mengembalikan daftar kotak `(x1, y1, x2, y2)`.
- `portion.estimate_grams(gambar, kotak)` mengembalikan berat dalam gram.

## 5. Jadwal

Minggu 1 dimulai saat rencana ini disepakati. Kalau deadline final kurang dari lima minggu lagi, minggu 4 dan 5 digabung.

| Minggu | Sean | Josea | Rheinald | Bersama |
|---|---|---|---|---|
| 1 | Uji CLIP atau SigLIP tanpa training di 101 label; siapkan notebook E7 | Siapkan Nutrition5k di Kaggle; uji detector di 20 foto | Daftar label versi pertama; mulai mapping gizi | Sepakati kontrak; mulai memotret test set |
| 2 | Training E7 | Training E8 | Mapping gizi 50%; beri label test set | Test set selesai (300 foto, minimal 50 ditimbang) |
| 3 | App baru: hasil per item, tiga pilihan teratas, kotak cari | Gabungkan detector dan porsi; deploy versi awal | Mapping gizi selesai; skrip evaluasi; evaluasi pertama | Perbaiki bagian yang paling sering salah |
| 4 | Perbaiki bug dari user test | Ukur dan percepat waktu respon | User test 10 sampai 15 orang; rekap hasil | Semua ikut user test |
| 5 | Tulis bagian pengenal makanan | Tulis bagian porsi dan deploy; rekam video demo | Kompilasi report dan slide | Latihan presentasi |

## 6. Kapan app dianggap jadi

- [ ] Mengenali sekitar 300 makanan dan minuman, termasuk makanan Indonesia.
- [ ] Di test set foto nyata: target top-1 minimal 70% dan top-3 minimal 85%. Angka sebenarnya ditulis apa adanya di report.
- [ ] Porsi terisi otomatis dalam gram. Selisih rata-rata dengan hasil timbangan dilaporkan, targetnya di bawah 30%.
- [ ] Foto berisi beberapa makanan menghasilkan beberapa item.
- [ ] Koreksi nama atau porsi cukup satu atau dua klik.
- [ ] App bisa dibuka online dan hasil keluar dalam 3 detik.
- [ ] User test 10 sampai 15 orang selesai dan direkap.
- [ ] Report final, slide, video demo dan AI Usage Log tiap anggota selesai.

**Kalau waktu tidak cukup**, yang dipotong pertama adalah deteksi banyak item. App tetap bisa dipakai untuk satu makanan per foto, dan item lain ditambah manual.

### Risiko

| Risiko | Penanganan |
|---|---|
| Kuota GPU Kaggle (sekitar 30 jam per minggu per akun) habis | Tiap anggota training di akun Kaggle sendiri; checkpoint disimpan tiap epoch. |
| Nutrition5k berisi makanan kafetaria Amerika | Cek error di foto kita sendiri. Kalau jelek, porsi tetap bisa diubah manual. |
| Foto tidak punya patokan ukuran | Piring dan sendok jadi patokan. Gram ditampilkan supaya user bisa mengoreksi. |
| Model terlalu berat untuk hosting gratis | Pakai versi model kecil. Kalau RAM tidak cukup, pindah ke Hugging Face Spaces. |
| Lisensi dataset | Cek lisensi sebelum dipakai dan catat di README. |

### Cara kerja di GitHub

- Tiap anggota kerja di branch sendiri (misalnya `sean/recognizer`) dan merge lewat pull request yang dicek satu anggota lain.
- Commit pakai akun GitHub masing-masing supaya kontribusinya tercatat.
- Checkpoint besar disimpan di Kaggle atau Google Drive. Yang masuk repo hanya model final.
- Foto test set disimpan di Google Drive bersama. Labelnya disimpan di repo.
