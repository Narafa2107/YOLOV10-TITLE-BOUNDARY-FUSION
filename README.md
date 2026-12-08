# P09 — YOLOv10n pada sambungan potongan

Paket pendamping laporan Tahap 2. Jalankan perintah dari folder yang memuat eksperimen.py. Python 3.12 digunakan untuk eksperimen CPU.

## Reproduksi tabel contoh tanpa instalasi model

```bash
python eksperimen.py
```

Perintah membaca prediksi asli COCO 278749 dan anotasi subset. Untuk acuan 518222 hasil IoU adalah 0,7928 (skor) dan 0,7841 (skor × jarak). Lihat angka, posisi objek, dan ringkasan 10 gambar di P09_Tahap2.ipynb. Jalankan semua sel di Jupyter atau unggah notebook ke Colab lalu pilih ZIP kode saat diminta. Empat bagian pertama memakai berkas yang sudah disertakan. Bagian inferensi memakai data COCO terpisah.

## Menjalankan ulang detektor dan evaluasi

Ekstrak gambar [COCO val2017](https://cocodataset.org/#download) ke folder lokal. Daftar 10 ID dan kriteria seleksi ada di data/manifest.json. Gambar dari unduhan COCO tetap memiliki lisensi sumbernya. Anotasi dan prediksi contoh berasal dari gambar validasi. Untuk instalasi CPU Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2
python -m pip install -r requirements.txt
python eksperimen.py --images /lokasi/val2017
```

Ganti /lokasi/val2017 dengan folder yang langsung berisi JPG. Bobot YOLOv10n akan diunduh otomatis oleh Ultralytics jika belum tersedia. Untuk memakai berkas yang sama persis, unduh [checkpoint yang diuji](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov10n.pt), lalu tambahkan `--weights /lokasi/yolov10n.pt`. SHA-256: `11287ed0735678e7ba1ac2a9b3098c049155b3fde123992e724c1264bcc16b6f`. Implementasi Ultralytics; paper dan kode penulis: [THU-MIG/YOLOv10](https://github.com/THU-MIG/yolov10).

## Membaca hasil

- hasil/*_mentah.json memuat prediksi citra utuh dan dua potongan, kelas YOLO, skor, offset, serta waktu deteksi. Format kotak xyxy dalam koordinat gambar utuh.
- hasil/*_gabungan.json memuat hasil tiga cara, pasangan indeks kotak mentah, kedua bobot, koordinat gabungan, IoU pasangan, dan ID anotasi untuk audit.
- hasil/ringkasan.json memuat AP kecil, waktu, versi, dan jumlah duplikasi. AP dihitung memakai COCOeval bbox pada 10 ID dan seluruh kategori, ambang skor inferensi 0,25. Skor dan waktu tidak untuk perbandingan langsung dengan benchmark COCO penuh. Waktu penggabungan mencakup pencarian pasangan yang dipakai bersama. Waktu inferensi meliputi pemanggilan prediksi dan ekstraksi kotak; untuk potongan juga mencakup cropping. Satu pemanasan dilakukan sebelum pengukuran. Menjalankan ulang memperbarui file hasil.
- Untuk audit duplikasi, tiap deteksi dipetakan ke anotasi non-crowd sekelas dengan IoU terbesar ≥ 0,5. Deteksi berlebih pada anotasi yang memotong pita overlap dihitung sebagai duplikasi. Pasangan dengan dua ID acuan berbeda menandai kandidat salah gabung; tanpa dua kecocokan statusnya belum pasti. Audit ini terpisah dari evaluator AP COCO.
