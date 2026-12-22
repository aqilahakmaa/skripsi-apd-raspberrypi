"""
3_deteksi_apd_realtime.py
Sistem cerdas deteksi kelengkapan APD pada Raspberry Pi 4 dengan Raspberry Pi Camera Module.

Fungsi (sesuai Tabel 4.3 KF-01 s.d. KF-09):
  - akuisisi citra dari Raspberry Pi Camera Module melalui Picamera2 (eksposur dikunci)
  - inferensi YOLOv8n (baseline, tanpa kuantisasi) di CPU Raspberry Pi
  - klasifikasi status kelengkapan APD (Lengkap / Tidak Lengkap)
  - tampilan bounding box, label, confidence, indikator status, dan FPS pada monitor
  - pencatatan hasil deteksi dan metrik kinerja ke berkas CSV

Contoh pemakaian:
  python 3_deteksi_apd_realtime.py --model best.pt --skenario J1-P2-L --jarak 1 --cahaya sedang --apd lengkap
Tekan tombol 'q' pada jendela tampilan untuk berhenti.

Mode tanpa layar (lewat SSH, tanpa monitor/VNC):
  python 3_deteksi_apd_realtime.py --model best.pt --tanpa_layar --durasi 30 --skenario J1-sedang --jarak 1 --cahaya sedang --apd lengkap
  -> berhenti otomatis setelah 30 detik (atau tekan Ctrl+C), dan menyimpan contoh gambar
     hasil deteksi ke folder hasil_gambar/ setiap beberapa detik.

CATATAN: nama kelas pada KELAS_APD harus disamakan dengan nama kelas di data.yaml dataset Anda.
Nilai eksposur/gain/fokus di bawah adalah contoh awal dan perlu ditetapkan sendiri saat kalibrasi.
"""
import argparse, csv, os, time
from datetime import datetime

import cv2
import psutil
from picamera2 import Picamera2
from ultralytics import YOLO

KELAS_APD = {"helm", "rompi", "sepatu"}          # samakan dengan nama kelas di data.yaml

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="best.pt")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--conf", type=float, default=0.5, help="ambang confidence")
ap.add_argument("--lebar", type=int, default=1280)
ap.add_argument("--tinggi", type=int, default=720)
ap.add_argument("--exposure_us", type=int, default=10000, help="waktu eksposur tetap (mikrodetik)")
ap.add_argument("--gain", type=float, default=1.0, help="penguatan analog tetap")
ap.add_argument("--lens", type=float, default=None, help="posisi lensa tetap (khusus Camera Module 3)")
ap.add_argument("--skenario", default="uji")
ap.add_argument("--jarak", default="")
ap.add_argument("--cahaya", default="")
ap.add_argument("--apd", default="", help="kondisi APD sebenarnya: lengkap / tidak_lengkap")
ap.add_argument("--log", default="log_deteksi.csv")
ap.add_argument("--tanpa_layar", action="store_true", help="jalankan tanpa jendela tampilan (untuk SSH)")
ap.add_argument("--durasi", type=float, default=0, help="lama pengujian (detik); 0 = sampai q/Ctrl+C")
ap.add_argument("--simpan_tiap", type=float, default=5, help="simpan gambar hasil tiap N detik (mode tanpa layar)")
args = ap.parse_args()

# ---------- KF-01: akuisisi citra dengan pengaturan kamera tetap ----------
cam = Picamera2()
cam.configure(cam.create_preview_configuration(
    main={"size": (args.lebar, args.tinggi), "format": "RGB888"}))   # urutan piksel cocok untuk OpenCV
kontrol = {"ExposureTime": args.exposure_us, "AnalogueGain": args.gain}  # eksposur manual (KNF-06)
if args.lens is not None:
    kontrol.update({"AfMode": 0, "LensPosition": args.lens})        # fokus manual (Camera Module 3)
cam.set_controls(kontrol)
cam.start()
time.sleep(2)

# ---------- Model YOLOv8n ----------
model = YOLO(args.model)

baru = not os.path.exists(args.log)
f_log = open(args.log, "a", newline="")
log = csv.writer(f_log)
if baru:
    log.writerow(["waktu", "skenario", "jarak_m", "cahaya", "apd_aktual", "kelas_terdeteksi",
                  "confidence", "bbox_xyxy", "status", "latensi_inferensi_ms",
                  "latensi_total_ms", "fps", "cpu_persen", "ram_persen"])

psutil.cpu_percent(interval=None)
mulai = time.perf_counter()
terakhir_simpan = -1e9
n_bingkai = 0
if args.tanpa_layar:
    os.makedirs("hasil_gambar", exist_ok=True)
    print("Mode tanpa layar. Tekan Ctrl+C untuk berhenti." if not args.durasi else f"Mode tanpa layar selama {args.durasi:.0f} detik ...")
try:
    while True:
        t0 = time.perf_counter()
        frame = cam.capture_array()                                    # KF-01

        # ---------- KF-02, KF-03: praproses + inferensi ----------
        r = model.predict(frame, imgsz=args.imgsz, conf=args.conf, device="cpu", verbose=False)[0]

        # ---------- KF-04: klasifikasi kelengkapan APD ----------
        terdeteksi = {r.names[int(c)] for c in r.boxes.cls}
        status = "APD Lengkap" if KELAS_APD.issubset(terdeteksi) else "APD Tidak Lengkap"

        total_ms = (time.perf_counter() - t0) * 1000
        fps = 1000 / total_ms if total_ms > 0 else 0
        cpu, ram = psutil.cpu_percent(interval=None), psutil.virtual_memory().percent

        # ---------- KF-05, KF-06: tampilan hasil + indikator ----------
        tampil = r.plot()                                              # bounding box, label, confidence
        warna = (0, 200, 0) if status == "APD Lengkap" else (0, 0, 255)
        cv2.rectangle(tampil, (0, 0), (tampil.shape[1], 50), warna, -1)
        cv2.putText(tampil, f"{status} | FPS {fps:.1f}", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        n_bingkai += 1
        if args.tanpa_layar:
            sekarang = time.perf_counter() - mulai
            if sekarang - terakhir_simpan >= args.simpan_tiap:
                nama = f"hasil_gambar/{args.skenario}_{datetime.now().strftime('%H%M%S')}.jpg"
                cv2.imwrite(nama, tampil)
                terakhir_simpan = sekarang
                print(f"  [{sekarang:5.1f} s] {status:18s} FPS {fps:4.1f}  -> {nama}")
        else:
            cv2.imshow("Deteksi APD", tampil)

        # ---------- KF-07, KF-08, KF-09: pencatatan ----------
        waktu = datetime.now().isoformat(timespec="milliseconds")
        umum = [waktu, args.skenario, args.jarak, args.cahaya, args.apd]
        metrik = [status, round(r.speed["inference"], 2), round(total_ms, 2), round(fps, 2), cpu, ram]
        if len(r.boxes) == 0:
            log.writerow(umum + ["-", "-", "-"] + metrik)
        for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy):
            log.writerow(umum + [r.names[int(c)], round(float(s), 3),
                                 [round(float(v), 1) for v in b]] + metrik)

        if args.durasi and time.perf_counter() - mulai >= args.durasi:
            break
        if not args.tanpa_layar and cv2.waitKey(1) & 0xFF == ord("q"):
            break
except KeyboardInterrupt:
    pass
finally:
    cam.stop()
    f_log.close()
    if not args.tanpa_layar:
        cv2.destroyAllWindows()
    durasi = time.perf_counter() - mulai
    if n_bingkai:
        print(f"Selesai: {n_bingkai} bingkai dalam {durasi:.1f} s (rata-rata {n_bingkai / durasi:.2f} FPS)")
    print(f"Log tersimpan di {args.log}")
