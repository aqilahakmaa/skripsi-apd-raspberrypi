"""
siaran_deteksi.py
Siaran langsung deteksi kelengkapan APD per orang dari Raspberry Pi ke browser laptop.

Alur tiap frame:
  1. best.pt (model APD hasil pelatihan) mendeteksi helm, rompi, sepatu.
  2. yolov8n.pt bawaan (COCO, kelas person) mendeteksi badan orang.
  3. Setiap APD dipasangkan ke orang yang kotaknya paling banyak menutupi APD tersebut,
     dan hanya diterima jika letaknya masuk akal pada tubuh (filter zona):
       helm  -> pusat kotak di 0-40 % atas tubuh
       rompi -> pusat kotak di 15-75 % tinggi tubuh
       sepatu-> pusat kotak di 65-100 % bawah tubuh
     APD di luar kotak orang (meja, kursi, rompi tergantung) diabaikan.
  3b. Orang dilacak antar-frame dengan IoU sederhana (ID tetap) dan status APD
     diputuskan dengan voting beberapa frame terakhir agar tidak berkedip.
  4. Kotak orang HIJAU jika helm + rompi + sepatu lengkap,
     MERAH jika ada yang kurang, dengan tulisan APD apa yang tidak terdeteksi.

Cara pakai (di Raspberry Pi, lewat SSH, dari folder ~/apd dengan venv aktif):
    python3 siaran_deteksi.py --model best.pt
Opsi tambahan:
    --tanpa_orang                  -> hanya model APD (status per frame, FPS lebih tinggi)
    --exposure_us 20000 --gain 4   -> eksposur manual (default: otomatis)
    --skenario J3-siang --jarak 3 --cahaya siang --apd lengkap   -> ikut dicatat ke log CSV
Versi NCNN (lebih cepat di Raspberry Pi, ekspor sekali dulu dengan ekspor_ncnn.sh):
    python3 siaran_deteksi.py --model best_ncnn_model --model_orang yolov8n_ncnn_model
Lalu buka di Chrome laptop:  http://apd-pi.local:8000
Tekan Ctrl+C di terminal SSH untuk berhenti.

Pengujian skenario (jarak x lux), contoh:
    python3 siaran_deteksi.py --model best.pt --skenario J3_L250 --jarak 3 --lux 250 \
        --cahaya terang --apd lengkap --durasi 60
  Program berhenti sendiri setelah --durasi detik (0 = sampai Ctrl+C).

Mode berpindah (satu rekaman, orang berjalan 9 m -> 6 m -> 3 m):
    python3 siaran_deteksi.py --model best.pt --skenario gelap_berpindah --cahaya gelap \
        --apd lengkap --lux_peta 9:2,6:3,3:5 --rekam
  Saat berjalan, ketik di terminal lalu Enter:
    9  -> orang sudah berdiri di tanda 9 m (lux diambil dari --lux_peta)
    p  -> orang mulai berpindah (frame tidak dihitung)
    6  -> orang sudah di tanda 6 m, dan seterusnya. Ctrl+C untuk selesai.

Keluaran (satu folder per sesi): hasil_uji/<tanggal_jam>_<skenario>/
  parameter.json         -> semua pengaturan sesi (jarak, lux, ambang, dll.)
  log_frame.csv          -> ringkasan setiap frame: orang, APD terdeteksi, status, latensi, FPS, CPU, RAM, suhu
  log_deteksi.csv        -> setiap kotak APD yang diterima (kelas, confidence, koordinat)
  log_pelanggaran.csv    -> setiap kejadian pelanggaran (ID orang + APD yang kurang)
  snapshot/*.jpg         -> gambar beranotasi saat pelanggaran tercatat
"""
import argparse, csv, json, os, socketserver, threading, time
from datetime import datetime
from http import server

import cv2
import psutil
from picamera2 import Picamera2
from ultralytics import YOLO
from collections import deque
from ultralytics.utils.plotting import Annotator, colors

KELAS_APD = ["helm", "rompi", "sepatu"]          # samakan dengan nama kelas di data.yaml
# Warna format BGR (OpenCV), mengikuti gaya HUD proyek PKL Human Tracking
COLOR_PANEL_BG = (35, 24, 15)     # navy gelap
COLOR_ACCENT   = (221, 147, 0)    # biru terang
COLOR_GREEN    = (94, 197, 34)    # hijau
COLOR_RED      = (38, 38, 220)    # merah
COLOR_WHITE    = (255, 255, 255)
COLOR_GRAY     = (150, 145, 140)
COLOR_LINE     = (80, 70, 60)
HIJAU, MERAH = COLOR_GREEN, COLOR_RED
WARNA_APD = {"helm": (0, 215, 255), "rompi": (221, 147, 0), "sepatu": (200, 80, 200)}

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="best.pt",
                help="model APD: best.pt (PyTorch) atau folder best_ncnn_model (hasil ekspor NCNN)")
ap.add_argument("--model_orang", default="yolov8n.pt",
                help="model orang: yolov8n.pt (PyTorch) atau folder yolov8n_ncnn_model (hasil ekspor NCNN)")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--conf", type=float, default=0.5)
ap.add_argument("--conf_orang", type=float, default=0.4)
ap.add_argument("--conf_helm", type=float, default=None, help="ambang khusus helm (default = --conf)")
ap.add_argument("--conf_rompi", type=float, default=None, help="ambang khusus rompi (default = --conf)")
ap.add_argument("--conf_sepatu", type=float, default=None, help="ambang khusus sepatu (default = --conf)")
ap.add_argument("--lebar", type=int, default=1280)
ap.add_argument("--tinggi", type=int, default=720)
ap.add_argument("--exposure_us", type=int, default=None, help="kosongkan = eksposur otomatis")
ap.add_argument("--gain", type=float, default=None)
ap.add_argument("--tanpa_orang", action="store_true", help="matikan deteksi orang")
ap.add_argument("--imgsz_orang", type=int, default=640, help="perbesar (mis. 960) agar orang jauh/kecil terdeteksi; FPS turun")
ap.add_argument("--tanpa_filter", action="store_true",
                help="tampilkan semua deteksi APD mentah (tanpa filter zona tubuh)")
ap.add_argument("--riwayat", type=int, default=3, help="jumlah frame untuk voting status per orang")
ap.add_argument("--jarak_lacak", type=float, default=1.0,
                help="batas pergeseran pusat kotak orang antar-frame (kali lebar kotak) agar ID tetap "
                     "walau orang berjalan; 0 = hanya pakai IoU seperti versi lama")
ap.add_argument("--fps_kamera", type=float, default=None,
                help="batasi laju kamera (mis. 5); kosongkan = bawaan kamera")
ap.add_argument("--skenario", default="siaran")
ap.add_argument("--jarak", default="")
ap.add_argument("--cahaya", default="")
ap.add_argument("--apd", default="", help="kondisi APD sebenarnya: lengkap / tanpa_helm / tanpa_rompi / tanpa_sepatu / tanpa_apd")
ap.add_argument("--lux", default="", help="nilai lux terukur dari lux meter di posisi orang")
ap.add_argument("--durasi", type=float, default=0, help="detik; program berhenti sendiri (0 = sampai Ctrl+C)")
ap.add_argument("--lux_peta", default="",
                help="lux per jarak untuk mode berpindah, mis. '9:2,6:3,3:5'. Saat berjalan, ketik 9 / 6 / 3 + Enter "
                     "ketika orang tiba di tanda, dan p + Enter ketika orang mulai berpindah")
ap.add_argument("--rekam", action="store_true", help="simpan video beranotasi (rekaman.mp4) di folder sesi")
ap.add_argument("--folder_hasil", default="hasil_uji", help="folder induk hasil; tiap sesi punya subfolder sendiri")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--jeda_snapshot", type=float, default=5.0,
                help="detik minimal antar-snapshot untuk pelanggaran yang sama")
args = ap.parse_args()
PETA_LUX = dict(p.split(":") for p in args.lux_peta.replace(" ", "").split(",") if ":" in p)
# mode berpindah dimulai dengan status "pindah" sampai jarak pertama diketik
posisi = {"jarak": "" if args.lux_peta else args.jarak, "lux": "" if args.lux_peta else args.lux}
AMBANG = {k: v for k, v in {"helm": args.conf_helm, "rompi": args.conf_rompi,
                            "sepatu": args.conf_sepatu}.items() if v is not None}

# ---------- Kamera ----------
cam = Picamera2()
cam.configure(cam.create_preview_configuration(
    main={"size": (args.lebar, args.tinggi), "format": "RGB888"}, buffer_count=2))
kontrol = {}
if args.fps_kamera:
    kontrol["FrameRate"] = args.fps_kamera
if args.exposure_us is not None:
    kontrol["ExposureTime"] = args.exposure_us
if args.gain is not None:
    kontrol["AnalogueGain"] = args.gain
if kontrol:
    cam.set_controls(kontrol)
cam.start()
time.sleep(2)

# ---------- Model ----------
print("Memuat model...")
model = YOLO(args.model)
model_orang = None if args.tanpa_orang else YOLO(args.model_orang)

# ---------- Folder hasil sesi ----------
nama_sesi = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + "".join(
    ch if ch.isalnum() or ch in "._" else "_" for ch in args.skenario)
folder_sesi = os.path.join(args.folder_hasil, nama_sesi)
folder_snap = os.path.join(folder_sesi, "snapshot")
os.makedirs(folder_snap, exist_ok=True)
with open(os.path.join(folder_sesi, "parameter.json"), "w") as f:
    json.dump(vars(args) | {"mulai": datetime.now().isoformat(timespec="seconds")}, f, indent=2)


def buka_csv(nama, kepala):
    f = open(os.path.join(folder_sesi, nama), "w", newline="")
    w = csv.writer(f)
    w.writerow(kepala)
    return f, w


f_log, log = buka_csv("log_deteksi.csv", [
    "waktu", "skenario", "jarak_m", "lux", "cahaya", "apd_aktual", "kelas_terdeteksi",
    "confidence", "bbox_xyxy", "status", "latensi_inferensi_ms", "latensi_total_ms",
    "fps", "cpu_persen", "ram_persen"])
f_fr, log_fr = buka_csv("log_frame.csv", [
    "waktu", "skenario", "jarak_m", "lux", "cahaya", "apd_aktual", "jumlah_orang",
    "conf_orang_maks", "helm", "rompi", "sepatu", "helm_stabil", "rompi_stabil",
    "sepatu_stabil", "conf_helm", "conf_rompi", "conf_sepatu", "status",
    "latensi_apd_ms", "latensi_orang_ms", "latensi_total_ms", "fps",
    "cpu_persen", "ram_persen", "suhu_c"])
f_lp, log_lp = buka_csv("log_pelanggaran.csv", [
    "waktu", "skenario", "jarak_m", "lux", "cahaya", "jumlah_orang", "jumlah_melanggar",
    "pelanggaran", "fps", "snapshot"])
path_lp = os.path.join(folder_sesi, "log_pelanggaran.csv")
pelanggaran_terakhir = {"tanda": None, "waktu": 0.0}
video = {"w": None}


def suhu_cpu():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return round(int(f.read()) / 1000, 1)
    except Exception:
        return ""


def tutupan(apd, orang):
    """Bagian luas kotak APD yang berada di dalam kotak orang (0..1)."""
    ax1, ay1, ax2, ay2 = apd
    ox1, oy1, ox2, oy2 = orang
    iw = max(0, min(ax2, ox2) - max(ax1, ox1))
    ih = max(0, min(ay2, oy2) - max(ay1, oy1))
    luas = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    return iw * ih / luas


ZONA = {"helm": (0.00, 0.40), "rompi": (0.15, 0.75), "sepatu": (0.65, 1.00)}


def di_zona(nama, apd, orang):
    """True jika pusat vertikal kotak APD berada pada zona tubuh yang wajar."""
    lo, hi = ZONA.get(nama, (0.0, 1.0))
    oy1, oy2 = orang[1], orang[3]
    tinggi = max(1e-6, oy2 - oy1)
    pusat = ((apd[1] + apd[3]) / 2 - oy1) / tinggi
    return lo <= pusat <= hi


def iou(a, b):
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    gabung = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / gabung if gabung > 0 else 0.0


class PelacakSederhana:
    """Mencocokkan orang antar-frame berdasarkan IoU agar ID tetap dan status bisa di-voting."""

    def __init__(self, riwayat=3, ambang_iou=0.3, maks_hilang=3, jarak_lacak=1.0):
        self.jejak, self.id_baru = {}, 1
        self.riwayat, self.ambang, self.maks_hilang = riwayat, ambang_iou, maks_hilang
        self.jarak_lacak = jarak_lacak

    def skor(self, kotak, lama):
        """Skor kecocokan dua kotak orang. IoU dipakai lebih dulu; jika orang berjalan sehingga
        kotaknya tidak lagi bertumpuk (FPS rendah), dipakai jarak pusat kotak relatif lebar kotak."""
        n = iou(kotak, lama)
        if n >= self.ambang:
            return 1.0 + n
        if self.jarak_lacak <= 0:
            return 0.0
        cx1, cy1 = (kotak[0] + kotak[2]) / 2, (kotak[1] + kotak[3]) / 2
        cx2, cy2 = (lama[0] + lama[2]) / 2, (lama[1] + lama[3]) / 2
        lebar = max(1.0, lama[2] - lama[0], kotak[2] - kotak[0])
        d = ((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2) ** 0.5 / lebar
        return max(0.0, 1.0 - d / self.jarak_lacak)

    def perbarui(self, kotak_list, apd_list):
        hasil, terpakai = [], set()
        for kotak, apd in zip(kotak_list, apd_list):
            pilih, terbaik = None, 0.0
            for tid, j in self.jejak.items():
                if tid in terpakai:
                    continue
                n = self.skor(kotak, j["kotak"])
                if n > terbaik:
                    pilih, terbaik = tid, n
            if pilih is None:
                pilih = self.id_baru
                self.id_baru += 1
                self.jejak[pilih] = {"kotak": kotak, "hist": deque(maxlen=self.riwayat), "hilang": 0}
            j = self.jejak[pilih]
            j["kotak"], j["hilang"] = kotak, 0
            j["hist"].append(set(apd))
            terpakai.add(pilih)
            # APD dianggap dipakai jika muncul di lebih dari separuh frame riwayat
            batas = len(j["hist"]) / 2
            stabil = {k for k in KELAS_APD if sum(k in h for h in j["hist"]) > batas}
            hasil.append((pilih, stabil))
        for tid in list(self.jejak):
            if tid not in terpakai:
                self.jejak[tid]["hilang"] += 1
                if self.jejak[tid]["hilang"] > self.maks_hilang:
                    del self.jejak[tid]
        return hasil


def _tabrakan(r1, r2):
    return not (r1[2] <= r2[0] or r2[2] <= r1[0] or r1[3] <= r2[1] or r2[3] <= r1[1])


def label_kotak(img, kotak, teks, warna, tebal=2, skala=0.6, terpakai=None):
    """Kotak + label berlatar (bentuk label Ultralytics) di ATAS kotak.
    Jika label menabrak label lain (daftar `terpakai`) atau keluar layar, label masuk ke dalam kotak."""
    x1, y1, x2, y2 = map(int, kotak)
    cv2.rectangle(img, (x1, y1), (x2, y2), warna, tebal, cv2.LINE_AA)
    (w, h), base = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, skala, 2)
    tinggi_tab = h + base + 6
    xa = min(max(0, x1 - tebal // 2), max(0, img.shape[1] - w - 8))
    ya = y1 - tinggi_tab                                   # posisi utama: di atas kotak
    rect = (xa, ya, xa + w + 8, ya + tinggi_tab)
    if ya < 0 or (terpakai and any(_tabrakan(rect, t) for t in terpakai)):
        ya = max(0, y1)                                    # cadangan: di dalam sisi atas kotak
        rect = (xa, ya, xa + w + 8, ya + tinggi_tab)
    cv2.rectangle(img, rect[:2], rect[2:], warna, -1)
    terang = sum(warna) / 3 > 170
    cv2.putText(img, teks, (xa + 4, ya + h + 3), cv2.FONT_HERSHEY_SIMPLEX, skala,
                (0, 0, 0) if terang else COLOR_WHITE, 2, cv2.LINE_AA)
    if terpakai is not None:
        terpakai.append(rect)
    return rect


def tulis_label(img, teks, x, y, warna, skala=0.7):
    """Label berlatar warna kotak + teks putih tepat di atas kotak (bentuk label Ultralytics)."""
    (w, h), base = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, skala, 2)
    y = max(y, h + base + 4)
    cv2.rectangle(img, (x, y - h - base - 4), (x + w + 6, y), warna, -1)
    cv2.putText(img, teks, (x + 3, y - base - 1), cv2.FONT_HERSHEY_SIMPLEX, skala,
                COLOR_WHITE, 2, cv2.LINE_AA)


def _rounded_rect(img, pt1, pt2, color, radius):
    x1, y1 = pt1
    x2, y2 = pt2
    cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, -1)
    cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, -1)
    cv2.ellipse(img, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, -1)
    cv2.ellipse(img, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, -1)
    cv2.ellipse(img, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, -1)
    cv2.ellipse(img, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, -1)


def draw_hud(frame, jml_orang, jml_lengkap, jml_langgar, fps, status):
    """Panel mini semi-transparan di pojok kiri atas: Orang / Lengkap / Pelanggaran / FPS."""
    x1, y1 = 16, 16
    x2, y2 = 266, 226
    overlay = frame.copy()
    _rounded_rect(overlay, (x1, y1), (x2, y2), COLOR_PANEL_BG, radius=14)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.rectangle(frame, (x1, y1 + 14), (x1 + 4, y2 - 14), COLOR_ACCENT, -1)

    cv2.putText(frame, "MONITORING APD", (x1 + 18, y1 + 24),
                cv2.FONT_HERSHEY_DUPLEX, 0.48, COLOR_ACCENT, 1, cv2.LINE_AA)
    cv2.line(frame, (x1 + 18, y1 + 32), (x2 - 14, y1 + 32), COLOR_LINE, 1, cv2.LINE_AA)

    row_y, gap = y1 + 58, 28
    # Orang
    cv2.circle(frame, (x1 + 28, row_y - 6), 5, COLOR_WHITE, -1)
    cv2.putText(frame, "Orang", (x1 + 44, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_GRAY, 1, cv2.LINE_AA)
    cv2.putText(frame, str(jml_orang), (x2 - 36, row_y), cv2.FONT_HERSHEY_DUPLEX, 0.58, COLOR_WHITE, 1, cv2.LINE_AA)
    # Lengkap
    row_y += gap
    cv2.circle(frame, (x1 + 28, row_y - 6), 5, COLOR_GREEN, -1)
    cv2.putText(frame, "APD Lengkap", (x1 + 44, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_GRAY, 1, cv2.LINE_AA)
    cv2.putText(frame, str(jml_lengkap), (x2 - 36, row_y), cv2.FONT_HERSHEY_DUPLEX, 0.58, COLOR_GREEN, 1, cv2.LINE_AA)
    # Pelanggaran
    row_y += gap
    cv2.circle(frame, (x1 + 28, row_y - 6), 5, COLOR_RED, -1)
    cv2.putText(frame, "Pelanggaran", (x1 + 44, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_GRAY, 1, cv2.LINE_AA)
    cv2.putText(frame, str(jml_langgar), (x2 - 36, row_y), cv2.FONT_HERSHEY_DUPLEX, 0.58, COLOR_RED, 1, cv2.LINE_AA)
    # separator + status + FPS
    row_y += 16
    cv2.line(frame, (x1 + 16, row_y), (x2 - 16, row_y), COLOR_LINE, 1, cv2.LINE_AA)
    row_y += 26
    warna_status = COLOR_GREEN if status == "APD Lengkap" else (COLOR_GRAY if status == "Tidak ada orang" else COLOR_RED)
    cv2.putText(frame, status, (x1 + 18, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, warna_status, 1, cv2.LINE_AA)
    row_y += 24
    cv2.putText(frame, f"FPS {fps:.2f}", (x1 + 18, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_GRAY, 1, cv2.LINE_AA)


pelacak = PelacakSederhana(riwayat=args.riwayat, jarak_lacak=args.jarak_lacak)   # dibuat setelah kelasnya didefinisikan
jpeg_terakhir = None
statistik = {"fps": [], "total_ms": [], "apd_ms": [], "orang_ms": []}
kondisi = threading.Condition()
berjalan = True


def loop_deteksi():
    global jpeg_terakhir
    psutil.cpu_percent(interval=None)
    while berjalan:
        t0 = time.perf_counter()
        frame = cam.capture_array()
        tampil = frame.copy()

        # 1. deteksi APD (model hasil pelatihan)
        r = model.predict(frame, imgsz=args.imgsz, conf=args.conf, device="cpu", verbose=False)[0]
        apd = [(int(c), r.names[int(c)], float(s), [float(v) for v in b])
               for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)]
        apd = [a for a in apd if a[2] >= AMBANG.get(a[1], args.conf)]   # ambang per kelas

        # 2. deteksi semua orang di frame
        orang, conf_orang, lat_orang = [], [], ""
        if model_orang is not None:
            ro = model_orang.predict(frame, imgsz=args.imgsz_orang, conf=args.conf_orang, classes=[0],
                                     device="cpu", verbose=False)[0]
            orang = [[float(v) for v in b] for b in ro.boxes.xyxy]
            lat_orang = round(ro.speed["inference"], 2)
            conf_orang = [float(c) for c in ro.boxes.conf]

        # 3. pasangkan APD ke orang + filter zona tubuh
        milik = [set() for _ in orang]
        apd_tampil = []                      # APD yang lolos filter (yang digambar dan dicatat)
        for cid, nama, s, b in apd:
            if model_orang is None or args.tanpa_filter:
                apd_tampil.append((cid, nama, s, b))
                if orang:
                    nilai = [tutupan(b, o) for o in orang]
                    i = max(range(len(orang)), key=lambda k: nilai[k])
                    if nilai[i] >= 0.5:
                        milik[i].add(nama)
                continue
            if not orang:
                continue                      # tidak ada orang -> APD diabaikan (meja/kursi/rompi tergantung)
            nilai = [tutupan(b, o) if di_zona(nama, b, o) else 0.0 for o in orang]
            i = max(range(len(orang)), key=lambda k: nilai[k])
            if nilai[i] >= 0.5:
                milik[i].add(nama)
                apd_tampil.append((cid, nama, s, b))

        # 3b. lacak orang + voting status
        jejak = pelacak.perbarui(orang, milik) if model_orang is not None else []

        # 4. gambar: kotak orang + label pelanggaran di atasnya, lalu APD (label pindah ke dalam kotak jika menabrak)
        semua_lengkap = len(orang) > 0
        jml_lengkap = jml_langgar = 0
        daftar_langgar = []                  # mis. "ID3:tanpa_helm+tanpa_sepatu"
        label_orang = []                     # posisi label yang sudah terpakai (hindari tumpukan)
        for o, co, (tid, stabil) in zip(orang, conf_orang, jejak):
            kurang = [k for k in KELAS_APD if k not in stabil]
            warna = HIJAU if not kurang else MERAH
            semua_lengkap &= not kurang
            jml_langgar += bool(kurang)
            if kurang:
                daftar_langgar.append(f"ID{tid}:" + "+".join("tanpa_" + k for k in kurang))
            jml_lengkap += not kurang
            teks = "APD LENGKAP" if not kurang else "PELANGGARAN: tanpa " + ", ".join(kurang)
            label_kotak(tampil, o, f"{teks} | ID {tid} | {co:.2f}", warna, tebal=3, skala=0.7,
                        terpakai=label_orang)
        for cid, nama, s, b in apd_tampil:
            label_kotak(tampil, b, f"{nama} {s:.2f}", colors(cid, True), tebal=2, terpakai=label_orang)

        if model_orang is None:   # mode tanpa orang: status per frame seperti semula
            semua_lengkap = set(KELAS_APD).issubset({n for _, n, _, _ in apd})
            jml_lengkap, jml_langgar = int(semua_lengkap), int(not semua_lengkap)
        status = "APD Lengkap" if semua_lengkap else "APD Tidak Lengkap"
        if model_orang is not None and not orang:
            status = "Tidak ada orang"

        total_ms = (time.perf_counter() - t0) * 1000
        fps = 1000 / total_ms if total_ms > 0 else 0
        cpu, ram = psutil.cpu_percent(interval=None), psutil.virtual_memory().percent
        statistik["fps"].append(fps)
        statistik["total_ms"].append(total_ms)
        statistik["apd_ms"].append(r.speed["inference"])
        if lat_orang != "":
            statistik["orang_ms"].append(lat_orang)

        draw_hud(tampil, len(orang), jml_lengkap, jml_langgar, fps, status)
        info = (f"Jarak {posisi['jarak']} m | {posisi['lux']} lux" if posisi["jarak"] else
                ("PINDAH" if args.lux_peta else ""))
        if info:
            cv2.putText(tampil, info, (16, tampil.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(tampil, info, (16, tampil.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        COLOR_WHITE, 2, cv2.LINE_AA)
        if args.rekam:
            if video["w"] is None:
                video["w"] = cv2.VideoWriter(os.path.join(folder_sesi, "rekaman.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), 1,
                                             (tampil.shape[1], tampil.shape[0]))
            video["w"].write(tampil)
        ok, buf = cv2.imencode(".jpg", tampil, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with kondisi:
                jpeg_terakhir = buf.tobytes()
                kondisi.notify_all()

        waktu = datetime.now().isoformat(timespec="milliseconds")
        umum = [waktu, args.skenario, posisi["jarak"], posisi["lux"], args.cahaya, args.apd]
        metrik = [status, round(r.speed["inference"], 2), round(total_ms, 2), round(fps, 2), cpu, ram]
        if not apd_tampil:
            log.writerow(umum + ["-", "-", "-"] + metrik)
        for _, nama, s, b in apd_tampil:
            log.writerow(umum + [nama, round(s, 3), [round(v, 1) for v in b]] + metrik)
        f_log.flush()

        # ringkasan per frame (dipakai untuk analisis jarak maksimal dan lux minimal)
        mentah = {n for _, n, _, _ in apd_tampil} if model_orang is None else set().union(*milik) if milik else set()
        stabil_all = set().union(*[st for _, st in jejak]) if jejak else (mentah if model_orang is None else set())
        conf_kls = {k: max([sc for _, n, sc, _ in apd_tampil if n == k], default="") for k in KELAS_APD}
        log_fr.writerow([waktu, args.skenario, posisi["jarak"], posisi["lux"], args.cahaya, args.apd, len(orang),
                         round(max(conf_orang), 3) if conf_orang else "",
                         *[int(k in mentah) for k in KELAS_APD], *[int(k in stabil_all) for k in KELAS_APD],
                         *[round(conf_kls[k], 3) if conf_kls[k] != "" else "" for k in KELAS_APD],
                         status, round(r.speed["inference"], 2), lat_orang, round(total_ms, 2),
                         round(fps, 2), cpu, ram, suhu_cpu()])
        f_fr.flush()

        # 5. log pelanggaran + snapshot: saat pelanggaran baru muncul/berubah,
        #    atau pelanggaran yang sama masih ada setelah --jeda_snapshot detik
        if daftar_langgar:
            tanda = tuple(sorted(daftar_langgar))
            sekarang = time.time()
            if (tanda != pelanggaran_terakhir["tanda"]
                    or sekarang - pelanggaran_terakhir["waktu"] >= args.jeda_snapshot):
                nama_snap = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3] + ".jpg"
                path_snap = os.path.join(folder_snap, nama_snap)
                cv2.imwrite(path_snap, tampil)
                log_lp.writerow([waktu, args.skenario, posisi["jarak"], posisi["lux"], args.cahaya, len(orang),
                                 jml_langgar, " ; ".join(daftar_langgar), round(fps, 2), path_snap])
                f_lp.flush()
                pelanggaran_terakhir.update(tanda=tanda, waktu=sekarang)
                print(f"[PELANGGARAN] {' ; '.join(daftar_langgar)} | snapshot {nama_snap}")
        else:
            pelanggaran_terakhir["tanda"] = None
        ringkas = [f"ID{tid}:{sorted(st)}" for tid, st in jejak] or sorted({n for _, n, _, _ in apd_tampil})
        print(f"{status} | orang: {len(orang)} | {ringkas} | FPS {fps:.2f}")

        if args.durasi > 0 and time.time() - waktu_mulai >= args.durasi:
            print(f"Durasi {args.durasi:.0f} detik tercapai, sesi selesai.")
            threading.Thread(target=srv.shutdown, daemon=True).start()
            return


PAGE = """<html><head><meta charset="utf-8"><title>Deteksi APD</title></head>
<body style="margin:0;background:#111;color:#eee;font-family:sans-serif;text-align:center">
<p>Siaran langsung deteksi APD - YOLOv8n di Raspberry Pi</p>
<img src="stream.mjpg" style="max-width:100%;height:auto"/>
</body></html>""".encode("utf-8")


class Handler(server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", len(PAGE))
            self.end_headers()
            self.wfile.write(PAGE)
        elif self.path == "/stream.mjpg":
            self.send_response(200)
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
            self.end_headers()
            try:
                while True:
                    with kondisi:
                        kondisi.wait()
                        frame = jpeg_terakhir
                    self.wfile.write(b"--FRAME\r\n")
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", len(frame))
                    self.end_headers()
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")
            except Exception:
                pass
        else:
            self.send_error(404)

    def log_message(self, *a):
        pass


class Server(socketserver.ThreadingMixIn, server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


srv = Server(("", args.port), Handler)


def baca_penanda():
    """Membaca ketikan di terminal: angka jarak (mis. 6) saat orang tiba di tanda, p saat orang berpindah."""
    while True:
        try:
            teks = input().strip().lower()
        except EOFError:
            return
        if not teks:
            continue
        if teks in ("p", "-", "pindah"):
            posisi.update(jarak="", lux="")
            print(">>> PINDAH: frame tidak dihitung sampai jarak berikutnya diketik")
            continue
        bagian = teks.replace(",", " ").split()
        jarak = bagian[0]
        lux = bagian[1] if len(bagian) > 1 else PETA_LUX.get(jarak, args.lux)
        posisi.update(jarak=jarak, lux=lux)
        print(f">>> POSISI: jarak {jarak} m, lux {lux}")


if args.lux_peta:
    threading.Thread(target=baca_penanda, daemon=True).start()
waktu_mulai = time.time()
threading.Thread(target=loop_deteksi, daemon=True).start()
try:
    print(f"Siaran deteksi berjalan. Buka di Chrome laptop: http://apd-pi.local:{args.port}")
    print(f"Hasil sesi disimpan di: {folder_sesi}")
    print("Tekan Ctrl+C untuk berhenti." + (f" Berhenti otomatis setelah {args.durasi:.0f} detik." if args.durasi > 0 else ""))
    srv.serve_forever()
except KeyboardInterrupt:
    pass
finally:
    berjalan = False
    time.sleep(2)
    cam.stop()
    for f in (f_log, f_fr, f_lp):
        f.close()
    if video["w"] is not None:
        video["w"].release()
    rata = lambda xs: sum(xs) / len(xs) if xs else 0.0
    if statistik["fps"]:
        print(f"Ringkasan sesi ({len(statistik['fps'])} frame): FPS rata-rata {rata(statistik['fps']):.2f} | "
              f"latensi total {rata(statistik['total_ms']):.0f} ms | APD {rata(statistik['apd_ms']):.0f} ms | "
              f"orang {rata(statistik['orang_ms']):.0f} ms")
    print(f"Siaran dihentikan. Hasil tersimpan di folder {folder_sesi}")
