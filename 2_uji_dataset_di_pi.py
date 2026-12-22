"""
2_uji_dataset_di_pi.py
Menguji model YOLOv8n hasil fine-tuning pada data uji, dijalankan langsung di Raspberry Pi (CPU).

Keluaran (untuk Rumusan Masalah 2):
  - hasil_akurasi.csv  : Precision, Recall, mAP50, mAP50-95 pada data uji
  - hasil_latensi.csv  : latensi per gambar (ms), CPU (%), RAM (%)
  - ringkasan di layar : rata-rata latensi, FPS, CPU, dan RAM

Cara pakai:
  python 2_uji_dataset_di_pi.py --model best.pt --data dataset/data.yaml --gambar dataset/test/images
"""
import argparse, csv, glob, os, time
import psutil
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="best.pt")
ap.add_argument("--data", default="dataset/data.yaml")
ap.add_argument("--gambar", default="dataset/test/images")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--pemanasan", type=int, default=5, help="jumlah gambar awal yang tidak dihitung")
args = ap.parse_args()

model = YOLO(args.model)

# ---------- Bagian 1: akurasi (precision, recall, mAP) ----------
print("[1/2] Menghitung akurasi pada data uji ...")
m = model.val(data=args.data, split="test", imgsz=args.imgsz, device="cpu", plots=False)
with open("hasil_akurasi.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["precision", "recall", "mAP50", "mAP50-95"])
    w.writerow([round(m.box.mp, 4), round(m.box.mr, 4), round(m.box.map50, 4), round(m.box.map, 4)])
print(f"  Precision={m.box.mp:.4f}  Recall={m.box.mr:.4f}  mAP50={m.box.map50:.4f}  mAP50-95={m.box.map:.4f}")

# ---------- Bagian 2: efisiensi (latensi, FPS, CPU, RAM) ----------
print("[2/2] Mengukur latensi, FPS, CPU, dan RAM ...")
files = sorted(f for ext in ("*.jpg", "*.jpeg", "*.png") for f in glob.glob(os.path.join(args.gambar, ext)))
if len(files) <= args.pemanasan:
    raise SystemExit("Jumlah gambar uji terlalu sedikit.")

for f in files[: args.pemanasan]:                      # pemanasan agar pengukuran stabil
    model.predict(f, imgsz=args.imgsz, device="cpu", verbose=False)

psutil.cpu_percent(interval=None)                      # inisialisasi pembacaan CPU
rows = []
for f in files[args.pemanasan:]:
    t0 = time.perf_counter()
    r = model.predict(f, imgsz=args.imgsz, device="cpu", verbose=False)[0]
    total_ms = (time.perf_counter() - t0) * 1000
    rows.append([os.path.basename(f),
                 round(r.speed["inference"], 2),       # waktu inferensi model saja (ms)
                 round(total_ms, 2),                   # total per gambar termasuk pra/pascaproses (ms)
                 psutil.cpu_percent(interval=None),
                 psutil.virtual_memory().percent,
                 len(r.boxes)])

with open("hasil_latensi.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["gambar", "latensi_inferensi_ms", "latensi_total_ms", "cpu_persen", "ram_persen", "jumlah_deteksi"])
    w.writerows(rows)

n = len(rows)
lat_inf = sum(r[1] for r in rows) / n
lat_tot = sum(r[2] for r in rows) / n
fps = n / (sum(r[2] for r in rows) / 1000)             # FPS = N_frame / T_inferensi (Persamaan 2.6)
cpu = sum(r[3] for r in rows) / n
ram = sum(r[4] for r in rows) / n
print(f"  Gambar diuji          : {n}")
print(f"  Latensi inferensi rata: {lat_inf:.1f} ms")
print(f"  Latensi total rata    : {lat_tot:.1f} ms")
print(f"  FPS                   : {fps:.2f}")
print(f"  CPU rata-rata         : {cpu:.1f} %")
print(f"  RAM rata-rata         : {ram:.1f} %")
print("Selesai. Hasil tersimpan di hasil_akurasi.csv dan hasil_latensi.csv")
