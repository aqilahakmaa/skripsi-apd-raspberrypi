#!/bin/bash
# tes_fps.sh - membandingkan kecepatan sistem: model PyTorch (best.pt) vs NCNN (best_ncnn_model).
# Selama tes, satu orang BERJALAN NORMAL bolak-balik di depan kamera sekitar jarak 4-6 m
# memakai APD lengkap, supaya terlihat apakah kotak dan status mengikuti orang yang bergerak.
# Jalankan ekspor_ncnn.sh dulu (sekali) sebelum tes ini.
# Cara pakai (di SSH):  bash ~/apd/tes_fps.sh
cd ~/apd || exit 1
source venv/bin/activate

DURASI=30

echo ""
echo "===== Tes 1: PyTorch (best.pt + yolov8n.pt) selama $DURASI detik ====="
python3 siaran_deteksi.py --model best.pt --model_orang yolov8n.pt --conf_rompi 0.8 \
    --skenario "tesfps_pytorch" --durasi "$DURASI"
sleep 3

if [ -d best_ncnn_model ] && [ -d yolov8n_ncnn_model ]; then
    echo ""
    echo "===== Tes 2: NCNN (best_ncnn_model + yolov8n_ncnn_model) selama $DURASI detik ====="
    python3 siaran_deteksi.py --model best_ncnn_model --model_orang yolov8n_ncnn_model --conf_rompi 0.8 \
        --skenario "tesfps_ncnn" --durasi "$DURASI"
else
    echo "Folder NCNN belum ada, jalankan dulu: bash ~/apd/ekspor_ncnn.sh"
fi

echo ""
echo "===== RINGKASAN (sesi terbaru per format) ====="
python3 - <<'PY'
import csv, glob, os
print(f"{'format':>8} {'FPS':>6} {'total_ms':>9} {'APD_ms':>7} {'orang_ms':>9} {'orang_ada':>9} {'lengkap':>8} {'suhu_maks':>9}")
for fmt in ("pytorch", "ncnn"):
    folder = sorted(glob.glob(f"hasil_uji/*_tesfps_{fmt}"))
    if not folder:
        continue
    with open(os.path.join(folder[-1], "log_frame.csv")) as f:
        baris = list(csv.DictReader(f))
    if not baris:
        continue
    def rata(k):
        v = [float(b[k]) for b in baris if b[k] != ""]
        return sum(v) / len(v) if v else 0.0
    ada = [b for b in baris if int(b["jumlah_orang"]) > 0]
    ada_orang = 100 * len(ada) / len(baris)
    lengkap = 100 * sum(b["status"] == "APD Lengkap" for b in ada) / max(1, len(ada))
    suhu = max((float(b["suhu_c"]) for b in baris if b["suhu_c"] != ""), default=0)
    print(f"{fmt:>8} {rata('fps'):>6.2f} {rata('latensi_total_ms'):>9.0f} {rata('latensi_apd_ms'):>7.0f} "
          f"{rata('latensi_orang_ms'):>9.0f} {ada_orang:>8.0f}% {lengkap:>7.0f}% {suhu:>9.1f}")
PY
