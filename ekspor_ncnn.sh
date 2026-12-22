#!/bin/bash
# ekspor_ncnn.sh - mengubah best.pt dan yolov8n.pt ke format NCNN (FP32, TANPA kuantisasi).
# Bobot model tidak diubah; hanya format penyimpanan dan mesin inferensinya yang diganti
# ke NCNN, yang dirancang untuk CPU ARM seperti Raspberry Pi.
# Jalankan SEKALI saja. Raspberry Pi harus tersambung internet, karena Ultralytics
# akan memasang paket ncnn secara otomatis pada ekspor pertama.
# Cara pakai (di SSH):  bash ~/apd/ekspor_ncnn.sh
cd ~/apd || exit 1
source venv/bin/activate

echo "===== Ekspor model APD (best.pt) ====="
yolo export model=best.pt format=ncnn imgsz=640 || exit 1

echo ""
echo "===== Ekspor model orang (yolov8n.pt) ====="
yolo export model=yolov8n.pt format=ncnn imgsz=640 || exit 1

echo ""
echo "Selesai. Folder baru:"
ls -d *_ncnn_model
