#!/bin/bash
# uji.sh - menjalankan satu sesi pengujian skenario (jarak x lux) di Raspberry Pi.
# Cara pakai (di SSH):  bash ~/apd/uji.sh
# ---- Model yang dipakai ----
# PyTorch: MODEL=best.pt            MODEL_ORANG=yolov8n.pt
# NCNN   : MODEL=best_ncnn_model    MODEL_ORANG=yolov8n_ncnn_model  (pakai hanya setelah disetujui pembimbing)
MODEL=best.pt
MODEL_ORANG=yolov8n.pt

cd ~/apd || exit 1
source venv/bin/activate

read -p "Jarak orang ke kamera (meter, contoh 3): " JARAK
read -p "Nilai lux dari lux meter (contoh 250): " LUX
read -p "Kondisi cahaya (terang/redup/gelap): " CAHAYA
read -p "Kondisi APD (lengkap/tanpa_helm/tanpa_rompi/tanpa_sepatu/tanpa_apd) [lengkap]: " APD
APD=${APD:-lengkap}
read -p "Durasi rekam (detik) [60]: " DURASI
DURASI=${DURASI:-60}

SKENARIO="J${JARAK}_L${LUX}_${CAHAYA}_${APD}"
echo "Mulai sesi ${SKENARIO} selama ${DURASI} detik. Buka http://apd-pi.local:8000 untuk melihat."
python3 siaran_deteksi.py --model "$MODEL" --model_orang "$MODEL_ORANG" --conf_rompi 0.8 \
    --skenario "$SKENARIO" --jarak "$JARAK" --lux "$LUX" --cahaya "$CAHAYA" \
    --apd "$APD" --durasi "$DURASI"
