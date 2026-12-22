#!/bin/bash
# uji_berpindah.sh - satu rekaman, pekerja berpindah 9 m -> 6 m -> 4 m dalam satu kondisi cahaya.
# Jalankan 2 kali untuk setiap kondisi cahaya: APD "lengkap" dan "tanpa_helm" (APD tidak lengkap).
# Nilai lux sudah diisi dari hasil pengukuran lux meter AS803 (21 November 2026).
# Cara pakai (di SSH):  bash ~/apd/uji_berpindah.sh

# ---- Hasil pengukuran lux (ubah di sini jika diukur ulang) ----
LUX_GELAP_9=36;   LUX_GELAP_6=12;   LUX_GELAP_4=2
LUX_TERANG_9=127; LUX_TERANG_6=118; LUX_TERANG_4=18
LUX_REDUP_9="";   LUX_REDUP_6="";   LUX_REDUP_4=""    # isi setelah diukur; jika kosong akan ditanyakan
# ----------------------------------------------------------------

# ---- Model yang dipakai ----
# PyTorch: MODEL=best.pt            MODEL_ORANG=yolov8n.pt
# NCNN   : MODEL=best_ncnn_model    MODEL_ORANG=yolov8n_ncnn_model  (pakai hanya setelah disetujui pembimbing)
MODEL=best.pt
MODEL_ORANG=yolov8n.pt

cd ~/apd || exit 1
source venv/bin/activate

read -p "Kondisi cahaya (terang/redup/gelap): " CAHAYA
CAHAYA=$(echo "$CAHAYA" | tr 'A-Z' 'a-z')
if [ "$CAHAYA" = "gelap" ]; then
    L9=$LUX_GELAP_9; L6=$LUX_GELAP_6; L4=$LUX_GELAP_4
elif [ "$CAHAYA" = "terang" ]; then
    L9=$LUX_TERANG_9; L6=$LUX_TERANG_6; L4=$LUX_TERANG_4
elif [ "$CAHAYA" = "redup" ]; then
    L9=$LUX_REDUP_9; L6=$LUX_REDUP_6; L4=$LUX_REDUP_4
else
    echo "Ketik terang, redup, atau gelap."; exit 1
fi
[ -z "$L9" ] && read -p "Lux terukur di tanda 9 m: " L9
[ -z "$L6" ] && read -p "Lux terukur di tanda 6 m: " L6
[ -z "$L4" ] && read -p "Lux terukur di tanda 4 m: " L4
read -p "Kondisi APD (lengkap/tanpa_helm/tanpa_rompi/tanpa_sepatu/tanpa_apd) [lengkap]: " APD
APD=${APD:-lengkap}

echo ""
echo "Kondisi ${CAHAYA}: lux 9 m = ${L9}, 6 m = ${L6}, 4 m = ${L4}"
echo "================ CARA MENANDAI POSISI ================"
echo " Ketik 9 lalu Enter  -> saat orang SUDAH berdiri di tanda 9 m"
echo " Ketik p lalu Enter  -> saat orang MULAI berjalan ke tanda berikutnya"
echo " Ketik 6 lalu Enter  -> saat orang SUDAH berdiri di tanda 6 m"
echo " Ketik p, lalu 4     -> pindah ke 4 m"
echo " Tekan Ctrl+C        -> selesai"
echo " Di setiap tanda: pekerja berjalan PERLAHAN di sepanjang garis"
echo " selama sekitar 60 detik (sesuai Tabel 3.1 proposal)."
echo " Tampilan: http://apd-pi.local:8000"
echo "======================================================"
echo ""

python3 siaran_deteksi.py --model "$MODEL" --model_orang "$MODEL_ORANG" --conf_rompi 0.8 \
    --skenario "berpindah_${CAHAYA}_${APD}" --cahaya "$CAHAYA" --apd "$APD" \
    --lux_peta "9:${L9},6:${L6},4:${L4}" --rekam
