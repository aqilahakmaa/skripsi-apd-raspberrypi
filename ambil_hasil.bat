@echo off
REM ambil_hasil.bat - menyalin semua hasil pengujian dari Raspberry Pi ke laptop.
REM Klik dua kali file ini. Password Raspberry Pi diminta dua kali.
set PI=aqil@apd-pi.local
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmm"') do set STAMP=%%i
set TUJUAN=D:\SKRIPSYIT\hasil\Data\hasil_uji_%STAMP%
mkdir "%TUJUAN%"

echo [1/3] Mengemas hasil di Raspberry Pi...
ssh -4 %PI% "cd ~/apd && ls -d hasil_uji analisis log_apd log_deteksi.csv 2>/dev/null | xargs tar czf hasil_paket.tgz"

echo [2/3] Menyalin ke laptop...
scp -4 %PI%:~/apd/hasil_paket.tgz "%TUJUAN%\"

echo [3/3] Membuka paket...
tar -xzf "%TUJUAN%\hasil_paket.tgz" -C "%TUJUAN%"
del "%TUJUAN%\hasil_paket.tgz"

echo Selesai. Hasil ada di %TUJUAN%
explorer "%TUJUAN%"
pause
