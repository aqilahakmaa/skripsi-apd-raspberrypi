"""
analisis_uji.py
Mengolah hasil pengujian ketahanan (folder hasil_uji/ dari siaran_deteksi.py) untuk
Rumusan Masalah 3: ketahanan deteksi terhadap variasi jarak dan tingkat pencahayaan.

Ground truth tiap frame diambil dari kondisi APD sebenarnya yang dicatat saat pengujian
(--apd: lengkap / tanpa_helm / tanpa_rompi / tanpa_sepatu / tanpa_apd), karena dalam satu
skenario hanya ada satu pekerja dengan kondisi APD yang diketahui. Untuk setiap kelas
(helm, rompi, sepatu) dihitung per frame:
    TP = dipakai dan terdeteksi      FN = dipakai tetapi tidak terdeteksi
    FP = tidak dipakai tetapi terdeteksi   TN = tidak dipakai dan tidak terdeteksi
lalu precision, recall, dan F1-score per skenario (jarak x pencahayaan).
Frame saat pekerja berpindah (jarak kosong) tidak dihitung.

Batas kondisi yang masih dapat ditangani sistem:
    jarak maksimal  = jarak terjauh dengan F1 rerata >= --ambang, per kondisi pencahayaan
    lux minimal     = lux terendah dengan F1 rerata >= --ambang, per jarak
Penurunan kinerja dihitung terhadap kondisi acuan (--acuan_jarak, --acuan_cahaya),
default 4 m terang (titik terdekat).

Hanya memakai pustaka bawaan Python + matplotlib (bisa di Raspberry Pi, laptop, atau Colab):
    python3 analisis_uji.py --folder hasil_uji --ambang 0.8

Keluaran (folder --keluar, default "analisis"):
  tabel_skenario.csv        -> per jarak x pencahayaan: lux, P/R/F1 per kelas, F1 rerata,
                               status benar, penurunan F1 terhadap acuan, FPS, latensi, CPU, RAM, suhu
  ringkasan_per_segmen.csv  -> per sesi x jarak (rincian, termasuk kondisi APD)
  batas_kondisi.csv         -> jarak maksimal per pencahayaan dan lux minimal per jarak
  grafik_jarak.png          -> F1 rerata terhadap jarak, satu garis per pencahayaan
  grafik_lux.png            -> F1 rerata terhadap lux, satu garis per jarak
"""
import argparse, csv, glob, os
from collections import defaultdict

KELAS = ["helm", "rompi", "sepatu"]


def angka(x):
    try:
        return float(str(x).replace(",", "."))
    except (TypeError, ValueError):
        return None


def rerata(nilai):
    nilai = [v for v in nilai if v is not None]
    return round(sum(nilai) / len(nilai), 2) if nilai else ""


def bagi(a, b):
    return round(a / b, 3) if b else ""


def apd_diharapkan(apd_aktual):
    a = (apd_aktual or "").strip().lower()
    if a in ("", "lengkap"):
        return set(KELAS)
    if a == "tanpa_apd":
        return set()
    if a.startswith("tanpa_"):
        return set(KELAS) - set(a[len("tanpa_"):].split("_"))
    return set(KELAS)


def baca_segmen(folder, lewati, semua):
    """Kembalikan daftar segmen: frame satu sesi pada satu posisi jarak."""
    segmen = []
    for path in sorted(glob.glob(os.path.join(folder, "*", "log_frame.csv"))):
        with open(path, newline="") as f:
            baris = list(csv.DictReader(f))
        kelompok = defaultdict(list)
        urutan = []
        for b in baris:
            if not (b["jarak_m"] or "").strip():
                continue                      # sedang berpindah
            if not semua and b["skenario"] == "siaran":
                continue
            kunci = (b["jarak_m"], b["lux"], b["apd_aktual"])
            if kunci not in kelompok:
                urutan.append(kunci)
            kelompok[kunci].append(b)
        for k in urutan:
            frame = kelompok[k][lewati:]
            if frame:
                segmen.append({"sesi": os.path.basename(os.path.dirname(path)), "frame": frame})
    return segmen


def label_cahaya(b):
    return (b["cahaya"] or "").strip().lower() or "tanpa_label"


def hitung(frame):
    """Hitung metrik dari kumpulan frame (boleh campuran APD lengkap dan tidak lengkap)."""
    n = len(frame)
    m = {"jumlah_frame": n}
    konf = {k: [0, 0, 0, 0] for k in KELAS}   # TP, FP, FN, TN
    benar = orang = 0
    for b in frame:
        harap = apd_diharapkan(b["apd_aktual"])
        ada = int(b["jumlah_orang"] or 0) > 0
        orang += ada
        for k in KELAS:
            dipakai, terdeteksi = k in harap, b[k] == "1"
            konf[k][0 if dipakai and terdeteksi else 1 if terdeteksi else 2 if dipakai else 3] += 1
        benar += ada and all((b[f"{k}_stabil"] == "1") == (k in harap) for k in KELAS)
    m["orang_terdeteksi_persen"] = round(100 * orang / n, 1)
    f1s = []
    for k in KELAS:
        tp, fp, fn, _ = konf[k]
        p, r = bagi(tp, tp + fp), bagi(tp, tp + fn)
        f1 = round(2 * p * r / (p + r), 3) if p != "" and r != "" and (p + r) > 0 else (0.0 if tp + fn else "")
        m[f"precision_{k}"], m[f"recall_{k}"], m[f"f1_{k}"] = p, r, f1
        if f1 != "":
            f1s.append(f1)
    m["f1_rerata"] = round(sum(f1s) / len(f1s), 3) if f1s else ""
    m["status_benar_persen"] = round(100 * benar / n, 1)
    m["fps_rerata"] = rerata([angka(b["fps"]) for b in frame])
    m["latensi_total_ms_rerata"] = rerata([angka(b["latensi_total_ms"]) for b in frame])
    m["latensi_apd_ms_rerata"] = rerata([angka(b["latensi_apd_ms"]) for b in frame])
    m["cpu_persen_rerata"] = rerata([angka(b["cpu_persen"]) for b in frame])
    m["ram_persen_rerata"] = rerata([angka(b["ram_persen"]) for b in frame])
    suhu = [angka(b["suhu_c"]) for b in frame if angka(b["suhu_c"]) is not None]
    m["suhu_c_maks"] = max(suhu) if suhu else ""
    return m


def tulis_csv(path, baris):
    if not baris:
        return
    kolom = []
    for b in baris:
        kolom += [k for k in b if k not in kolom]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=kolom)
        w.writeheader()
        w.writerows(baris)


def gambar_garis(seri, judul, label_x, label_y, path, ambang):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    warna = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]   # urutan tetap
    penanda = ["o", "s", "^", "D", "v", "P"]
    gaya = ["-", "--", "-.", ":", "-", "--"]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    for i, (nama, titik) in enumerate(seri.items()):
        titik = sorted(t for t in titik if t[1] != "")
        if not titik:
            continue
        ax.plot([t[0] for t in titik], [t[1] for t in titik], color=warna[i % 6],
                marker=penanda[i % 6], linestyle=gaya[i % 6], linewidth=2, markersize=7, label=str(nama))
    ax.axhline(ambang, color="#6b6a66", linestyle=(0, (4, 3)), linewidth=1)
    ax.text(ax.get_xlim()[1], ambang + 0.015, f"ambang {ambang:g}", ha="right", va="bottom",
            fontsize=8, color="#6b6a66")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(label_x)
    ax.set_ylabel(label_y)
    ax.set_title(judul, fontsize=11)
    ax.grid(True, color="#e6e5e0", linewidth=0.8)
    for sisi in ("top", "right"):
        ax.spines[sisi].set_visible(False)
    if len(seri) > 1:
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="hasil_uji")
    ap.add_argument("--keluar", default="analisis")
    ap.add_argument("--ambang", type=float, default=0.8, help="batas F1 rerata 'bekerja dengan baik' (0-1)")
    ap.add_argument("--lewati", type=int, default=2, help="frame awal tiap posisi yang dibuang")
    ap.add_argument("--acuan_jarak", type=float, default=4)
    ap.add_argument("--acuan_cahaya", default="terang")
    ap.add_argument("--semua", action="store_true", help="ikutkan sesi demo (skenario 'siaran')")
    args = ap.parse_args()

    segmen = baca_segmen(args.folder, args.lewati, args.semua)
    if not segmen:
        print(f"Tidak ada data pengujian di {args.folder}/*/log_frame.csv")
        return
    os.makedirs(args.keluar, exist_ok=True)

    # rincian per segmen
    rincian = []
    for s in segmen:
        b0 = s["frame"][0]
        rincian.append({"sesi": s["sesi"], "cahaya": label_cahaya(b0), "jarak_m": angka(b0["jarak_m"]),
                        "lux": angka(b0["lux"]), "apd_aktual": b0["apd_aktual"] or "lengkap"} | hitung(s["frame"]))
    tulis_csv(os.path.join(args.keluar, "ringkasan_per_segmen.csv"), rincian)

    # gabungkan per skenario jarak x pencahayaan (APD lengkap + tidak lengkap)
    per_skenario = defaultdict(list)
    for s in segmen:
        b0 = s["frame"][0]
        per_skenario[(label_cahaya(b0), angka(b0["jarak_m"]))] += s["frame"]
    tabel = []
    for (cahaya, jarak), frame in per_skenario.items():
        apd = sorted({(b["apd_aktual"] or "lengkap") for b in frame})
        tabel.append({"cahaya": cahaya, "jarak_m": jarak, "lux_rerata": rerata([angka(b["lux"]) for b in frame]),
                      "kondisi_apd_diuji": " ; ".join(apd)} | hitung(frame))
    tabel.sort(key=lambda t: (t["cahaya"], t["jarak_m"] or 0))
    acuan = next((t for t in tabel if t["cahaya"] == args.acuan_cahaya.lower()
                  and t["jarak_m"] == args.acuan_jarak), None)
    for t in tabel:
        t["penurunan_f1_dari_acuan"] = (round(acuan["f1_rerata"] - t["f1_rerata"], 3)
                                       if acuan and acuan["f1_rerata"] != "" and t["f1_rerata"] != "" else "")
    tulis_csv(os.path.join(args.keluar, "tabel_skenario.csv"), tabel)

    # batas kondisi
    lolos = lambda t: t["f1_rerata"] != "" and t["f1_rerata"] >= args.ambang
    batas = []
    for cahaya in sorted({t["cahaya"] for t in tabel}):
        baris = [t for t in tabel if t["cahaya"] == cahaya]
        ok = [t["jarak_m"] for t in baris if lolos(t)]
        batas.append({"jenis": "jarak maksimal", "kondisi": cahaya,
                      "nilai": f"{max(ok):g} m" if ok else "tidak ada yang memenuhi ambang",
                      "diuji": " ; ".join(f"{t['jarak_m']:g} m ({t['lux_rerata']} lux)" for t in baris)})
    for jarak in sorted({t["jarak_m"] for t in tabel}):
        baris = [t for t in tabel if t["jarak_m"] == jarak and t["lux_rerata"] != ""]
        ok = [t["lux_rerata"] for t in baris if lolos(t)]
        batas.append({"jenis": "lux minimal", "kondisi": f"{jarak:g} m",
                      "nilai": f"{min(ok):g} lux" if ok else "tidak ada yang memenuhi ambang",
                      "diuji": " ; ".join(f"{t['lux_rerata']} lux ({t['cahaya']})" for t in baris)})
    for b in batas:
        b["ambang_f1"] = args.ambang
    tulis_csv(os.path.join(args.keluar, "batas_kondisi.csv"), batas)

    try:
        gambar_garis({c: [(t["jarak_m"], t["f1_rerata"]) for t in tabel if t["cahaya"] == c]
                      for c in sorted({t["cahaya"] for t in tabel})},
                     "F1-score rerata terhadap jarak", "Jarak pekerja ke kamera (m)", "F1-score rerata",
                     os.path.join(args.keluar, "grafik_jarak.png"), args.ambang)
        gambar_garis({f"{j:g} m": [(t["lux_rerata"], t["f1_rerata"]) for t in tabel
                                    if t["jarak_m"] == j and t["lux_rerata"] != ""]
                      for j in sorted({t["jarak_m"] for t in tabel})},
                     "F1-score rerata terhadap intensitas cahaya", "Intensitas cahaya (lux)", "F1-score rerata",
                     os.path.join(args.keluar, "grafik_lux.png"), args.ambang)
    except ImportError:
        print("matplotlib tidak tersedia, grafik dilewati.")

    print(f"{len(segmen)} segmen, {len(tabel)} skenario diolah. Hasil di folder '{args.keluar}':")
    for t in tabel:
        print(f"  {t['cahaya']:>8} {t['jarak_m']:g} m ({t['lux_rerata']} lux): F1 rerata {t['f1_rerata']}, "
              f"status benar {t['status_benar_persen']}%, FPS {t['fps_rerata']}")
    for b in batas:
        print(f"  {b['jenis']} ({b['kondisi']}): {b['nilai']}")


if __name__ == "__main__":
    main()
