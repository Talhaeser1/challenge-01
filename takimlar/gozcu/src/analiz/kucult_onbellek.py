"""Z3 küçültme ölçümünün tespit önbelleği: kart geometrisini taklit eden 2x2 (ön kayıt EK v9.19; docs/z3_kucultme.md).

Teslim modeli (model/model.onnx) ONNX Runtime CPU'da (fp32) çalışır. Kart: 3280x1845 kare tam kare model girişinde
x0,390, 2x2 parça (örtüşme 0,2; 1822x1025) x0,702 küçülür. Teslim kodu her pencereyi 1280x736'yı dolduracak şekilde
ölçeklediği için MOT karesi kart ölçeğine ancak ölçek SABİTLENEREK getirilir: pencere özgün ızgarada kesilir, sabit
ölçekle küçültülür (INTER_AREA; büyütme gerekirse INTER_LINEAR), 1280x736 gri (114) tuvalin ortasına konur (teslim
harf_kutusu ile aynı yerleşim kuralı), çıktı özgün ızgaraya geri ölçeklenir.

Koşullar (özgün ızgaraya göre ölçek; parça/tam oranı kartla aynı 0,702/0,390):
  K1 "kart oranı":  tam s_f = 0,390, parça s_t = 0,702.
  K2 "küçük insan": dizi başına s_f = 16 / (hedef etiket boyu ortancası, özgün px), s_t = s_f * 0,702 / 0,390.
                    Ölçek yalnız ETİKET boy istatistiğinden hesaplanır; tespit sonucu görülmeden.
Birleştirme teslimle aynı (src/tespit.py Tespitci._birlestir): parça kenar süzmesi (kart: 2 özgün px = 1,40 giriş px ->
burada 1,40 / s_t özgün px), en çok 3000 aday, sınıf bazında NMS IoU 0,5, en çok 300, kareye kırpma; eşik 0,001.
Kare adımı round(fps / 5) (src/analiz/z3_acik.py ile aynı).

Yalnız MOT/PETS önbelleğini üretir. Kendi sabit kamera videomuzun önbelleği kişisel veri nedeniyle depo dışındadır
(docs/kisisel_veri.md); z3_kucultme_olc.py o kolu yalnız --kendi ile önbellek verilirse koşar.

Veri depoda yoktur (lisans ve indirme: docs/veri_kaynagi_acik.md); düzen z3_acik.py ile aynı:
  <video>/<dizi>-raw.mp4                      MOTChallenge "sequenceVideos" (MOT 960x540 = özgünün yarısı; PETS 768x576)
  <etiket>/**/<dizi klasörü>/seqinfo.ini      resmî etiket arşivleri (MOT15Labels, MOT17Labels, MOT20Labels)
  <etiket>/**/<dizi klasörü>/gt/gt.txt        MOT17 için <dizi>-FRCNN klasörü

Çıktı: <onbellek>/<K1|K2>/<dizi>/<kare:06d>.npz; her npz: k (xyxy, özgün ızgara), p (puan), s (sınıf; 1 = insan),
W, H, sf, st. Var olan npz atlanır (kesilen koşu kaldığı yerden sürer).

Kullanım (takım klasöründe):
  python src/analiz/kucult_onbellek.py --video <video klasörü> --etiket <etiket klasörü> --onbellek <klasör>
      [--model model/model.onnx] [--kosul K1 --kosul K2] [--dizi MOT20-01] [--en-cok-kare N]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

TAKIM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TAKIM / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from z3_acik import DIZILER, etiket_klasoru, ini  # noqa: E402

SF_KART, ST_KART = 0.390, 0.702
ESIK, EN_COK, ON_SINIR, NMS_IOU, KENAR_GIRIS = 0.001, 300, 3000, 0.5, 1.40


def ortanca_boy(d: Path, mot15: bool) -> float:
    a = np.loadtxt(d / "gt" / "gt.txt", delimiter=",", ndmin=2)
    if not mot15:
        a = a[(a[:, 7] == 1) & (a[:, 6] == 1)]
    return float(np.median(a[:, 5]))


def olcekler(kosul: str, d: Path, mot15: bool):
    if kosul == "K1":
        return SF_KART, ST_KART
    sf = 16.0 / ortanca_boy(d, mot15)
    return sf, sf * ST_KART / SF_KART


def izgara(w, h, n=2, o=0.2):
    """Teslim Tespitci._parca_pencereleri ile aynı n x n örtüşen parça (özgün ızgara)."""
    pw, ph = w / (n - (n - 1) * o), h / (n - (n - 1) * o); out = []
    for i in range(n):
        for j in range(n):
            x0, y0 = int(round(j * pw * (1 - o))), int(round(i * ph * (1 - o)))
            out.append((x0, y0, min(w, int(round(x0 + pw))), min(h, int(round(y0 + ph)))))
    return out


def pencere(T, td, img, u, x0, y0, x1, y1, s):
    """img: kaynak kare (özgün * u); (x0..y1): özgün ızgara; s: özgün -> giriş ölçeği. Döner: özgün ızgarada kutular."""
    import cv2
    par = img[int(round(y0 * u)):int(round(y1 * u)), int(round(x0 * u)):int(round(x1 * u))]
    yw, yh = int(round((x1 - x0) * s)), int(round((y1 - y0) * s))
    assert yw <= td.gen and yh <= td.yuk, "pencere model girişine sığmıyor"
    kucuk = cv2.resize(par, (yw, yh), interpolation=cv2.INTER_AREA if yw < par.shape[1] else cv2.INTER_LINEAR)
    sol, ust = int(round((td.gen - yw) / 2 - 0.1)), int(round((td.yuk - yh) / 2 - 0.1))
    tuval = np.full((td.yuk, td.gen, 3), T.DOLGU, np.uint8); tuval[ust:ust + yh, sol:sol + yw] = kucuk
    k, p, c = T.coz(td.calistir(T.tensore(tuval)), td.adimlar, ESIK)
    if len(k):
        k[:, [0, 2]] = (k[:, [0, 2]] - sol) / s + x0; k[:, [1, 3]] = (k[:, [1, 3]] - ust) / s + y0
    return k, p, c


def kare_tespit(T, td, img, u, W, H, sf, st):
    parcalar = [pencere(T, td, img, u, 0, 0, W, H, sf)]; kenar = KENAR_GIRIS / st
    for x0, y0, x1, y1 in izgara(W, H):
        k, p, c = pencere(T, td, img, u, x0, y0, x1, y1, st)
        if len(k):
            ic = (((k[:, 0] > x0 + kenar) | (x0 == 0)) & ((k[:, 2] < x1 - kenar) | (x1 == W)) &
                  ((k[:, 1] > y0 + kenar) | (y0 == 0)) & ((k[:, 3] < y1 - kenar) | (y1 == H)))
            k, p, c = k[ic], p[ic], c[ic]
        parcalar.append((k, p, c))
    return T.Tespitci._birlestir(parcalar, W, H, EN_COK, ON_SINIR, NMS_IOU)


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--video", required=True, type=Path, help="<dizi>-raw.mp4 dosyalarının klasörü")
    a.add_argument("--etiket", required=True, type=Path, help="MOTChallenge etiket arşivlerinin kökü")
    a.add_argument("--onbellek", required=True, type=Path, help="çıktı kökü (K1/ ve K2/ alt klasörleri)")
    a.add_argument("--model", type=Path, default=TAKIM / "model" / "model.onnx")
    a.add_argument("--kosul", action="append", choices=("K1", "K2"), default=[], help="varsayılan ikisi")
    a.add_argument("--dizi", action="append", choices=list(DIZILER), default=[], help="varsayılan beşi")
    a.add_argument("--en-cok-kare", type=int, default=0, help="dizi başına en çok bu kadar örnek kare (0 = tümü)")
    g = a.parse_args()
    import cv2
    import tespit as T
    td = T.Tespitci(str(g.model), None, "cpu", kip="tam"); t0 = time.time()
    for kosul in g.kosul or ["K1", "K2"]:
        for dz in g.dizi or list(DIZILER):
            klasor, mot15 = DIZILER[dz]
            d = etiket_klasoru(g.etiket, klasor); bi = ini(d); W, H = int(bi["imWidth"]), int(bi["imHeight"])
            sf, st = olcekler(kosul, d, mot15)
            o = g.onbellek / kosul / dz; o.mkdir(parents=True, exist_ok=True)
            adim = max(1, round(float(bi["frameRate"]) / 5))
            cap = cv2.VideoCapture(str(g.video / f"{dz}-raw.mp4"))
            if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != int(bi["seqLength"]):
                raise SystemExit(f"{dz}: video kare sayısı seqinfo seqLength ile aynı değil")
            i = n = orn = 0
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                i += 1
                if (i - 1) % adim:
                    continue
                orn += 1
                if g.en_cok_kare and orn > g.en_cok_kare:
                    break
                f = o / f"{i:06d}.npz"
                if f.exists():
                    continue
                k, p, c = kare_tespit(T, td, img, img.shape[1] / W, W, H, sf, st)
                np.savez(f, k=k.astype(np.float32), p=p.astype(np.float32), s=c.astype(np.int8), W=W, H=H, sf=sf, st=st)
                n += 1
            print(kosul, dz, f"s_f={sf:.4f} s_t={st:.4f}", n, "yeni kare", f"{time.time() - t0:.0f}s", flush=True)
    print("BITTI", f"{time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
