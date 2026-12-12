"""Z3 boy haritasının açık veride tekrarı (ön kayıt: docs/on_kayit_z3_acik.md).

Beş sabit kamera MOTChallenge dizisinde (MOT17-02, MOT17-04, MOT17-09, MOT20-01, PETS09-S2L1) 2x2 taraması (taban)
ile 2x2 + Z3 boy haritası karşılaştırılır. Z3 parametreleri kilitlidir (src/boy_haritasi.py varsayılanları); yeni
parametre ya da ayar yoktur.

Adımlar:
  1) Her dizi videosundan her round(fps / 5). kare okunur (yaklaşık 5 fps); dizi başında harita sıfırlanır.
  2) 2x2 ham tespitleri (tam kare + 4 örtüşen parça = 5 çıkarım, eşik 0,001, NMS 0,5, en çok 300) src/tespit.py
     Tespitci ile alınır. --onbellek verilirse tespitler <onbellek>/<ad>/<dizi>/<kare>.npz olarak saklanır/okunur.
  3) Z3 = src/boy_haritasi.py BoyHaritasi: yalnız geçmiş karelerin puanı >= 0,5 insanlarıyla kurulan harita; şimdiki
     karenin tespitleri haritaya puan düzeltildikten SONRA eklenir (nedensel). Ön kayıtlı koşuda nokta üst sınırı
     yoktu; bu yüzden varsayılan en_cok_nokta sınırsızdır (MOT17-04 ve PETS09-S2L1'de harita noktası 2000'i aşar).
     Teslim kod yolu (canlı akıştaki 2000 sınırı) için --en-cok-nokta 2000 verilir; çıktıya sınırın devrede olduğu
     kare sayısı (sinir_devrede_kare) da yazılır.
  4) Ölçüt: kişi düzeyi AP50 (101 nokta, IoU 0,5, puana göre açgözlü eşleşme). Hedef: MOT17/MOT20'de sınıf 1 ve
     conf = 1; MOT15 (PETS09-S2L1) tüm kutular. Yok sayılan etiketler (sınıf 2, 7, 8, 12 ve conf = 0 olan sınıf 1):
     bunlara eşleşen tespit hesaptan atılır. Etiket kutuları video çözünürlüğüne ölçeklenir.
  5) Fark Z3 - 2x2 (havuzlanmış AP), dizi bootstrap (2000 tekrar, numpy default_rng(0); tek üreteç, modeller
     verildikleri sırayla çeker) %95 GA, dizi başına fark.

Gerekenler: numpy, opencv-python (video okuma), onnxruntime (yalnız önbellekte olmayan kareler için).
Veri depoda yoktur (lisans ve indirme: docs/veri_kaynagi_acik.md). Beklenen klasörler:
  <video>/<dizi>-raw.mp4                      MOTChallenge "sequenceVideos" dosyaları
  <etiket>/**/<dizi klasörü>/seqinfo.ini      resmî etiket arşivleri (MOT15Labels, MOT17Labels, MOT20Labels);
  <etiket>/**/<dizi klasörü>/gt/gt.txt        MOT17 için <dizi>-FRCNN klasörü kullanılır

Kullanım (takım klasöründe):
  python src/analiz/z3_acik.py --model model/model.onnx --video <video klasörü> --etiket <etiket klasörü> \
      [--ad karma5_K1_best_kopya] [--onbellek <klasör>] [--cikti <klasör>]
  Birden çok model için --model ve --ad tekrarlanabilir (aynı sırayla).

Çıktılar (<cikti>, varsayılan docs/sonuclar): z3_acik.json, z3_acik_dizi.csv, z3_acik_tespitler.csv.gz
(her tespitin dizisi, kipi, puanı ve eşleşip eşleşmediği; src/analiz/bootstrap_durak.py --z3-acik bu dosyadan GA'yı
yeniden hesaplar).

Not: docs/sonuclar altındaki sayılar ön kayıtlı koşudan gelir; o koşu PyTorch ağırlıklarıyla (.pt, fp32, CPU) aynı
2x2 kurallarıyla yapıldı. Teslim kod yolu doğrulaması (model/model.onnx, ORT CPU, --en-cok-nokta 2000) 13 Aralık'ta
koşuldu; çıktıları docs/sonuclar/z3_acik_onnx/ altındadır (README → Z3 açık veri tekrarı).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import sys
from pathlib import Path

import numpy as np

TAKIM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TAKIM / "src"))
from boy_haritasi import INSAN, BoyHaritasi  # noqa: E402

# dizi adı -> (etiket klasörünün adı, MOT15 mi)
DIZILER = {"MOT17-02": ("MOT17-02-FRCNN", False), "MOT17-04": ("MOT17-04-FRCNN", False),
           "MOT17-09": ("MOT17-09-FRCNN", False), "MOT20-01": ("MOT20-01", False),
           "PETS09-S2L1": ("PETS09-S2L1", True)}
EGITIM_PX = 1280
KIPLER = (("B_2x2", "2x2"), ("Z3", "2x2+z3"))


def etiket_klasoru(kok: Path, ad: str) -> Path:
    bulunan = sorted(p.parent for p in kok.rglob("seqinfo.ini") if p.parent.name == ad and (p.parent / "gt" / "gt.txt").exists())
    if not bulunan:
        raise SystemExit(f"{ad}: {kok} altında seqinfo.ini + gt/gt.txt bulunamadı")
    return bulunan[0]


def ini(d: Path) -> dict:
    return dict(s.strip().split("=", 1) for s in (d / "seqinfo.ini").read_text().splitlines() if "=" in s)


def etiketler(d: Path, olc: float, mot15: bool) -> dict:
    """{kare: [(kutu xyxy, hedef mi)]}; hedef olmayanlar yok sayılan etiketlerdir."""
    a = np.loadtxt(d / "gt" / "gt.txt", delimiter=",", ndmin=2)
    out = {}
    for r in a:
        f = int(r[0])
        b = np.array([r[2], r[3], r[2] + r[4], r[3] + r[5]]) * olc
        hedef = True if mot15 else (int(r[7]) == 1 and int(r[6]) == 1)
        yok = False if mot15 else (int(r[7]) in (2, 7, 8, 12) or (int(r[7]) == 1 and int(r[6]) == 0))
        if hedef or yok:
            out.setdefault(f, []).append((b, hedef))
    return out


def iou(a, B):
    if not len(a) or not len(B):
        return np.zeros((len(a), len(B)))
    x0 = np.maximum(a[:, None, 0], B[None, :, 0]); y0 = np.maximum(a[:, None, 1], B[None, :, 1])
    x1 = np.minimum(a[:, None, 2], B[None, :, 2]); y1 = np.minimum(a[:, None, 3], B[None, :, 3])
    i = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    alan = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])  # noqa: E731
    return i / (alan(a)[:, None] + alan(B)[None] - i + 1e-9)


def esle(k, p, G):
    """Puana göre (kararlı) açgözlü eşleşme, IoU >= 0,5. Döndürür: sıralı puanlar, eşleşilen etiket indeksi (-1 yok)."""
    o = np.argsort(-p, kind="stable"); k, p = k[o], p[o]; g = np.full(len(p), -1)
    if len(G) and len(k):
        I = iou(k, G); kul = np.zeros(len(G), bool)
        for i in range(len(k)):
            j = np.where(~kul, I[i], -1).argmax()
            if I[i, j] >= 0.5 and not kul[j]:
                kul[j] = True; g[i] = j
    return p, g


def ap(puan, dogru, npos):
    """101 noktalı AP (COCO biçimi)."""
    if npos == 0:
        return float("nan")
    o = np.argsort(-puan, kind="stable"); tp = dogru[o]; c = np.cumsum(tp); fp = np.cumsum(1 - tp)
    rec = c / npos; pre = c / np.maximum(c + fp, 1e-9)
    for i in range(len(pre) - 2, -1, -1):
        pre[i] = max(pre[i], pre[i + 1])
    return float(np.mean([pre[rec >= t].max() if (rec >= t).any() else 0 for t in np.linspace(0, 1, 101)]))


class Dedektor:
    """Tespitci yalnız önbellekte olmayan bir kare gelince yüklenir."""

    def __init__(self, model):
        self.model, self.m = model, None

    def __call__(self, bgr):
        if self.m is None:
            if not self.model:
                raise SystemExit("önbellekte olmayan kare var; --model gerekli")
            from tespit import Tespitci
            self.m = Tespitci(self.model, None, "cpu", kip="2x2")
        k, p, s, _ = self.m._parcali_tespit(bgr, 0.001, 300, 3000)
        return k, p, s


def dizi_tespit(ded, onb, dizi, video, d):
    import cv2
    bi = ini(d); fps = float(bi["frameRate"]); adim = max(1, round(fps / 5))
    cap = cv2.VideoCapture(str(video / f"{dizi}-raw.mp4"))
    if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != int(bi["seqLength"]):
        raise SystemExit(f"{dizi}: video kare sayısı seqinfo seqLength ile aynı değil")
    if onb is not None:
        onb.mkdir(parents=True, exist_ok=True)
    L, i = [], 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        i += 1
        if (i - 1) % adim:
            continue
        f = onb / f"{i:06d}.npz" if onb is not None else None
        if f is not None and f.exists():
            r = dict(np.load(f))
        else:
            k, p, s = ded(bgr)
            r = dict(k=k, p=p, s=s, W=bgr.shape[1], H=bgr.shape[0])
            if f is not None:
                np.savez(f, **r)
        L.append((i, r))
    return L, float(L[0][1]["W"]) / float(bi["imWidth"]), adim


def degerlendir(ded, onb_kok, video, etiket, ad, en_cok_nokta=10 ** 9, diziler=None):
    kayit = {}
    for dizi, (klasor, mot15) in DIZILER.items():
        if diziler and dizi not in diziler:
            continue
        d = etiket_klasoru(etiket, klasor)
        L, olc, adim = dizi_tespit(ded, onb_kok / ad / dizi if onb_kok else None, dizi, video, d)
        G = etiketler(d, olc, mot15)
        # ön kayıtlı koşuda üst sınır yoktu (10**9); teslim kod yolu doğrulamasında --en-cok-nokta 2000
        bh = BoyHaritasi(en_cok_nokta=en_cok_nokta)
        W, H = int(L[0][1]["W"]), int(L[0][1]["H"]); bh.sifirla(W, H); kar = []; sinirli = 0
        for f, r in L:
            ins = r["s"] == INSAN
            K, P = r["k"][ins].astype(np.float32), r["p"][ins].astype(np.float32); S = np.full(len(P), INSAN)
            P3 = bh.uygula(K, P, S)
            n0 = len(bh.boy) + int(((S == INSAN) & (P >= bh.p_guc)).sum())
            bh.ekle(K, P, S)
            sinirli += n0 > len(bh.boy)  # bu karede sınır yüzünden eski nokta atıldı
            g = G.get(f, [])
            GB = np.array([x[0] for x in g], np.float32).reshape(-1, 4); hd = np.array([x[1] for x in g], bool)
            o = {}
            for kol, pp in (("B_2x2", P), ("Z3", P3)):
                ps, gi = esle(K, pp, GB)
                tut = ((gi < 0) | hd[np.maximum(gi, 0)]) if len(GB) else np.ones(len(gi), bool)
                o[kol] = (ps[tut], gi[tut] >= 0)
            kar.append((int(hd.sum()), o))
        kayit[dizi] = dict(kare=kar, adim=adim, W=W, H=H, sinirli=int(sinirli), nokta=len(bh.boy))
    return kayit


def havuz_ap(kayit, diziler, kol):
    S = [x[1][kol][0] for dz in diziler for x in kayit[dz]["kare"]]
    T = [x[1][kol][1] for dz in diziler for x in kayit[dz]["kare"]]
    return ap(np.concatenate(S), np.concatenate(T).astype(float), sum(x[0] for dz in diziler for x in kayit[dz]["kare"]))


def rapor(kayit, rng, n_boot=2000):
    dz = list(kayit)
    b0, z0 = havuz_ap(kayit, dz, "B_2x2"), havuz_ap(kayit, dz, "Z3")
    bs = []
    for _ in range(n_boot):
        s = list(rng.choice(dz, len(dz)))
        bs.append(havuz_ap(kayit, s, "Z3") - havuz_ap(kayit, s, "B_2x2"))
    rr = dict(B_2x2=round(b0, 4), Z3=round(z0, 4), fark=round(z0 - b0, 4),
              GA95=np.round(np.percentile(bs, [2.5, 97.5]), 4).tolist(), dizi={})
    arti = 0
    for d in dz:
        k = kayit[d]; b, z = havuz_ap(kayit, [d], "B_2x2"), havuz_ap(kayit, [d], "Z3"); arti += z > b
        rr["dizi"][d] = dict(B_2x2=round(b, 4), Z3=round(z, 4), fark=round(z - b, 4), kare=len(k["kare"]),
                             gt=sum(x[0] for x in k["kare"]), adim=k["adim"], bakilan=f"{k['W']}x{k['H']}",
                             sinirli_kare=k["sinirli"])
    rr["dizi_arti"] = f"{arti}/{len(dz)}"
    return rr


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--model", action="append", default=[], help="ONNX model (önbellek tamsa gerekmez)")
    a.add_argument("--ad", action="append", default=[], help="model adı (önbellek alt klasörü ve çıktı satırı)")
    a.add_argument("--video", required=True, type=Path)
    a.add_argument("--etiket", required=True, type=Path)
    a.add_argument("--onbellek", type=Path, default=None)
    a.add_argument("--cikti", type=Path, default=TAKIM / "docs" / "sonuclar")
    a.add_argument("--en-cok-nokta", type=int, default=10 ** 9,
                   help="Z3 haritasının nokta üst sınırı. Varsayılan sınırsız (ön kayıtlı koşu); teslim kod yolu "
                        "(src/boy_haritasi.py varsayılanı, canlı akış) için 2000")
    a.add_argument("--dizi", action="append", default=[], help="yalnız bu diziler (tekrarlanabilir; varsayılan beşi)")
    g = a.parse_args()
    adlar = g.ad or [Path(m).stem for m in g.model]
    if not adlar:
        raise SystemExit("--model ya da --ad gerekli")
    modeller = g.model + [""] * (len(adlar) - len(g.model))
    tum, satir, tesp = {}, [], []
    rng = np.random.default_rng(0)  # ön kayıtlı koşudaki gibi tek üreteç, modeller sırayla çeker
    for ad, model in zip(adlar, modeller):
        kayit = degerlendir(Dedektor(model), g.onbellek, g.video, g.etiket, ad, g.en_cok_nokta, g.dizi)
        rr = rapor(kayit, rng); tum[ad] = rr
        print(ad, json.dumps({k: v for k, v in rr.items() if k != "dizi"}, ensure_ascii=False))
        for d, v in rr["dizi"].items():
            print("   ", d, v)
            satir.append(dict(model=ad, dizi=d, kare=v["kare"], kare_adimi=v["adim"], gt_kisi=v["gt"],
                              bakilan_px=v["bakilan"], egitim_px=EGITIM_PX, B_2x2_AP50=v["B_2x2"], Z3_AP50=v["Z3"],
                              fark=v["fark"]))
            if g.en_cok_nokta < 10 ** 9:
                satir[-1].update(en_cok_nokta=g.en_cok_nokta, sinir_devrede_kare=v["sinirli_kare"])
            for kol, kip in KIPLER:
                for _, o in kayit[d]["kare"]:
                    for p, e in zip(*o[kol]):
                        tesp.append((ad, d, kip, f"{float(p):.9g}", int(e)))
    g.cikti.mkdir(parents=True, exist_ok=True)
    (g.cikti / "z3_acik.json").write_text(json.dumps(tum, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    with open(g.cikti / "z3_acik_dizi.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(satir[0]), lineterminator="\n"); w.writeheader(); w.writerows(satir)
    with gzip.GzipFile(g.cikti / "z3_acik_tespitler.csv.gz", "wb", mtime=0) as gz, \
            io.TextIOWrapper(gz, encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n"); w.writerow(("model", "dizi", "kip", "puan", "eslesti")); w.writerows(tesp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
