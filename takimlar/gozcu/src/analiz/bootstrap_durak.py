"""Z3 kilitli TEST sonucunu docs/sonuclar/ CSV'lerinden yeniden hesaplar: AP@0.5, Z3 - 2x2 farkı, durak düzeyinde
küme bootstrap ile %95 güven aralığı, durak başına fark. Görüntü gerekmez; yalnız numpy.

Girdiler (görüntüsüz; video adları yerine durak 1..6):
  docs/sonuclar/z3_test_tespitler.csv  kip, durak, kare, puan, eslesti (1 = bir kişiye IoU>=0,5 ile eşleşti,
                                        0 = yanlış alarm), zor_kisi (eşleşilen kişi zor mu: 1/0; yanlış alarmda boş)
  docs/sonuclar/z3_test_duraklar.csv   durak, manzara, kare, insan (etiketli kişi), zor_insan

Yöntem (ölçümde kullanılan analiz koduyla aynı): tespitler puana göre (kararlı sıralama) dizilir, COCO biçimi 101
noktalı AP hesaplanır. Bootstrap: 5000 tekrar, numpy default_rng(0); her tekrarda 6 durak yerine konarak çekilir,
her durak çekilme sayısı kadar ağırlık alır; iki kipin AP farkının 2,5 ve 97,5 yüzdelikleri GA'dır.
"Zor kişi" ölçüsünde hedef yalnız zor kişilerdir; zor olmayan kişiye eşleşen tespit yok sayılır.

Ön kayıttaki ek istatistik (EK v9.3, v9.10): durak başına farklar üzerinde işaret çevirmeli KESİN permütasyon (tek yönlü
p = P(işaretleri rastgele çevrilmiş ortalama fark >= gözlenen)); farkı tanımsız durak (hedef kişi yok) dışarıda kalır.
Çoklu karşılaştırma: Holm, 2 aday (Z3 birincil, Z9 ikincil). Z9 bu CSV'lerde yok; Z9'un durak başına farkları kilitli
TEST analiz çıktısından (iç dosya, 4 ondalık) aşağıya sabit olarak kondu. Her iki adayın p değeri ölçüm kaydındaki
değerle karşılaştırılır.

Kullanım:  python src/analiz/bootstrap_durak.py            (takım klasöründe)
           python src/analiz/bootstrap_durak.py --z3-acik   (Z3 açık veri tekrarı, docs/on_kayit_z3_acik.md)
           python src/analiz/bootstrap_durak.py --z3-acik --klasor docs/sonuclar/z3_acik_onnx
                    (teslim kod yolu doğrulaması: model/model.onnx + harita sınırı 2000; beklenen +0,0275 [+0,0112, +0,0429])
Beklenen (README): tüm kişi 0,431 -> 0,458, fark +0,028, GA [+0,013, +0,059]; zor kişi +0,033, GA [-0,009, +0,066];
permütasyon p (tek yönlü) Z3 tüm kişi 0,125, zor kişi 0,25; Holm sonrası 0,25 ve 0,5.

--z3-acik: açık veri tekrarının GA'sını docs/sonuclar/z3_acik_tespitler.csv.gz (her tespitin modeli, dizisi, kipi,
puanı, eşleşip eşleşmediği) ve z3_acik_dizi.csv (dizi başına hedef kişi sayısı) dosyalarından yeniden hesaplar.
Aynı AP fonksiyonu; birim durak yerine dizi (5 dizi), 2000 tekrar, default_rng(0) (iki model için tek üreteç). Ön kayıtlı koşu bootstrap
örneğinde dizileri kopyalayıp birleştirdi; burada aynı çekiliş dizi ağırlığı olarak uygulanır.
Beklenen (ön kayıtlı koşu): teslim ağırlığı fark +0,0276, GA [+0,0112, +0,0430]; ara ağırlık +0,0291,
GA [+0,0127, +0,0426]. Ek olarak (ön kayıtta yoktu) dizi başına farklar üzerinde kesin işaret permütasyonu: 5 dizi,
2^5 = 32 işaret, tek yönlü p; 5/5 artıda en küçük olası değer 1/32 = 0,03125. 5 kümeli yüzdelik bootstrap GA'sının
kapsamı düşük olabileceği için bu p birlikte raporlanır.
"""
from __future__ import annotations

import csv
import gzip
import itertools
import sys
from pathlib import Path

import numpy as np

KLASOR = Path(__file__).resolve().parents[2] / "docs" / "sonuclar"
NAN = float("nan")
# Z9 (kontrast artırma, ikincil aday) - 2x2, durak 1..6; kilitli TEST analiz çıktısından (NaN: hedef kişi yok)
Z9_DURAK_FARK = {"tüm kişi": [0.0208, 0.0172, -0.0907, 0.0220, NAN, NAN],
                 "zor kişi": [-0.0050, -0.1222, NAN, 0.0220, NAN, NAN]}
# Ölçüm kaydındaki tek yönlü kesin permütasyon p değerleri (kilitli TEST günlüğü)
KAYIT_P = {"tüm kişi": {"Z3": 0.125, "Z9": 0.5625}, "zor kişi": {"Z3": 0.25, "Z9": 0.75}}


def oku():
    satir = list(csv.DictReader(open(KLASOR / "z3_test_tespitler.csv", encoding="utf-8", newline="")))
    durak = list(csv.DictReader(open(KLASOR / "z3_test_duraklar.csv", encoding="utf-8", newline="")))
    return satir, durak


def hazirla(satir, kip, zor):
    """Döndürür: puana göre sıralı doğru mu (D), durak indeksi (F)."""
    P, D, F = [], [], []
    for s in satir:
        if s["kip"] != kip:
            continue
        eslesti = s["eslesti"] == "1"
        if zor and eslesti and s["zor_kisi"] != "1":
            continue  # zor olmayan kişiye eşleşen tespit yok sayılır
        P.append(float(s["puan"])); D.append(eslesti); F.append(int(s["durak"]) - 1)
    P, D, F = np.array(P, np.float32), np.array(D, bool), np.array(F, int)
    o = np.argsort(-P, kind="stable")
    return D[o], F[o]


def ap(D, F, ng, w):
    """Durak ağırlıklı 101 noktalı AP. ng: durak başına hedef kişi sayısı, w: durak ağırlığı."""
    ww = w[F].astype(float)
    tp, fp = np.cumsum(ww * D), np.cumsum(ww * (~D))
    toplam = float((w * ng).sum())
    if toplam <= 0 or not len(tp):
        return float("nan")
    rec = tp / toplam
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1e-12), 0)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    y = np.searchsorted(rec, np.linspace(0, 1, 101), side="left")
    return float(np.where(y < len(prec), prec[np.minimum(y, len(prec) - 1)], 0).mean())


def olc(satir, durak, zor, n_boot=5000):
    ng = np.array([int(d["zor_insan" if zor else "insan"]) for d in durak], float)
    nd = len(durak)
    taban, z3 = hazirla(satir, "2x2", zor), hazirla(satir, "2x2+z3", zor)
    bir = np.ones(nd)
    a0, a1 = ap(*taban, ng, bir), ap(*z3, ng, bir)
    rng = np.random.default_rng(0)
    fark = np.zeros(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, nd, nd), minlength=nd).astype(float)
        fark[b] = ap(*z3, ng, w) - ap(*taban, ng, w)
    ga = [float(np.nanpercentile(fark, q)) for q in (2.5, 97.5)]
    durak_fark = []
    for i in range(nd):
        w = (np.arange(nd) == i).astype(float)
        durak_fark.append(ap(*z3, ng, w) - ap(*taban, ng, w))
    return a0, a1, ga, durak_fark, int(ng.sum())


def permutasyon_p(durak_fark):
    """İşaret çevirmeli kesin permütasyon, tek yönlü. Tanımsız (NaN) duraklar dışarıda. Döndürür: p, durak sayısı."""
    f = np.array([v for v in durak_fark if not np.isnan(v)], float)
    if not len(f):
        return float("nan"), 0
    m0 = f.mean()
    perm = np.array([np.mean(f * np.array(sg)) for sg in itertools.product([1, -1], repeat=len(f))])
    return float(np.mean(perm >= m0 - 1e-12)), len(f)


def holm(p: dict) -> dict:
    """Holm-Bonferroni düzeltilmiş p değerleri (adım adım, tekdüze)."""
    sira = sorted(p, key=p.get)
    m, onceki, sonuc = len(p), 0.0, {}
    for i, ad in enumerate(sira):
        onceki = max(onceki, min(1.0, (m - i) * p[ad]))
        sonuc[ad] = onceki
    return sonuc


# Z3 açık veri tekrarı: ön kayıtlı koşunun çıktısı (sonuc_z3_acik.json; 4 ondalık)
Z3_ACIK_BEKLENEN = {"karma5_K1_best_kopya": (0.0276, [0.0112, 0.043]),
                    "karma5_K1_ara_best_11ara": (0.0291, [0.0127, 0.0426]),
                    # teslim kod yolu doğrulaması (13 Aralık): model/model.onnx, ORT CPU, harita sınırı 2000
                    "teslim_onnx": (0.0275, [0.0112, 0.0429])}


def z3_acik(n_boot=2000, klasor=KLASOR) -> int:
    dizi = list(csv.DictReader(open(klasor / "z3_acik_dizi.csv", encoding="utf-8", newline="")))
    with gzip.open(klasor / "z3_acik_tespitler.csv.gz", "rt", encoding="utf-8", newline="") as fh:
        tesp = list(csv.DictReader(fh))
    hepsi_tutuyor = True
    rng = np.random.default_rng(0)  # ön kayıtlı koşudaki gibi tek üreteç; modeller CSV sırasıyla çeker
    for model in dict.fromkeys(d["model"] for d in dizi):
        dz = [d for d in dizi if d["model"] == model]
        ad = [d["dizi"] for d in dz]
        ng = np.array([int(d["gt_kisi"]) for d in dz], float)
        nd = len(dz)
        kol = {}
        for kip in ("2x2", "2x2+z3"):
            P, D, F = [], [], []
            for s in tesp:
                if s["model"] == model and s["kip"] == kip:
                    P.append(float(s["puan"])); D.append(s["eslesti"] == "1"); F.append(ad.index(s["dizi"]))
            P, D, F = np.array(P), np.array(D, bool), np.array(F, int)
            o = np.argsort(-P, kind="stable")
            kol[kip] = (D[o], F[o])
        bir = np.ones(nd)
        a0, a1 = ap(*kol["2x2"], ng, bir), ap(*kol["2x2+z3"], ng, bir)
        fark = np.zeros(n_boot)
        for b in range(n_boot):
            w = np.bincount(rng.integers(0, nd, nd), minlength=nd).astype(float)
            fark[b] = ap(*kol["2x2+z3"], ng, w) - ap(*kol["2x2"], ng, w)
        ga = [round(float(np.percentile(fark, q)), 4) for q in (2.5, 97.5)]
        df = []
        for i in range(nd):
            w = (np.arange(nd) == i).astype(float)
            df.append(ap(*kol["2x2+z3"], ng, w) - ap(*kol["2x2"], ng, w))
        print(f"{model} ({int(ng.sum())} kişi, {nd} dizi): 2x2 {a0:.4f} -> 2x2+z3 {a1:.4f}, fark {a1 - a0:+.4f}, "
              f"%95 GA [{ga[0]:+.4f}, {ga[1]:+.4f}]; {sum(v > 0 for v in df)}/{nd} dizide artı")
        print("  dizi başına fark: " + ", ".join(f"{a} {v:+.4f}" for a, v in zip(ad, df)))
        pp, npp = permutasyon_p(df)
        print(f"  kesin işaret permütasyonu (ek; ön kayıtta yoktu): 2^{npp} = {2 ** npp} işaret, tek yönlü p = {pp:.4f}"
              f" (çözünürlük 1/{2 ** npp})")
        bek = Z3_ACIK_BEKLENEN.get(model)
        tutuyor = bek is not None and (round(a1 - a0, 4), ga) == bek
        hepsi_tutuyor &= tutuyor
        print("  ön kayıtlı koşuyla birebir:", "EVET" if tutuyor else f"HAYIR (beklenen {bek})")
    return 0 if hepsi_tutuyor else 1


def main() -> int:
    if "--z3-acik" in sys.argv[1:]:
        if "--klasor" in sys.argv[1:]:  # ör. docs/sonuclar/z3_acik_onnx (teslim kod yolu doğrulaması)
            return z3_acik(klasor=Path(sys.argv[sys.argv.index("--klasor") + 1]))
        return z3_acik()
    satir, durak = oku()
    print(f"{len(durak)} durak, {sum(int(d['kare']) for d in durak)} kare")
    sonuc, p_tum = {}, {}
    for zor, ad in ((False, "tüm kişi"), (True, "zor kişi")):
        a0, a1, ga, df, n = olc(satir, durak, zor)
        sonuc[ad] = (round(a1 - a0, 4), [round(g, 4) for g in ga])
        dfs = ", ".join("yok" if np.isnan(v) else f"{v:+.4f}" for v in df)
        print(f"{ad} ({n} kişi): 2x2 {a0:.4f} -> 2x2+z3 {a1:.4f}, fark {a1 - a0:+.4f}, "
              f"%95 GA [{ga[0]:+.4f}, {ga[1]:+.4f}]; durak başına fark: {dfs}")
        p = {}
        for aday, fark in (("Z3", df), ("Z9", Z9_DURAK_FARK[ad])):
            p[aday], nd = permutasyon_p(fark)
            artı = sum(1 for v in fark if not np.isnan(v) and v > 0)
            print(f"  {aday} - 2x2: {artı}/{nd} durakta artı, kesin permütasyon (2^{nd} = {2 ** nd} işaret) "
                  f"tek yönlü p = {p[aday]:.4f}")
        h = holm(p)
        print("  Holm (2 aday) düzeltilmiş p: " + ", ".join(f"{a} {h[a]:.4f}" for a in ("Z3", "Z9")))
        p_tum[ad] = {a: round(v, 4) for a, v in p.items()}
    beklenen = {"tüm kişi": (0.0277, [0.0127, 0.0588]), "zor kişi": (0.0329, [-0.0088, 0.0661])}
    tutuyor = sonuc == beklenen and p_tum == KAYIT_P
    print("ölçüm kaydıyla birebir:", "EVET" if tutuyor else f"HAYIR (beklenen {beklenen}, p {KAYIT_P})")
    return 0 if tutuyor else 1


if __name__ == "__main__":
    sys.exit(main())
