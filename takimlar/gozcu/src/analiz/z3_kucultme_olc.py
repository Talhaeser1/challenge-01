"""Z3 sahne boy önseli: küçültme koşulunda ölçüm ve çalışma eşiği (ön kayıt EK v9.19; ayrıntı docs/z3_kucultme.md).

Yeni çıkarım yapmaz; 2x2 tespit önbelleğinden (kutu + insan puanı) okur, yalnız numpy kullanır. Betimleyicidir: kabul
kuralı yoktur.

Kollar (kutular aynı, yalnız insan puanları değişir):
  B      2x2 taban (önbellekteki puanlar).
  Z3     teslim src/boy_haritasi.py BoyHaritasi(en_cok_nokta=2000): doğrusal boy(y_alt), sürekli güncellenir.
  SABIT  eğimsiz sabit ortanca boy: beklenen boy = harita noktalarının ortancası; Z3 ile aynı nokta/en_az/yayılım/oran
         kuralları.
  LEE    Lee-2016 tarzı, etiketsiz: sıfırlamadan sonraki ilk 25 karenin p >= 0,5 insanlarından Z3'le aynı kırpmalı en
         küçük karelerle doğru kurulur ve DONDURULUR; sigma = 1,4826 * MAD(ln(boy / beklenen)) (alt sınır 0,05);
         p' = p * exp(-1/2 * (ln r / sigma)^2). 25. kareye kadar puan değişmez.

Ölçüt: kişi AP50 (101 nokta, IoU 0,5, puana göre açgözlü eşleşme; yok sayılan etikete eşleşen tespit atılır).
Küme = dizi (MOT) / durak (kendi videomuz). Küme bootstrap 2000 tekrar (numpy default_rng(0)) %95 GA; kesin
permütasyon p (kümelerin 2^K kol takası, havuz AP farkı, çift yönlü; 5 kümede en küçük olası p = 0,0625).
Boy dilimi: tam kare model girişindeki boy h * s_f (< 16, 16-32, > 32 px).
Çalışma eşiği: puan >= 0,25'te kesinlik, duyarlılık, yanlış alarm/kare; sabit yanlış alarm/kare (0,1 ve 1,0)
düzeyinde duyarlılık. Fark: kol - B (küme bootstrap).

Girdiler (depoda yok):
  --onbellek  <kök>/K1/<dizi>/<kare>.npz ve <kök>/K2/<dizi>/<kare>.npz; her npz: k (xyxy, özgün ızgara), p (puan),
              s (sınıf; 1 = insan), W, H, sf (tam kare ölçeği). Kart geometrisini taklit eden 2x2 önbelleği ayrı bir
              betikle üretildi (depoda değil; docs/z3_kucultme.md → Yöntem).
  --etiket    MOTChallenge resmî etiket arşivleri; <etiket>/**/<dizi klasörü>/gt/gt.txt (z3_acik.py ile aynı düzen).
  --kendi     (isteğe bağlı) kendi sabit kamera videomuzun önbelleği (pickle; {durak: [{k, p, W, H, alt, G, Z}]}).
              Kişisel veri nedeniyle yayımlanmaz (docs/kisisel_veri.md).

Kullanım (takım klasöründe):
  python src/analiz/z3_kucultme_olc.py --onbellek <klasör> --etiket <klasör> [--kendi <pkl>] --cikti <json>
"""
from __future__ import annotations

import argparse
import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np

TAKIM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TAKIM / "src"))
from boy_haritasi import BoyHaritasi  # noqa: E402

DIZILER = {"MOT17-02": ("MOT17-02-FRCNN", False), "MOT17-04": ("MOT17-04-FRCNN", False),
           "MOT17-09": ("MOT17-09-FRCNN", False), "MOT20-01": ("MOT20-01", False),
           "PETS09-S2L1": ("PETS09-S2L1", True)}
ESIK, YA_DUZ, N_LEE = 0.25, (0.1, 1.0), 25
GIRIS_G, GIRIS_Y = 1280, 736


# ---------------------------------------------------------------- ölçüt (z3_acik.py ile aynı tanımlar)
def iou(a, B):
    if not len(a) or not len(B):
        return np.zeros((len(a), len(B)))
    x0 = np.maximum(a[:, None, 0], B[None, :, 0]); y0 = np.maximum(a[:, None, 1], B[None, :, 1])
    x1 = np.minimum(a[:, None, 2], B[None, :, 2]); y1 = np.minimum(a[:, None, 3], B[None, :, 3])
    i = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    alan = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])  # noqa: E731
    return i / (alan(a)[:, None] + alan(B)[None] - i + 1e-9)


def esle(k, p, G):
    """Puana göre (kararlı) açgözlü eşleşme, IoU >= 0,5. Döndürür: sıralı puanlar, etiket indeksi (-1 yok), sıra."""
    o = np.argsort(-p, kind="stable"); k, p = k[o], p[o]; g = np.full(len(p), -1)
    if len(G) and len(k):
        I = iou(k, G); kul = np.zeros(len(G), bool)
        for i in range(len(k)):
            j = np.where(~kul, I[i], -1).argmax()
            if I[i, j] >= 0.5 and not kul[j]:
                kul[j] = True; g[i] = j
    return p, g, o


def ap(puan, dogru, npos):
    """101 noktalı AP (COCO biçimi)."""
    if npos == 0:
        return np.nan
    o = np.argsort(-puan, kind="stable"); tp = dogru[o]; c = np.cumsum(tp); fp = np.cumsum(1 - tp)
    rec = c / npos; pre = c / np.maximum(c + fp, 1e-9)
    for i in range(len(pre) - 2, -1, -1):
        pre[i] = max(pre[i], pre[i + 1])
    return float(np.mean([pre[rec >= t].max() if (rec >= t).any() else 0 for t in np.linspace(0, 1, 101)]))


# ---------------------------------------------------------------- kollar
class Sabit(BoyHaritasi):
    """Eğimsiz: beklenen boy = harita noktalarının ortancası (konumdan bağımsız)."""

    def harita(self):
        if len(self.boy) < self.en_az:
            return None
        v = np.array(self.boy)
        if np.ptp(v[:, 0]) < self.yayilim * self.H:
            return None
        return np.array([0.0, float(np.median(v[:, 1]))])


class Lee(BoyHaritasi):
    """Lee-2016 tarzı: ilk N_LEE karede kurulan doğru dondurulur, Gauss çarpanıyla yeniden puanlanır (etiketsiz)."""

    def sifirla(self, W, H):
        super().sifirla(W, H); self.t = 0; self.don = None

    def kare(self, k, p, s, W, H):
        if self.W != W or self.H != H:
            self.sifirla(W, H)
        p = np.array(p, np.float32, copy=True)
        if self.don is not None:
            (a, b), sg = self.don; ins = np.asarray(s) == 1
            if ins.any():
                K = np.asarray(k, np.float32)[ins]; bek = np.maximum(a * K[:, 3] + b, 4)
                r = np.maximum(K[:, 3] - K[:, 1], K[:, 2] - K[:, 0]) / bek
                p[ins] = p[ins] * np.exp(-0.5 * (np.log(r) / sg) ** 2)
            return p
        self.ekle(k, p, s); self.t += 1
        if self.t >= N_LEE:
            h = self.harita()
            if h is not None:
                v = np.array(self.boy); e = np.log(v[:, 1] / np.maximum(h[0] * v[:, 0] + h[1], 4))
                self.don = (h, max(0.05, 1.4826 * float(np.median(np.abs(e - np.median(e))))))
        return p


KOLLAR = {"Z3": lambda: BoyHaritasi(en_cok_nokta=2000), "SABIT": lambda: Sabit(en_cok_nokta=2000),
          "LEE": lambda: Lee(en_cok_nokta=2000)}


# ---------------------------------------------------------------- veri
def etiket_klasoru(kok: Path, ad: str) -> Path:
    bulunan = sorted(p.parent.parent for p in kok.rglob("gt.txt") if p.parent.name == "gt" and p.parent.parent.name == ad)
    if not bulunan:
        raise SystemExit(f"{ad}: {kok} altında <{ad}>/gt/gt.txt bulunamadı")
    return bulunan[0]


def mot(onb: Path, etiket: Path):
    out = []
    for dz, (klasor, m15) in DIZILER.items():
        a = np.loadtxt(etiket_klasoru(etiket, klasor) / "gt" / "gt.txt", delimiter=",", ndmin=2); G = {}
        for r in a:
            b = np.array([r[2], r[3], r[2] + r[4], r[3] + r[5]])
            h = True if m15 else (int(r[7]) == 1 and int(r[6]) == 1)
            y = False if m15 else (int(r[7]) in (2, 7, 8, 12) or (int(r[7]) == 1 and int(r[6]) == 0))
            if h or y:
                G.setdefault(int(r[0]), []).append((b, h))
        for f in sorted((onb / dz).glob("*.npz")):
            r = np.load(f); i = r["s"] == 1; g = G.get(int(f.stem), [])
            out.append(dict(km=dz, seg=dz, W=int(r["W"]), H=int(r["H"]), sf=float(r["sf"]),
                            k=r["k"][i].astype(np.float32), p=r["p"][i].astype(np.float32),
                            G=np.array([x[0] for x in g], np.float32).reshape(-1, 4),
                            hd=np.array([x[1] for x in g], bool), Z=None))
    return out


def kendi(pkl: Path):
    with open(pkl, "rb") as f:
        D = pickle.load(f)
    out = []
    for n, d in enumerate(D, 1):  # durak adları yayımlanmaz: durak_1..durak_N (pickle sırası)
        for e in D[d]:
            G = e.get("G")
            out.append(dict(km=f"durak_{n}", seg=(n, e["alt"][0]), W=e["W"], H=e["H"],
                            sf=min(GIRIS_G / e["W"], GIRIS_Y / e["H"]), k=e["k"], p=e["p"], G=G,
                            hd=np.ones(len(G), bool) if G is not None else None, Z=e.get("Z")))
    return out


# ---------------------------------------------------------------- koşu ve istatistik
def kos(kr):
    P = {"B": [x["p"] for x in kr]}; P.update({k: [] for k in KOLLAR}); dur = {k: f() for k, f in KOLLAR.items()}; on = None
    for x in kr:
        if x["seg"] != on:
            for b in dur.values():
                b.sifirla(x["W"], x["H"])
            on = x["seg"]
        s = np.ones(len(x["p"]), int)
        for ad, b in dur.items():
            P[ad].append(b.kare(x["k"], x["p"], s, x["W"], x["H"]).astype(np.float32))
    return P


def dilim(h, sf):
    v = h * sf
    return np.where(v < 16, 0, np.where(v < 32, 1, 2))


def birikim(kr, pl, mod):
    """{küme: [puan listesi, doğru listesi, npos, kare]}"""
    A = {}
    for x, p in zip(kr, pl):
        G = x["G"]
        if G is None:
            continue
        k, hd, Z = x["k"], x["hd"], x["Z"]; ps, gi, o = esle(k, p, G); es = gi >= 0; gj = np.maximum(gi, 0)
        if mod == "tum":
            tut = ~es | (hd[gj] if len(G) else False); tp = es; npos = int(hd.sum())
        elif mod == "zor":
            zz = np.where(es, Z[gj] if len(Z) else 0, -1); tut = zz != 0; tp = zz == 1; npos = int((Z == 1).sum())
        else:
            c = mod[1]; gd = dilim(G[:, 3] - G[:, 1], x["sf"]) if len(G) else np.zeros(0, int)
            kd = dilim(k[o, 3] - k[o, 1], x["sf"])
            tut = np.where(es, (hd[gj] & (gd[gj] == c)) if len(G) else False, kd == c); tp = es
            npos = int((hd & (gd == c)).sum())
        a = A.setdefault(x["km"], [[], [], 0, 0]); a[0].append(ps[tut]); a[1].append(tp[tut]); a[2] += npos; a[3] += 1
    return A


def topla(A, K):
    S = [s for k in K if k in A for s in A[k][0]]; T = [s for k in K if k in A for s in A[k][1]]
    return (np.concatenate(S) if S else np.zeros(0), np.concatenate(T).astype(float) if T else np.zeros(0),
            sum(A[k][2] for k in K if k in A), sum(A[k][3] for k in K if k in A))


def AP(A, K):
    s, t, n, _ = topla(A, K)
    return ap(s, t, n) if n else np.nan


def esik_olc(A, K):
    s, t, n, F = topla(A, K)
    if not n:
        return None
    m = s >= ESIK; tp = int((t[m] == 1).sum()); fp = int(m.sum()) - tp
    r = dict(kesinlik=tp / max(tp + fp, 1), duyarlilik=tp / n, ya_kare=fp / F)
    fps = np.sort(s[t == 0])[::-1]
    for L in YA_DUZ:
        izin = int(np.floor(L * F)); th = fps[izin] if izin < len(fps) else -np.inf
        r[f"duy@YA{L}"] = float(((t == 1) & (s > th)).sum()) / n
    return r


def kar(kr, P, kol, mod, taban="B", B=2000):
    A1, A0 = birikim(kr, P[kol], mod), birikim(kr, P[taban], mod); K = sorted(k for k in A0 if A0[k][2] > 0)
    if not K:
        return None
    f = AP(A1, K) - AP(A0, K); rng = np.random.default_rng(0); bs = []
    for _ in range(B):
        s = list(rng.choice(K, len(K))); d = AP(A1, s) - AP(A0, s)
        if not np.isnan(d):
            bs.append(d)
    perm = []
    for isaret in itertools.product([0, 1], repeat=len(K)):
        X = {k: (A0[k] if i else A1[k]) for k, i in zip(K, isaret)}; Y = {k: (A1[k] if i else A0[k]) for k, i in zip(K, isaret)}
        perm.append(AP(X, K) - AP(Y, K))
    p = float(np.mean(np.abs(perm) >= abs(f) - 1e-12))
    return dict(taban=round(AP(A0, K), 4), kol=round(AP(A1, K), 4), fark=round(f, 4),
                GA95=np.round(np.percentile(bs, [2.5, 97.5]), 4).tolist(), p_perm=round(p, 4),
                kume_arti=f"{sum(AP(A1, [k]) > AP(A0, [k]) for k in K)}/{len(K)}", gt=sum(A0[k][2] for k in K),
                kume={k: round(AP(A1, [k]) - AP(A0, [k]), 4) for k in K})


def esik_fark(kr, P, kol, mod="tum", B=2000):
    A1, A0 = birikim(kr, P[kol], mod), birikim(kr, P["B"], mod); K = sorted(k for k in A0 if A0[k][2] > 0)
    r1, r0 = esik_olc(A1, K), esik_olc(A0, K); rng = np.random.default_rng(0); bs = {m: [] for m in r0}
    for _ in range(B):
        s = list(rng.choice(K, len(K))); a, b = esik_olc(A1, s), esik_olc(A0, s)
        for m in r0:
            bs[m].append(a[m] - b[m])
    return {m: dict(B=round(r0[m], 4), kol=round(r1[m], 4), fark=round(r1[m] - r0[m], 4),
                    GA95=np.round(np.percentile(bs[m], [2.5, 97.5]), 4).tolist()) for m in r0}


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--onbellek", required=True, type=Path, help="K1/ ve K2/ alt klasörlerini içeren önbellek kökü")
    a.add_argument("--etiket", required=True, type=Path, help="MOTChallenge etiket arşivlerinin kökü")
    a.add_argument("--kendi", type=Path, help="kendi videomuzun önbelleği (yayımlanmaz; isteğe bağlı)")
    a.add_argument("--cikti", required=True, type=Path)
    g = a.parse_args()
    veri = {"MOT_K1": mot(g.onbellek / "K1", g.etiket), "MOT_K2": mot(g.onbellek / "K2", g.etiket)}
    if g.kendi:
        veri["kendi_video"] = kendi(g.kendi)
    rapor = {}
    for ad, kr in veri.items():
        P = kos(kr); R = {"kare": len(kr), "etiketli_kare": sum(x["G"] is not None for x in kr)}
        modlar = ["tum"] + (["zor"] if ad == "kendi_video" else [])
        for mod in modlar:
            R[mod] = {f"{k}-B": kar(kr, P, k, mod) for k in KOLLAR}
            R[mod]["Z3-SABIT"] = kar(kr, P, "Z3", mod, taban="SABIT")
            R[mod]["Z3-LEE"] = kar(kr, P, "Z3", mod, taban="LEE")
        R["dilim"] = {n: {f"{k}-B": kar(kr, P, k, ("d", c)) for k in KOLLAR} for c, n in enumerate(["<16", "16-32", ">32"])}
        for c, n in enumerate(["<16", "16-32", ">32"]):
            R["dilim"][n]["Z3-SABIT"] = kar(kr, P, "Z3", ("d", c), taban="SABIT")
        R["esik"] = {k: esik_fark(kr, P, k) for k in KOLLAR}
        if ad == "kendi_video":
            R["esik_zor"] = {k: esik_fark(kr, P, k, "zor") for k in KOLLAR}
        rapor[ad] = R
        print("==", ad, json.dumps({m: {k: (v and {x: v[x] for x in ("fark", "GA95", "p_perm", "kume_arti")})
                                        for k, v in R[m].items()} for m in modlar}, ensure_ascii=False), flush=True)
    g.cikti.parent.mkdir(parents=True, exist_ok=True)
    g.cikti.write_text(json.dumps(rapor, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
