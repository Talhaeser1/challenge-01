"""Z3 sahne boy önseli: çalışma noktası, tek deneme (ön kayıt EK v9.20; ayrıntı docs/z3_kucultme.md → Çalışma noktası).

Öneri: Z3 açıkken çıkış eşiği t_Z3 = 0,25^0,7 (≈ 0,379). Boy önseline uyan kutuda p' = p^0,7 olduğu için p >= 0,25 ile
p' >= 0,379 aynı karardır: uyan kutuların kararı 2x2 @0,25 ile aynı kalır; önsele aykırı kutular (puan yarıya iner) düşer,
nötr kutular biraz zorlaşır. Karşılaştırma: 2x2 @0,25 ile Z3 @0,379 (kesinlik, duyarlılık, yanlış alarm/kare); küme
bootstrap 2000 tekrar (default_rng(0)) %95 GA. Tek koşu; başka eşik denenmedi.

Girdiler z3_kucultme_olc.py ile aynıdır (önbellek ve etiketler depoda yok).
Kullanım (takım klasöründe):
  python src/analiz/calisma_noktasi.py --onbellek <klasör> --etiket <klasör> [--kendi <pkl>] --cikti <json>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import z3_kucultme_olc as Z  # noqa: E402

T_Z3 = 0.25 ** 0.7


def olc(A, K, esik):
    s, t, n, F = Z.topla(A, K); m = s >= esik; tp = int((t[m] == 1).sum()); fp = int(m.sum()) - tp
    return dict(kesinlik=tp / max(tp + fp, 1), duyarlilik=tp / n, ya_kare=fp / F)


def main():
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--onbellek", required=True, type=Path)
    a.add_argument("--etiket", required=True, type=Path)
    a.add_argument("--kendi", type=Path)
    a.add_argument("--cikti", required=True, type=Path)
    g = a.parse_args()
    R = {"t_Z3": round(T_Z3, 4)}
    veri = {"MOT_K1": Z.mot(g.onbellek / "K1", g.etiket), "MOT_K2": Z.mot(g.onbellek / "K2", g.etiket)}
    if g.kendi:
        veri["kendi_video"] = Z.kendi(g.kendi)
    for ad, kr in veri.items():
        P = Z.kos(kr)
        for mod in (["tum", "zor"] if ad == "kendi_video" else ["tum"]):
            A1, A0 = Z.birikim(kr, P["Z3"], mod), Z.birikim(kr, P["B"], mod); K = sorted(k for k in A0 if A0[k][2] > 0)
            r1, r0 = olc(A1, K, T_Z3), olc(A0, K, 0.25); rng = np.random.default_rng(0); bs = {m: [] for m in r0}
            for _ in range(2000):
                s = list(rng.choice(K, len(K))); x, y = olc(A1, s, T_Z3), olc(A0, s, 0.25)
                for m in r0:
                    bs[m].append(x[m] - y[m])
            R[f"{ad}_{mod}"] = {m: dict(B_025=round(r0[m], 4), Z3_0379=round(r1[m], 4), fark=round(r1[m] - r0[m], 4),
                                        GA95=np.round(np.percentile(bs[m], [2.5, 97.5]), 4).tolist()) for m in r0}
            print(ad, mod, json.dumps(R[f"{ad}_{mod}"], ensure_ascii=False), flush=True)
    g.cikti.parent.mkdir(parents=True, exist_ok=True)
    g.cikti.write_text(json.dumps(R, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
