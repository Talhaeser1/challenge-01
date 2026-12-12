"""PyTorch (.pt) ile dışa aktarılmış ONNX'in aynı çıktıyı verdiğini denetler.

Ne karşılaştırılır:
  1) PyTorch: disa_aktar.hazirla() ile ONNX'e giden modelin aynısı (Conv+BN birleşik, SPPF 5x5 -> iki 3x3, ham6 uç).
  2) ONNX Runtime (CPU): verilen model.onnx.
  Ek olarak SPPF dönüşümünün eşdeğerliği: aynı PyTorch modeli tek 5x5 havuzla yeniden çalıştırılır (fark 0 beklenir).
Girişler: bir rastgele tensör (tohum 0) ve --goruntu ile verilen her kare (src/tespit.py'deki harf kutusu ön işlemesiyle).
Çıktı: her giriş için 6 çıktının hepsinde en büyük mutlak fark ve en büyük çıktı büyüklüğü (bağıl fark = fark / büyüklük).

Kullanım (bilgisayarda; PyTorch + Ultralytics + onnxruntime gerekir):
  python training/esdegerlik.py --agirlik AGIRLIK.pt --onnx model/model.onnx --goruntu test-seti/goruntuler/actor001_a30_f0001.jpg
Çıkış kodu: bağıl fark --esik'i (varsayılan 1e-4) aşarsa 1, yoksa 0.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

BURA = Path(__file__).resolve().parent
sys.path.insert(0, str(BURA))
sys.path.insert(0, str(BURA.parent / "src"))
from disa_aktar import hazirla  # noqa: E402


def onnx_oturumu(yol: Path):
    import onnxruntime as ort
    oturum = ort.InferenceSession(str(yol), providers=["CPUExecutionProvider"])
    giris = oturum.get_inputs()[0]
    ust = oturum.get_modelmeta().custom_metadata_map
    uc = json.loads(ust.get("uc", '"ham6"'))
    return oturum, giris.name, int(giris.shape[2]), int(giris.shape[3]), uc, ust.get("kaynak")


def girisler(goruntuler, yuk: int, gen: int):
    rastgele = np.random.default_rng(0).random((1, 3, yuk, gen), dtype=np.float32)
    yield "rastgele (tohum 0)", rastgele
    if goruntuler:
        import cv2
        from tespit import harf_kutusu, tensore
        for yol in goruntuler:
            bgr = cv2.imread(str(yol))
            if bgr is None:
                raise SystemExit(f"görüntü okunamadı: {yol}")
            tuval = harf_kutusu(bgr, yuk, gen)[0]
            yield Path(yol).name, tensore(tuval)


def sppf_5x5(model):
    """hazirla()'nın iki 3x3 havuzunu özgün tek 5x5 havuza geri çevirir (yalnız karşılaştırma için)."""
    for modul in model.modules():
        if type(modul).__name__ == "SPPF":
            modul.m = torch.nn.MaxPool2d(5, 1, 2)


def main() -> int:
    a = argparse.ArgumentParser(description="PyTorch - ONNX çıktı eşdeğerliği")
    a.add_argument("--agirlik", required=True, help="dışa aktarılan .pt ağırlığı")
    a.add_argument("--onnx", required=True, type=Path)
    a.add_argument("--goruntu", nargs="*", default=[], help="gerçek kareler (isteğe bağlı)")
    a.add_argument("--esik", type=float, default=1e-4, help="izin verilen en büyük bağıl fark")
    s = a.parse_args()

    oturum, giris_adi, yuk, gen, uc, kaynak = onnx_oturumu(s.onnx)
    if kaynak and json.loads(kaynak) != Path(s.agirlik).name:
        print(f"UYARI: ONNX üst verisindeki kaynak ağırlık {kaynak}, verilen {Path(s.agirlik).name}")
    model, _ = hazirla(s.agirlik, uc)
    model_5x5, _ = hazirla(s.agirlik, uc)
    sppf_5x5(model_5x5)
    adlar = [c.name for c in oturum.get_outputs()]
    print(f"ONNX {s.onnx.name}: giriş 1x3x{yuk}x{gen}, uç {uc}, çıktılar {adlar}")

    en_kotu = 0.0
    with torch.no_grad():
        for ad, x in girisler(s.goruntu, yuk, gen):
            pt = [t.numpy() for t in model(torch.from_numpy(x))]
            pt5 = [t.numpy() for t in model_5x5(torch.from_numpy(x))]
            ox = oturum.run(adlar, {giris_adi: x})
            fark = max(float(np.abs(p - o).max()) for p, o in zip(pt, ox))
            fark_sppf = max(float(np.abs(p - q).max()) for p, q in zip(pt, pt5))
            buyukluk = max(float(np.abs(p).max()) for p in pt)
            bagil = fark / max(buyukluk, 1e-12)
            en_kotu = max(en_kotu, bagil)
            print(f"{ad}: PyTorch-ONNX en büyük mutlak fark {fark:.3g}, çıktı büyüklüğü {buyukluk:.4g}, "
                  f"bağıl {bagil:.2e}; SPPF 5x5 - iki 3x3 fark {fark_sppf:.3g}")
    print("SONUÇ:", "EŞDEĞER" if en_kotu <= s.esik else "FARKLI", f"(en büyük bağıl fark {en_kotu:.2e}, eşik {s.esik:g})")
    return 0 if en_kotu <= s.esik else 1


if __name__ == "__main__":
    sys.exit(main())
