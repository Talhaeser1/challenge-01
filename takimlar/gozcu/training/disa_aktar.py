"""YOLO26n agirligini TIDL (Edge AI SDK 11.0) icin ONNX'e cevirir.

Uc bas bicimi uretir:
  e2e   : Ultralytics'in NMS'siz ucu (TopK + GatherElements dahil), cikti (1,300,6)
  nmsli : bire-cok bas, cozulmus kutu + sigmoid skor, cikti (1,4+nc,N); disarida NMS ister
  ham6  : bire-bir (NMS'siz) basin YALNIZ evrisim ciktilari: olcek basina kutu (1,4,H,W) ve
          sinif (1,nc,H,W) -> 6 tensor. Kutu cozme + sigmoid + en iyi K CPU'da (numpy).
          TIDL'e en uygun bicim: grafikte Reshape/Concat/TopK/Gather kalmaz.
  ham6m : ayni bicim, ama bire-cok bastan; CPU'da ayrica NMS ister (Ultralytics'in
          varsayilan predict yolu budur: nms=None -> bire-cok bas + NMS).

Kullanim:
  python disa_aktar.py --agirlik X.pt --cikti KLASOR --boyut 1280 1280 --opset 17
Mevcut proje dosyalarina yazmaz; agirligi okur, ciktilari --cikti altina yazar.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import onnx
import torch

from ultralytics import YOLO

IR_SURUMU = {11: 6, 12: 7, 13: 7, 14: 7, 15: 8, 16: 8, 17: 8, 18: 8, 19: 9}


def hazirla(agirlik: str, uc: str):
    """Agirligi yukler, basi istenen bicime getirir, Conv+BN birlestirir."""
    model = copy.deepcopy(YOLO(agirlik).model).float().eval()
    bas = model.model[-1]
    bire_bir_var = getattr(bas, "one2one_cv2", None) is not None
    bire_bir = uc in ("e2e", "ham6")
    if bire_bir and not bire_bir_var:
        raise SystemExit("Bu agirlikta bire-bir (NMS'siz) bas yok")
    bas.end2end = bire_bir
    model = model.fuse()
    for modul in model.modules():
        if type(modul).__name__ == "SPPF":
            # TIDL belgesinde havuz icin dogrulanan cekirdekler 3x3, 2x2, 1x1. Ust uste iki 3x3 (adim 1)
            # en buyuk havuz, tek 5x5 havuzla matematiksel olarak aynidir; agirlik degismez.
            k = modul.m.kernel_size
            assert k == 5, f"SPPF cekirdegi {k}; yalniz 5 icin esdeger donusum yazildi"
            modul.m = torch.nn.Sequential(torch.nn.MaxPool2d(3, 1, 1), torch.nn.MaxPool2d(3, 1, 1))
            modul.m.kernel_size = k
            modul.export = True
    bas = model.model[-1]
    bas.export = True
    bas.dynamic = False
    bas.format = "onnx"
    if uc in ("ham6", "ham6m"):
        kutu_basi = bas.one2one_cv2 if bire_bir else bas.cv2
        sinif_basi = bas.one2one_cv3 if bire_bir else bas.cv3

        def ileri(x, bas=bas):
            cikti = []
            for i in range(bas.nl):
                cikti.append(kutu_basi[i](x[i]))  # kutu: sol,ust,sag,alt uzakliklari (izgara birimi)
                cikti.append(sinif_basi[i](x[i]))  # sinif: ham logit
            return tuple(cikti)
        bas.forward = ileri
    return model, bas


def aktar(agirlik: str, cikti: Path, yuk: int, gen: int, opset: int, uc: str) -> Path:
    model, bas = hazirla(agirlik, uc)
    ornek = torch.zeros(1, 3, yuk, gen)
    with torch.no_grad():
        for _ in range(2):
            model(ornek)
    ad = f"{Path(agirlik).stem}_{uc}_{gen}x{yuk}_op{opset}.onnx"
    yol = cikti / ad
    if uc in ("ham6", "ham6m"):
        adlar = [f"{t}{s}" for s in (8, 16, 32) for t in ("kutu", "sinif")]
    else:
        adlar = ["output0"]
    torch.onnx.export(model, ornek, str(yol), opset_version=opset, input_names=["images"],
                      output_names=adlar, dynamic_axes=None, dynamo=False, do_constant_folding=True)
    m = onnx.load(str(yol))
    try:
        import onnxslim
        m = onnxslim.slim(m)
    except Exception as hata:  # sadelestirme olmazsa ham grafikle devam
        print("onnxslim atlandi:", hata)
    m.ir_version = IR_SURUMU.get(opset, 8)  # TIDL 11.0 araclari ONNX 1.14 / ORT 1.15 kullanir (IR <= 9)
    m = onnx.shape_inference.infer_shapes(m)  # TIDL sabitli Add/Mul icin sekil bilgisi ister
    ust = {"siniflar": {int(k): v for k, v in model.names.items()}, "adimlar": [int(s) for s in bas.stride],
           "giris": [yuk, gen], "uc": uc, "nc": int(bas.nc), "reg_max": int(bas.reg_max), "kaynak": Path(agirlik).name}
    for k, v in ust.items():
        e = m.metadata_props.add()
        e.key, e.value = k, json.dumps(v, ensure_ascii=False)
    onnx.checker.check_model(m)
    onnx.save(m, str(yol))
    print(f"yazildi: {yol.name}  {yol.stat().st_size/1e6:.2f} MB  dugum={len(m.graph.node)}  "
          f"cikti={[ (o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output]}")
    return yol


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--agirlik", required=True)
    a.add_argument("--cikti", required=True, type=Path)
    a.add_argument("--boyut", nargs=2, type=int, default=[1280, 1280], metavar=("YUKSEKLIK", "GENISLIK"))
    a.add_argument("--opset", type=int, default=17)
    a.add_argument("--uc", nargs="+", default=["e2e", "nmsli", "ham6", "ham6m"])
    s = a.parse_args()
    s.cikti.mkdir(parents=True, exist_ok=True)
    for uc in s.uc:
        aktar(s.agirlik, s.cikti, s.boyut[0], s.boyut[1], s.opset, uc)


if __name__ == "__main__":
    main()
