"""ONNX modelini T3 Gemstone O1 (TI AM67A) hızlandırıcısı için TIDL ile derler.

NEREDE ÇALIŞIR: x86-64 Linux (Ubuntu 22.04, Python 3.10). Kartta ve Windows'ta ÇALIŞMAZ.
Ön koşul (bir kez): edgeai-tidl-tools 11_00_06_00 etiketi kurulmuş olmalı
    git clone -b 11_00_06_00 --depth 1 https://github.com/TexasInstruments/edgeai-tidl-tools.git
    cd edgeai-tidl-tools && export SOC=am67a && source ./setup.sh
  Kurulum TIDL_TOOLS_PATH değişkenini tanımlar ve onnxruntime_tidl 1.15.0 paketini kurar.

Kullanım:
    python3 training/derle_tidl.py --model model/model.onnx --kalibrasyon KLASOR --cikti model/yapitlar

Çıktı: model/yapitlar/ altında TIDL yapıtları (*_tidl_net.bin, *_tidl_io_*.bin, allowedNode.txt ...) ve
model_ozeti.json (derlenen ONNX'in adı ve SHA256'sı). src/tespit.py yapıtları kullanmadan önce bu özeti model dosyasıyla
karşılaştırır; tutmazsa CIHAZ=oto'da CPU'ya düşer, CIHAZ=tidl'de hata verir.
Betik ayrıca kaç düğümün hızlandırıcıya, kaçının CPU'ya verildiğini yazar; bu bilgi README'deki
"Hızlandırıcıda / CPU'da çalışan kısım" satırına aktarılır.

Kalibrasyon görüntüleri eğitim kümesinden alınabilir (nicemleme aralıklarını ayarlamak içindir,
test etmek için değil); test-seti/ görüntüleri kalibrasyonda KULLANILMAZ.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as rt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tespit import OZET_ADI, dosya_sha256, goruntu_oku, harf_kutusu, tensore  # noqa: E402

UZANTILAR = (".jpg", ".jpeg", ".png")


def secenekler(cikti: Path, kare: int, tur: int, bit: int, urun_yazilimi: str, yasakli: str) -> dict:
    """edgeai-tidl-tools 11_00_06_00 examples/osrt_python/common_utils.py'deki adlarla derleme seçenekleri."""
    return {
        "tidl_tools_path": os.environ["TIDL_TOOLS_PATH"],
        "artifacts_folder": str(cikti),
        "platform": "J7",
        "version": "7.2",
        "tensor_bits": bit,
        "debug_level": 1,
        "max_num_subgraphs": 16,
        "deny_list:layer_type": yasakli,  # hızlandırıcıda sorun çıkaran işleç türleri CPU'ya bırakılır
        "accuracy_level": 1,
        "advanced_options:calibration_frames": kare,
        "advanced_options:calibration_iterations": tur,
        # 4: asimetrik, kanal başına nicemleme (AM67A destekler); SiLU etkinleştirmeli ağlarda doğruluğu korur
        "advanced_options:quantization_scale_type": 4,
        "advanced_options:high_resolution_optimization": 1,
        "advanced_options:pre_batchnorm_fold": 1,
        "advanced_options:add_data_convert_ops": 0,
        # Forumdaki yetkili yanıtı: kartta C7x ürün yazılımı 11_00_00_00; yapıtlar buna göre derlenmeli
        "advanced_options:c7x_firmware_version": urun_yazilimi,
    }


def main() -> int:
    a = argparse.ArgumentParser(description="ONNX modelini AM67A için TIDL ile derler (x86 Linux)")
    a.add_argument("--model", required=True, type=Path)
    a.add_argument("--kalibrasyon", required=True, type=Path, help="kalibrasyon görüntüleri klasörü")
    a.add_argument("--cikti", required=True, type=Path)
    a.add_argument("--kare", type=int, default=30, help="kalibrasyon kare sayısı")
    a.add_argument("--tur", type=int, default=30, help="kalibrasyon tur sayısı")
    a.add_argument("--bit", type=int, default=8, choices=(8, 16))
    a.add_argument("--urun-yazilimi", default="11_00_00_00")
    a.add_argument("--yasakli", default="", help="CPU'da bırakılacak işleç türleri, virgülle (ör. MatMul,Softmax)")
    s = a.parse_args()

    if "TIDL_TOOLS_PATH" not in os.environ:
        raise SystemExit("TIDL_TOOLS_PATH tanımlı değil; önce edgeai-tidl-tools içinde 'source ./setup.sh'")
    if "TIDLCompilationProvider" not in rt.get_available_providers():
        raise SystemExit("Bu onnxruntime TIDL derleyicisini içermiyor; onnxruntime_tidl kurulu olmalı")

    goruntuler = sorted(p for p in s.kalibrasyon.iterdir() if p.suffix.lower() in UZANTILAR)[: s.kare]
    if len(goruntuler) < 10:
        raise SystemExit("en az 10 kalibrasyon görüntüsü gerekir")
    if s.cikti.exists():
        shutil.rmtree(s.cikti)
    s.cikti.mkdir(parents=True)

    model = onnx.load(str(s.model))
    sha_once = dosya_sha256(s.model)
    onnx.shape_inference.infer_shapes_path(str(s.model), str(s.model))  # TIDL şekil bilgisini ister
    giris = model.graph.input[0]
    yuk = giris.type.tensor_type.shape.dim[2].dim_value
    gen = giris.type.tensor_type.shape.dim[3].dim_value

    oturum_secenegi = rt.SessionOptions()
    oturum = rt.InferenceSession(
        str(s.model), sess_options=oturum_secenegi,
        providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
        provider_options=[secenekler(s.cikti, len(goruntuler), s.tur, s.bit, s.urun_yazilimi, s.yasakli), {}])
    ad = oturum.get_inputs()[0].name
    for i, yol in enumerate(goruntuler, 1):
        tensor = tensore(harf_kutusu(goruntu_oku(yol), yuk, gen)[0])
        oturum.run(None, {ad: tensor})
        print(f"kalibrasyon {i}/{len(goruntuler)}: {yol.name}", flush=True)
    del oturum  # yapıtlar oturum kapanınca diske yazılır
    # Şekil çıkarımı model dosyasını yerinde yeniden yazar; iki özet de kabul edilir (anlamca aynı model).
    ozet = {"onnx_ad": s.model.name, "onnx_sha256": dosya_sha256(s.model), "onnx_sha256_derleme_oncesi": sha_once,
            "tensor_bits": s.bit, "c7x_firmware_version": s.urun_yazilimi}
    (s.cikti / OZET_ADI).write_text(json.dumps(ozet, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    toplam = sum(1 for d in model.graph.node if d.op_type != "Constant")
    izinli = s.cikti / "allowedNode.txt"
    if izinli.is_file():
        satirlar = izinli.read_text().split()
        alt_cizge = int(satirlar[0]) if satirlar else 0
        print(f"\nhızlandırıcıya verilen alt çizge sayısı: {alt_cizge}")
        print(f"modeldeki düğüm sayısı: {toplam}  (ayrıntı: {izinli})")
    print("yapıtlar:", ", ".join(sorted(p.name for p in s.cikti.iterdir() if p.is_file())))
    print("Derleme günlüğünde 'Unsupported' / 'not supported' geçen satırlar CPU'da kalan katmanlardır.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
