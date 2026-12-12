#!/usr/bin/env bash
# İsteğe bağlı kurulum adımı. olcum/calistir.py bu betiği requirements.txt ve model/indir.txt
# adımlarından sonra, internet açıkken çalıştırır.
#
# Model kartta derlenmez: TIDL derleyicisi yalnız x86 Linux bilgisayarda çalışır. Derlenmiş yapıtlar
# model/yapitlar/ altına konur (training/derle_tidl.py ile üretilir; teslim modeli için henüz yok, bu durumda
# değerlendirme CPU'da çalışır). Bu betik yalnız
# gereken dosya ve kütüphanelerin yerinde olduğunu denetler; eksik varsa nedenini açıkça yazar.
set -euo pipefail

cd "${TAKIM_DIZINI:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

if [ ! -f model/model.onnx ]; then
    echo "HATA: model/model.onnx yok" >&2
    exit 1
fi

if [ -d model/yapitlar ] && [ -n "$(ls -A model/yapitlar 2>/dev/null)" ]; then
    echo "TIDL yapıtları bulundu: $(ls model/yapitlar | wc -l) dosya"
else
    echo "UYARI: model/yapitlar boş ya da yok; değerlendirme CPU'da çalışacak" >&2
fi

python3 - <<'PY'
import sys
eksik = []
for ad in ("numpy", "onnxruntime"):
    try:
        modul = __import__(ad)
        print(f"{ad} {getattr(modul, '__version__', '?')}")
    except Exception as hata:  # eksik kütüphane kurulum aşamasında görünsün
        eksik.append(f"{ad}: {hata}")
# Görüntü okuma/küçültme: cv2 varsa o, yoksa Pillow yedek yolu (src/tespit.py). İkisi de yoksa açık hata.
goruntu = []
for ad, modul_adi in (("cv2", "cv2"), ("Pillow", "PIL")):
    try:
        modul = __import__(modul_adi)
        goruntu.append(f"{ad} {getattr(modul, '__version__', '?')}")
    except Exception:
        pass
if goruntu:
    print("görüntü kütüphanesi:", ", ".join(goruntu), "(ilk sıradaki kullanılır)")
    if not goruntu[0].startswith("cv2"):
        print("UYARI: cv2 yok; Pillow yedek yolu kullanılacak (çıktı farkı README'de)", file=sys.stderr)
else:
    eksik.append("cv2 ya da Pillow: ikisi de yok (requirements.txt'teki açıklamaya bakın)")
if eksik:
    print("HATA: eksik kütüphane ->", "; ".join(eksik), file=sys.stderr)
    sys.exit(1)
import onnxruntime as ort
print("ONNX Runtime sağlayıcıları:", ort.get_available_providers())
PY
