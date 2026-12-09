#!/usr/bin/env bash
# Değerlendirme betiği. olcum/calistir.py bu dosyayı takım klasörünün çalışma kopyasında,
# internet bağlantısı olmadan çalıştırır (ayrıntılar: olcum/README.md).
#
# Tanımlı ortam değişkenleri:
#   TAKIM_DIZINI   takım klasörünün çalışma kopyası (betik bu klasörde başlar)
#   TEST_SETI      test-seti/ klasörünün yolu
#   CIKTI_DIZINI   sonuçların yazılacağı klasör
#
# Yaptığı iş: model/model.onnx'i test-seti/ üzerindeki görüntülerde çalıştırır, mAP@0.5, FPS ve
# gecikmeyi ölçer, $CIKTI_DIZINI/sonuc.json dosyasını yazar. model/yapitlar/ klasörü (TIDL ile
# derlenmiş yapıtlar) ve TIDLExecutionProvider varsa hızlandırıcı, yoksa CPU kullanılır; hangisinin
# kullanıldığı sonuc.json'daki ek_metrikler.hizlandirici_kullanildi alanına (1/0) yazılır.
#
# İsteğe bağlı değişken: CIHAZ=oto|tidl|cpu (varsayılan oto). "tidl" verilirse hızlandırıcı
# kullanılamadığında betik hata ile durur; "cpu" yalnız CPU karşılaştırması içindir.
set -euo pipefail

TAKIM_DIZINI="${TAKIM_DIZINI:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-$TAKIM_DIZINI/cikti}"
CIHAZ="${CIHAZ:-oto}"
PYTHON="${PYTHON:-python3}"

mkdir -p "$CIKTI_DIZINI"
cd "$TAKIM_DIZINI"

"$PYTHON" src/degerlendir.py \
    --test-seti "$TEST_SETI" \
    --model model/model.onnx \
    --yapitlar model/yapitlar \
    --cihaz "$CIHAZ" \
    --sonuc "$CIKTI_DIZINI/sonuc.json"
