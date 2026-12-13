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
# derlenmiş yapıtlar), içindeki model_ozeti.json'un model.onnx ile uyumu ve TIDLExecutionProvider varsa
# hızlandırıcı, yoksa CPU kullanılır; hangisinin kullanıldığı sonuc.json'daki
# ek_metrikler.hizlandirici_kullanildi alanına (1/0) yazılır. CIHAZ=oto'da TIDL oturumu açılamazsa
# (kütüphane/yapıt yok, model-yapıt uyuşmazlığı, oturum hatası) nedeni stderr'e yazılır ve CPU'ya düşülür.
#
# İsteğe bağlı değişken: CIHAZ=oto|tidl|cpu (varsayılan oto). "tidl" verilirse hızlandırıcı
# kullanılamadığında betik hata ile durur; "cpu" yalnız CPU karşılaştırması içindir.
# SURE_ESIGI=sn (varsayılan 1440; 0 = kapalı), TAHMIN_KARE=N (varsayılan 5): hızlandırıcı yokken ilk N karenin
# süresinden toplam süre tahmin edilir; eşiği aşacaksa baştan kademeli ölçülür: önce tüm karelerde tam kare, sonra kalan
# süreyle karelere 2x2 parçaları eklenir (ek_metrikler.kip_no, istenen_kip_no, kip_gecisi, parca_eklenen_kare, tahmini_sure_sn).
# KIP=tam|2x2|z14 (varsayılan 2x2): 2x2 = tam kare + 2x2 örtüşen parça (5 çıkarım, uzak küçük insanlar için);
# tam = yalnız tam kare (1 çıkarım); z14 = sahne seçici (sabit kameranın ardışık kareleri için; bu test setinde anlamlı değil;
# denendi, tutmadı; önerilmez). 2x2+z3 bu betikte seçilemez: boy haritası aynı sabit kameranın ardışık karelerini ister,
# test seti bağımsız karelerdir; yalnız src/tespit.py ve src/canli_3280.py'de vardır.
# sonuc.json ek_metrikler.kip_no: 0 tam, 1 2x2, 2 z14 (3 = 2x2+z3 kodda tanımlı, bu betikte yazılmaz).
# Eski değişken PARCA=0|2 de çalışır (KIP verilmemişse 0 -> tam, 2 -> 2x2).
set -euo pipefail

TAKIM_DIZINI="${TAKIM_DIZINI:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
TEST_SETI="${TEST_SETI:-$TAKIM_DIZINI/test-seti}"
CIKTI_DIZINI="${CIKTI_DIZINI:-$TAKIM_DIZINI/cikti}"
CIHAZ="${CIHAZ:-oto}"
if [ -z "${KIP:-}" ] && [ -n "${PARCA:-}" ]; then
    case "$PARCA" in 0|1) KIP=tam ;; *) KIP=2x2 ;; esac
fi
KIP="${KIP:-2x2}"
PYTHON="${PYTHON:-python3}"
SURE_ESIGI="${SURE_ESIGI:-1440}"
TAHMIN_KARE="${TAHMIN_KARE:-5}"

mkdir -p "$CIKTI_DIZINI"
cd "$TAKIM_DIZINI"

"$PYTHON" src/degerlendir.py \
    --test-seti "$TEST_SETI" \
    --model model/model.onnx \
    --yapitlar model/yapitlar \
    --cihaz "$CIHAZ" \
    --kip "$KIP" \
    --sure-esigi "$SURE_ESIGI" \
    --tahmin-kare "$TAHMIN_KARE" \
    --sonuc "$CIKTI_DIZINI/sonuc.json"
