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
# süresinden toplam süre tahmin edilir; eşiği aşacaksa tam kare kipine geçilip baştan ölçülür
# (ek_metrikler.kip_no, istenen_kip_no, kip_gecisi, tahmini_sure_sn).
# MODEL_KIP=kaliteli|hizli (varsayılan kaliteli): hangi modelin çalışacağı.
#   kaliteli = model/model.onnx + model/yapitlar (16 bit). Kartta jüri betiği, 2x2: mAP50 0,4251, 4,31 kare/sn.
#   hizli    = model/hizli/model.onnx + model/hizli/yapitlar (8 bit, 16 bit uç çıktıları). Kartta jüri betiği, 2x2:
#              mAP50 0,4119, 12,18 kare/sn. Ölçümler 19 Aralık 2026, T3 Gemstone O1, iki C7x çekirdeği.
# KIP=tam|2x2|z14 (varsayılan 2x2): 2x2 = kareyi 4 örtüşen pencereye bölüp her birinde çıkarım (4 çıkarım, uzak küçük
# insanlar için; GOZCU_TAM_KARE=1 tam kareyi 5. çıkarım olarak ekler);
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

MODEL_KIP="${MODEL_KIP:-kaliteli}"
case "$MODEL_KIP" in
    kaliteli) MODEL_DIZINI=model ;;
    hizli) MODEL_DIZINI=model/hizli ;;
    *) echo "HATA: MODEL_KIP kaliteli ya da hizli olmalı (verilen: $MODEL_KIP)" >&2; exit 2 ;;
esac

mkdir -p "$CIKTI_DIZINI"
cd "$TAKIM_DIZINI"

"$PYTHON" src/degerlendir.py \
    --test-seti "$TEST_SETI" \
    --model "$MODEL_DIZINI/model.onnx" \
    --yapitlar "$MODEL_DIZINI/yapitlar" \
    --cihaz "$CIHAZ" \
    --kip "$KIP" \
    --sure-esigi "$SURE_ESIGI" \
    --tahmin-kare "$TAHMIN_KARE" \
    --sonuc "$CIKTI_DIZINI/sonuc.json"
