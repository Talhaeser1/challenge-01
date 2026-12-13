# Kart günü — sırayla yapılacaklar (T3 Gemstone O1 / AM67A)

**Kart henüz elimizde değil; bu listedeki hiçbir adım kartta denenmedi.** Her adımdaki "beklenen" bir tahmindir.
Emin olunamayan komut ve bilgiler **DOĞRULANMADI** diye işaretlidir; kartta görülünce bu dosya güncellenecek.

Hedef düzen: sabit yüksek kamera (IMX219, CSI) → 3280x2464 tam alan → ortadan 3280x1845 (16:9) →
tam kare (×0,390 → 1280x720) + 2x2 hücre (1822x1025, örtüşme 0,2, ×0,703 → 1280x720) = **kare başına 5 çıkarım**
→ NMS. Model YOLO26n, 2 sınıf (0 taşıt, 1 insan), giriş 1280x736. `--kip z14` ile hücrelerin yalnız gerekli olanları
çalışır (ortalama çıkarım sayısı sahneye bağlıdır).

Kullanılan dosyalar (hepsi depoda):

| Dosya | İş |
|---|---|
| `src/kamera_dogrula.py` | Kamera modlarını kurar ve denetler (tam alan mı orta kırpım mı, fps) |
| `src/canli_3280.py` | Canlı tespit, MJPEG yayını, fps ve p50/p95 süreleri |
| `src/demo_kaydet.py` | 30–90 sn mp4 + üst yazı (yedek kayıt; yarışmanın istediği tek çekim video değildir) |
| `src/sahne_secici.py` | Z14 sahne seçici (yalnız numpy) |
| `src/boy_haritasi.py` | Z3 boy haritası (`--kip 2x2+z3`; yalnız numpy) |
| `degerlendir.sh` | Test seti üzerinde mAP@0.5, fps, gecikme |
| `model/model.onnx` | Teslim modeli (karma5). 8 bit TIDL yapıtı depoda yok: x86 benzetimindeki doğruluk kaybı çözülene kadar CPU yolu kullanılır (README, "TIDL 8 bit derleme" satırı). |
| `model/eski/yapitlar_gunduz/` | ESKİ modelin (`model/eski/gunduz1280_es_oku.onnx`) TIDL yapıtları; yeni model için kullanılamaz. `model/yapitlar/` yeni model derlenince oluşur |

## Adım 1 — İmaj ve ilk açılış

| | |
|---|---|
| Yap | Referans ortam T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04). İmaj yazma ve ilk açılış için T3 belgesindeki "Edge AI → Başlangıç" sayfası izlenir (komutlar bu belgede **DOĞRULANMADI**). |
| Sonra | `sudo apt update` ; `sudo apt install t3-gem-o1-edgeai git` ; `/boot/uEnv.txt` içindeki `overlays=` satırının sonuna boşlukla `k3-am67a-t3-gem-o1-edgeai-apps.dtbo` ; `sudo reboot` (önce `sudo cp /boot/uEnv.txt /boot/uEnv.txt.yedek`). |
| Denetle | Üç AYRI komut: 1) `sudo -i` 2) `source /opt/t3-edgeai-env` 3) `python3 -c "import onnxruntime as ort; print(ort.get_available_providers())"` |
| Beklenen | `source` satırı `SDK: 11_00_00` yazar; listede `TIDLExecutionProvider` vardır. `python3 -c "import cv2, numpy"` hatasız. |
| Olmazsa | TIDL yoksa: root musun, `source` yapıldı mı, overlay satırı doğru mu. `cv2` yoksa `requirements.txt` notuna bak. **`pip install onnxruntime` yapılmaz** (TIDL'siz sürüm hızlandırıcıyı kapatır). |

## Adım 2 — Kamerayı tanıtma

| | |
|---|---|
| Yap | Kart kapalıyken şerit kabloyu CSI0'a tak. `overlays=` satırına `k3-am67a-t3-gem-o1-csi0-imx219.dtbo` ekle (CSI1 için `...-csi1-imx219.dtbo`; var olanlar: `ls /boot/overlays/ \| grep csi`). `sudo reboot`, sonra `sudo /usr/local/bin/gem-camera-setup`. |
| Beklenen | `IMX219 Camera 0 detected`, `device = /dev/video-imx219-cam0`, `format = [fmt:SRGGB8_1X8/1920x1080]` (T3 kamera belgesindeki örnek). |
| Dikkat | Buradaki 1920x1080 istenen mod **değildir** (Adım 3). |
| Olmazsa | `dmesg \| grep -i imx219` boşsa kablo yönü / konnektör / overlay adı. |

## Adım 3 — Kamera modu: 3280 tam alan mı, orta kırpım mı? (en önemli adım)

Linux imx219 sürücüsünde 1920x1080 modu sensörün ortasından kırpımdır (yatay ~%58,5, dikey ~%43,8). 2x2 ölçümlerimiz
3280 genişlikte tam alan varsayımıyla yapıldı. 1920x1080'de hücreler 1,2 kat **büyütülür**; yeni piksel bilgisi
gelmez ve ölçülen kazanç beklenmemelidir.

| | |
|---|---|
| Yap | (a) `python3 src/kamera_dogrula.py` (yalnız okur). (b) `sudo python3 src/kamera_dogrula.py --kare-al --birak 3280x2464`: 3280x2464, 1920x1080, 1640x1232 modlarını sırayla kurar (sensör + CSI köprüsü + ticsi2rx, geri okuyarak), kare alır, fps ölçer, sonda 3280x2464'te bırakır. Yalnız mod kurmak: `sudo python3 src/kamera_dogrula.py --mod-kur 3280x2464` (kurulamazsa çıkış kodu 2 ve elle çalıştırılacak `media-ctl` satırları). (c) Gözle: 3280 karesinin iki kenarına birer işaret koy; 1920x1080 karesinde görünmüyorsa o mod kırpımdır. |
| Beklenen | 3280x2464: tam alan, ~15 fps (2 şerit). 1920x1080: kırpım, ~30 fps. Sayılar ana hat sürücüsünden; kartın çekirdeğinde **DOĞRULANMADI**. |
| Karar | 3280x2464 geliyorsa devam. Gelmiyorsa durum rapora yazılır; 1920x1080 ile alınan 2x2 sonucu "kazanç" diye sunulmaz. |
| Olmazsa | "Broken pipe": ara varlıkların (CSI köprüsü, ticsi2rx) biçimi de verilmeli (betik dener; 3280 için **DOĞRULANMADI**). "Device or resource busy": kamerayı kullanan başka süreç var. |

Elle kurulum (betik kuramazsa; varlık adları `media-ctl -p` çıktısından alınır):
```bash
sudo media-ctl -d /dev/media0 -p
sudo media-ctl -d /dev/media0 -V '"imx219 5-0010":0[fmt:SRGGB8_1X8/3280x2464 field:none]'
sudo media-ctl -d /dev/media0 -V '"<csi-bridge varlığı>":0[fmt:SRGGB8_1X8/3280x2464 field:none]'
sudo media-ctl -d /dev/media0 -V '"<ticsi2rx varlığı>":0[fmt:SRGGB8_1X8/3280x2464 field:none]'
sudo media-ctl -d /dev/media0 -p -e 'imx219 5-0010' | grep fmt     # 3280x2464 yazmalı
```
Sözdizimi kaynağı: TI `edgeai-gst-apps/scripts/setup_cameras.sh` (setup_imx219) ve T3 kamera belgesi; ikisinde de
3280x2464 örneği yok → **DOĞRULANMADI**. Çekirdekte akış yönlendirmesi varsa `:0` yerine `:0/0` gerekebilir.

## Adım 4 — Depoyu karta alma

`git clone` (ya da USB bellekle kopya). Kural: ONNX ile yapıt klasörü **aynı derlemeden** olmalıdır; `model/yapitlar/`
(şu an yok; Adım 5 ile oluşur) yalnız `model/model.onnx` için kullanılır. Kopya denetimi (kamerasız):
`python3 src/canli_3280.py --kaynak sahte --kare 5 --cihaz cpu`.

## Adım 5 — TIDL derleme (yalnız x86-64 Linux bilgisayarda)

**Teslim modeli (karma5) bu adım yapılmadan TIDL'de çalışmaz.** Yeni modelin yapıtları henüz yok; eski yapıtlar `model/eski/yapitlar_gunduz/` altında.
```bash
# x86-64 Ubuntu 22.04, bir kez: edgeai-tidl-tools 11_00_06_00 kurulumu (training/README.md)
python3 training/derle_tidl.py --model model/model.onnx --kalibrasyon KALIBRASYON_KLASORU --cikti YENI_YAPITLAR
```
Derlemeye yalnız sadeleştirilmiş ONNX verilir (Shape düğümü 0, dinamik Slice 0; `model/model.onnx` böyledir).
Beklenen: tek alt çizge, düğümlerin tamamı C7x'te (eski modelde 360/360). Derleme başarılı olunca `YENI_YAPITLAR`
`model/yapitlar/` yerine konur. Eski yapıtlar silinmez, `model/eski/` altına taşınır.
İlk gün derleme hazır değilse: yeni model `--cihaz cpu` ile, ya da eski model kendi yapıtlarıyla
(`--model model/eski/gunduz1280_es_oku.onnx --artifacts model/eski/yapitlar_gunduz`) çalıştırılır.

## Adım 6 — 8 bit (TIDL) kaybını ölçme

| | |
|---|---|
| Yap | Aynı test setinde iki koşu: `CIHAZ=cpu ./degerlendir.sh` (float, CPU) ve `CIHAZ=tidl ./degerlendir.sh` (8 bit, hızlandırıcı). İkisi de varsayılan `KIP=2x2` ile; tek çıkarım karşılaştırması için `KIP=tam`. |
| Bak | `sonuc.json`: `metrik_degeri`, `ek_metrikler.ap50_insan`, `duyarlilik_esik025`, `hizlandirici_kullanildi`. |
| Beklenen | karma5 için x86 8 bit benzetimde (jüri setinin 30 karesi, tam kare, insan AP50) 0,282 → 0,153 düştü (eski model, başka ölçütle: 0,663 → 0,610); kartta farklı çıkabilir. Kartta ölçülmeden sayı söylenmez. |
| Karar | Kayıp büyükse: tüm ağı 16 bit yeniden derleme (`derle_tidl.py --bit 16`; hız bedeli; katman bazlı 16 bit seçeneği betikte yok) ya da çalışma eşiğini düşürme (kesinlik bedeli). Ölçülen sayı README'ye yazılır. |
| Dikkat | Test seti 1920x1080'dir; 2x2 hücreler burada büyütülür. Bu adımda yalnız float ↔ 8 bit **farkına** bakılır. |

## Adım 7 — Canlı çalıştırma

Her satır ayrı yazılır (`sudo su ; source ...` tek satırı yanlıştır: `;` sonrası komutlar yeni kabukta çalışmaz):
```bash
sudo -i                              # root kabuğu
source /opt/t3-edgeai-env            # "SDK: 11_00_00" yazmalı
cd <depo>/takimlar/gozcu             # sudo -i ile ~ artık /root'tur; tam yol verilir
# 7a) kamerasız, hızlandırıcı denetimi
python3 src/canli_3280.py --kaynak sahte --kip tam --kare 30
# 7b) aynı, 5 çıkarım
python3 src/canli_3280.py --kaynak sahte --kip 2x2 --kare 30
# 7c) kamerayla, tarayıcı yayını açık (aynı ağdaki bilgisayarda http://<kart-adresi>:8080/)
python3 src/canli_3280.py --kaynak imx219-ham --kip 2x2 --port 8080
# 7d) sahne seçici (kamera sabit kalmalı; oynarsa betik yeniden başlatılır). Denendi, doğruluk ölçümünde tutmadı;
#     önerilmez (README → Denedik, tutmadı). Yalnız süre karşılaştırması için.
python3 src/canli_3280.py --kaynak imx219-ham --kip z14 --port 8080
```
`--kaynak imx219-*` akıştan önce sensörü 3280x2464'e kurar ve geri okur; kuramazsa açık hata verir ve durur
(1920x1080'e sessizce düşmez). Elle kurulduysa `--sensor-modu yok`.

| | |
|---|---|
| Beklenen | Açılışta `ÇALIŞMA YERİ: HIZLANDIRICI (TIDL)`; `kaynak karesi: 3280x2464 -> işlenen: 3280x1845 \| tam kare ölçeği 0.390 \| 2x2 hücre 1822x1025, ölçek 0.703`; iki saniyede bir fps / p50 / p95 satırı. |
| `CPU` yazıyorsa | `--artifacts` yolu, `source`, root yetkisi ya da yapıtın bu ONNX'e ait olup olmadığı denetlenir. Gizlenmez. |
| Kare gelmiyorsa | Önce T3 belgesindeki örnek `gst-launch-1.0 ... v4l2src device=/dev/video-imx219-cam0 ...` boru hattı elle denenir; betiğin yazdırdığı "boru komutu" elle çalıştırılır. Seçenekler: `--kaynak "boru:<komut>" --genislik 3280 --yukseklik 2464 --bicim rggb8`, `--kaynak imx219-isp` (tiovxisp; T3 imajında varlığı **DOĞRULANMADI**), OpenCV GStreamer'lıysa `--kaynak "gst:... ! appsink"`. |
| Renk bozuksa | `imx219-ham` ISP kullanmaz (kaba beyaz dengesi + gama). Renk çok bozuksa `imx219-isp` denenir; etkisi ölçülmedi. |
| Çok yavaşsa | `--kip tam` ile tek çıkarım süresine bakılır; `--kip z14` çıkarım sayısını azaltır (doğrulukta tutmadı, önerilmez); özet satırındaki `on_isleme_ms` A53'teki küçültme maliyetini gösterir. |

## Adım 8 — p95 gecikme ölçümü

`python3 src/canli_3280.py --kaynak imx219-ham --kip 2x2 --sure 120 --ozet olcum_2x2.json`; aynısı `--kip tam` ve
`--kip z14` ile. Ölçümde `--port` ve `--kaydet` kapalı olmalı (JPEG/mp4 kodlama A53'ü meşgul eder).
Özet: `fps`, `toplam_ms` / `model_ms` / `on_isleme_ms` / `gecikme_ms` için p50, p95, ortalama; `kaynak_fps` (~15 olmalı),
`toplam_cikarim`. İlk 3 kare sayılmaz. `gecikme_ms` karenin Python'a ulaşmasından sonuca kadardır; sensör pozlaması,
CSI ve ekrana çizim dahil değildir (uçtan uca gecikme değildir).

## Adım 9 — Demo kaydı

Yedek kayıt: `python3 src/demo_kaydet.py --kaynak imx219-ham --kip 2x2 --sure 70 --port 8080`.
Yarışmanın istediği video bu dosya değildir: kesintisiz, kurgusuz, kartın ve düzeneğin göründüğü tek çekim
(`docs/demo_senaryosu.md`). Yüz ve plaka seçilemeyecek uzaklıkta kalınır.

## Adım 10 — Bitirirken

Her ölçülen sayının yanına: makine (kart/bilgisayar), hızlandırıcı (TIDL/CPU), model, kip (tam/2x2/z14), eğitim
çözünürlüğü (1280) ve bakılan çözünürlük (3280x1845 → ×0,390 / hücre ×0,703). README'deki "Kart üstünde ölçülecek"
satırları gerçek sayılarla doldurulur.

## Bilinen riskler

| Risk | Durum | Çıkış yolu |
|---|---|---|
| Kamera 1920x1080 = orta kırpım | Sürücü kaynağından biliniyor; kartta doğrulanmadı | Adım 3 |
| 3280x2464 en çok ~15 fps (2 şerit) | Sürücü formülünden | Darboğaz büyük olasılıkla çıkarım; ölçülür |
| 8 bit kaybı | Bilgisayar benzetimi; TIDL kartta ölçülmedi | Adım 6 |
| ISP'siz renk (imx219-ham) | Ölçülmedi | `imx219-isp` ya da pozlama/kazanç ayarı |
| A53'te 8 MP kareyi Python'da işlemek | Ölçülmedi | `on_isleme_ms`; gerekirse donanımda küçültme |
| Z14 eşiği (24 px) kameranın lensine bağlı | Kart lensiyle ölçülmedi | Bilinen uzaklıkta bilinen boyla piksel ölçümü |
