# Gözcü: sahnesine kendini ayarlayan arama-kurtarma kamerası (T3 Gemstone O1)

Gözcü, T3 Gemstone O1 kartına bağlı, yüksekten bakan sabit bir kamerada insan ve taşıt arar. Arama-kurtarma alanında insanlar çoğu zaman uzakta ve küçüktür. Bu yüzden üç şey yaptık: (1) yüksekten bakan görüntüye uygun bir modeli kendimiz eğittik, (2) kareyi tam kare + 2×2 parça olarak tarayıp uzak küçük insanı büyüttük, (3) kamera sabit olduğu için sahnedeki insan boyunu çalışırken öğrenip tespit puanını buna göre düzelten, eğitim gerektirmeyen bir sahne boy önseli (Z3) ekledik (ölçümlerimizde kazanç, satıra göre boy eğiminden değil sahnenin tipik insan boyundan geliyor; Sonuçlar → Z3 küçültme koşulunda). Konuma bağlı boy önseliyle yeniden puanlama fikri yayında vardır (Lee ve ark., ECCV 2016); Z3'ün farkı yalnız etiketsiz ve çevrim içi kurulmasıdır (Sonuçlar → İlgili çalışmalar ve fark). İHA/drone görüntüleri yalnız hedef kullanım alanını ve eğitim verisinin bir kısmını tanımlar; yarışma düzeneği drone değildir.

## Ne yaptık: doğruluk merdiveni

Jüri test seti (`test-seti/`, NOMAD, 100 kare), bilgisayarda CPU ile float ONNX, `degerlendir.sh`:

| Adım | Model | Kip | İnsan AP@0.5 |
|---|---|---|---:|
| Başlangıç | eski model (VisDrone + Okutama-Action) | tam kare | 0,130 |
| + 2×2 tarama | eski model | tam kare + 2×2 | 0,247 |
| + kendi eğittiğimiz model | karma5 | tam kare | 0,368 |
| **Teslim (varsayılan)** | **karma5** | **tam kare + 2×2** | **0,462** |

Metrik notu: `degerlendir.sh` mAP@0.5'i, etiketi olan sınıfların AP@0.5 ortalaması olarak hesaplar. Bu test setinde taşıt etiketi yoktur (taşıt etiket sayısı 0). Bu yüzden yukarıdaki mAP@0.5 değerleri **fiilen yalnız insan AP@0.5'tir**. Modelin verdiği taşıt kutuları bu sette yalnız kesinliği etkiler.

Z3 (sahne boy önseli; kodda "boy haritası") ardışık kareler ister. Jüri test seti birbirinden bağımsız tek karelerden oluşur; Z3 bu sette etkisizdir ve kullanılmaz. Z3'ün ölçümü kendi çektiğimiz sabit kamera videolarında yapıldı ve yayımlanmış beş MOTChallenge sabit kamera dizisinde tekrarlandı (aşağıda, Sonuçlar → Z3 sahne boy önseli ve Z3 açık veri tekrarı); kartın küçültme koşulu ve en küçük insanlar için ayrı ölçüm: Sonuçlar → Z3 küçültme koşulunda.

## Problem ve kullanım senaryosu

Arama-kurtarma alanını yüksek açıdan gören sabit bir kamerada küçük görünen insanları ve taşıtları tespit etmek hedeflenir. İHA/drone görüntülerindeki benzer bakış açısı, hedef kullanım senaryosunu ve eğitim verisi kaynaklarından VisDrone ile Okutama-Action'ı açıklar.

Çıkarımın kartta yapılması; ağ bağlantısı olmasa da çalışmayı, uzak sunucuya gidiş-dönüş beklenmediği için düşük gecikmeyi ve ham görüntü göndermeye kıyasla düşük bant genişliği kullanımını sağlar. Görüntü cihazdan çıkmadığı için mahremiyet riski de azalır.

## Donanım düzeneği

- Kart: T3 Gemstone O1 (TI AM67A), T3 Gemstone OS Minimal v2026.1.
- Kamera: karta bağlanan sabit konumlu kamera (IMX219, 3280×2464 kipi, ortadan 16:9 kırpım 3280×1845); yarışma sunumunda canlı çevre görüntüsü kullanılacak.
- Kart henüz elimizde değil. Canlı görüntü, kart üstü tespit çıktısı ve düzenek fotoğrafı yok; kartta yapılacak ölçümlerin tamamı aşağıdaki "Kartta ölçülecekler" tablosunda.

## Kurulum ve çalıştırma

Referans yazılım ortamı T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) ve t3-gem-o1-edgeai 11.0'dır. Kurulumdan sonra uygulama internet bağlantısı olmadan çalışır; çalışma sırasında indirme yapmaz.

Aşağıdaki komutlar kartta (Linux) çalışır; `olcum/calistir.py` Windows'ta çalışmaz (`unshare`/`ip` ve root ister).

1) Bir kez: paketler, hızlandırıcı overlay'i, depo.

```bash
sudo apt update
sudo apt install t3-gem-o1-edgeai git
sudo cp /boot/uEnv.txt /boot/uEnv.txt.yedek
# /boot/uEnv.txt içindeki overlays= satırının sonuna boşlukla şunu ekleyin: k3-am67a-t3-gem-o1-edgeai-apps.dtbo
# (CSI kamera için ayrıca k3-am67a-t3-gem-o1-csi0-imx219.dtbo; ayrıntı docs/kart_gunu.md Adım 1-2)
sudo reboot
git clone https://github.com/<kullanici-adi>/challenge-01.git    # takımın fork'u (adı değiştirilmediyse challenge-01)
cd challenge-01
```

2) Jüri değerlendirmesi (depo kökünde; önce şablon denetimi, sonra test seti koşusu):

```bash
sudo python3 olcum/kontrol.py --takim gozcu
sudo python3 olcum/calistir.py --takim gozcu
```

3) Canlı demo (ayrı terminalde; sürekli çalışan bir sunucudur, **Ctrl+C ile durur**). Satırlar root kabuğunda ayrı ayrı yazılır:

```bash
sudo -i
source /opt/t3-edgeai-env
cd <depo-yolu>/challenge-01
python3 takimlar/gozcu/src/canli_3280.py --kaynak imx219-ham --kip 2x2 --port 8080
```

Kart günü adımları (kamera modu, derleme, ölçüm, demo): `docs/kart_gunu.md`.

**Çıkarım kipleri** (`--kip`, değerlendirmede `KIP=`):

| Kip | Ne yapar | Kare başına çıkarım | Ne zaman |
|---|---|---:|---|
| `2x2` (**varsayılan**) | tam kare + %20 örtüşen 2×2 parça | 5 | her zaman; jüri test seti |
| `tam` | yalnız tam kare | 1 | hız gerektiğinde |
| `2x2+z3` | 2x2 + Z3 sahne boy önseli (kodda boy haritası; insan puanı düzeltme, `src/boy_haritasi.py`; insan için varsayılan çıkış eşiği 0,25^0,7 ≈ 0,379, EK v9.23a) | 5 | sabit kamera, ardışık kareler (`tespit.py`, `canli_3280.py`) |
| `z14` | tam kare + sahne seçicinin gerekli gördüğü parçalar (`src/sahne_secici.py`) | 1–5 | denendi, geçerli ölçümde tutmadı; önerilmez (Sonuçlar → Denedik, tutmadı) |

Kartın CSI kamerası için `src/canli_3280.py`, USB kamera için `src/canli.py` kullanılır. `2x2+z3` ve `z14` kiplerinde kamera yer değiştirirse betik yeniden başlatılmalıdır (öğrenilen harita o sahneye aittir).

**Hızlandırıcı yokken: CPU'ya düşüş ve süre koruması.**

- `CIHAZ=oto` (varsayılan; `tespit.py`, `degerlendir.py`, `canli.py`, `canli_3280.py`): `model/yapitlar/` yoksa, onnxruntime'da `TIDLExecutionProvider` yoksa, yapıt klasöründeki `model_ozeti.json` (`training/derle_tidl.py` yazar; derlenen ONNX'in adı ve SHA256'sı) `model/model.onnx`'in SHA256'sıyla tutmuyorsa ya da TIDL oturumu hata verirse, nedeni stderr'e yazılır ve CPU'da devam edilir (`sonuc.json` → `hizlandirici_kullanildi: 0`). TIDL oturumu açılınca sabit bir girişle ilk çıkarım (duman testi) yapılır; istisna, çıktı sayısı/şekil uyuşmazlığı, NaN/sonsuz ya da tümü sıfır çıktı olursa da aynı şekilde CPU'ya düşülür (`src/tespit.py`, `src/canli_3280.py`). CPU çıktısıyla sayısal fark denetlenmez (8 bit kayıp eşiği kartta ölçülmedi); TIDL'nin süreci çökertmesi yakalanamaz. Kartsız sınama: `python src/sahte_tidl_sinama.py` sahte bir TIDLExecutionProvider ile 6 durumu (sağlam + 5 bozukluk) iki sınıfta, `oto` ve `tidl` için sınar (bilgisayarda 22/22 geçti). `CIHAZ=tidl` aynı durumlarda hata verip durur.
- CPU'da 2×2, tam kareden yaklaşık 5 kat yavaştır (bilgisayarda 100 karede kare başına 347 ms ve 72 ms). `olcum/calistir.py`, `degerlendir.sh`'i varsayılan olarak 1800 sn sonra durdurur (`--zaman-asimi`). Bu yüzden hızlandırıcı kullanılmıyorsa ilk `TAHMIN_KARE` (varsayılan 5) karenin süresinden toplam süre tahmin edilir. Tahmin `SURE_ESIGI`'ni (varsayılan 1440 sn, 1800'ün %80'i) aşıyorsa değerlendirme baştan **kademeli** yapılır (13 Aralık'tan beri; önceden tüm kareler tam kareye geçiyordu): önce 100 karenin hepsi tam kareyle ölçülür (her kare en az bir kez değerlendirilir; bu ilk geçişin içinde ayrıca süre denetimi yoktur, kartın A53 işlemcisinde süresi ölçülmedi), sonra kalan bütçeyle dosya sırasıyla karelere 2×2'nin 4 parçası eklenir (tam kare yeniden çalıştırılmaz; parça eklenen karenin sonucu 2×2 ile birebir aynıdır). Bir kareye parça eklenmeden önce "geçen süre + 1,2 × ortalama ekleme süresi ≤ `SURE_ESIGI`" denetlenir. `sonuc.json` → `ek_metrikler`: `kip_no` (kullanılan kip: 0 tam, 1 2×2, 2 z14; kademelide 0; 3 = 2×2+z3 kodda tanımlıdır ama `degerlendir.sh`'de seçilemez, çünkü ardışık kare ister), `istenen_kip_no`, `kip_gecisi` (1 = koruma devreye girdi), `parca_eklenen_kare` (yalnız kademelide), `tahmini_sure_sn`, `sure_esigi_sn`. `SURE_ESIGI=0` korumayı kapatır.
- Bilgisayarda denetim (12 Aralık, Windows, CPU): varsayılan koşu yine **0,4616** verdi (tahmin 45,7 sn, gerçek süre 45,5 sn, geçiş yok). `SURE_ESIGI=10` ile zorlanan koşuda `kip_gecisi: 1`, `kip_no: 0` yazıldı ve sonuç `KIP=tam` koşusuyla aynı çıktı (0,3677). İki `sonuc.json` da `olcum/calistir.py`'nin sonuç doğrulayıcısından geçti.
- Kademeli korumanın sınaması (13 Aralık, aynı bilgisayar; bu koşuda varsayılan 2×2 0,4616, tahmin 64,9 sn): bütçe yaklaşık yarıya indirilerek (`SURE_ESIGI=40`) iki koşu yapıldı: 38/100 kareye parça eklendi → **0,4183**, 31/100 → **0,4175**; ikincisinde toplam süre 39,7 sn (bütçe 40). Eklenen kare sayısı makine yüküne göre değişir. Uç durumlar: bütçe sınırsızken 100/100 kare → 0,4616 (kesinlik/duyarlılık 0,3264 / 0,4563, 2×2 ile birebir), bütçe 0 → 0/100 → 0,3677 (tam kare ile birebir); `SURE_ESIGI=10` → 0/100, 0,3677 (toplam 20,5 sn; tam kare geçişi bitmeden bütçe dolmuştu). Üç kademeli koşunun `sonuc.json`'u sonuç doğrulayıcısından geçti. A53'teki gerçek süre ölçülmedi.

## Model

Teslim modeli kendi eğittiğimiz **karma5**'tir.


- **Mimari:** Ultralytics YOLO26n, 2 sınıf (0 = taşıt, 1 = insan), 1280×736 giriş, 2.389.978 parametre (Conv+BN birleşik, Ultralytics özeti). Model ham özellik haritaları üretir; kutu çözme `src/tespit.py` içinde yapılır.
- **Biçim:** ONNX opset 17 (`model/model.onnx`). Ayrıntı: `model/README.md`.
- **Eğitim zinciri:** COCO ile önceden eğitilmiş YOLO26n aşamalı olarak ince ayarlandı: VisDrone-DET gündüz → VisDrone + Okutama-Action (eski teslim modeli) → NOMAD → karma5. Dört aşamanın ayarları `training/egit_yolo26n.py` içinde (aşama 4 = karma5).
- **karma5 verisi:** 48.834 satırlık eğitim listesi (46.857 tekil kare, 141.783 insan kutusu): VisDrone-DET, Okutama-Action, NOMAD, Tulpar TRAIN, TEKNOFEST HYZ 2025 oturum kareleri ve takımın elle etiketlediği TEKNOFEST 2026 örnek videosu. Tam kareler (1280'e küçültülmüş) ve 4K karelerden kartın 2×2 geometrisiyle kesilen parçalar birlikte. Kaynak bazında satır/kare sayıları ve lisans durumu: `model/README.md`; kaynak sürümleri, bölme kuralı, sızıntı denetimleri ve liste dosyasının SHA256 özeti: `docs/egitim_manifestosu.md`. Sınıflar taşıt/insan olarak birleştirildi. Veri depoda paylaşılmıyor.
- **Eğitim ayarları (karma5):** başlangıç NOMAD aşamasının ağırlığı, giriş 1280, AdamW, öğrenme oranı 0,0003, warmup 1, yığın 6, ölçek artırımı 0,3, en çok 300 tur ve erken durdurma (sabır 20); doğrulamada en iyi tur seçildi (doğrulama mAP50 0,686). Değerler ağırlık dosyasının eğitim kaydından okundu. Not: 1. aşama (VisDrone) erken durdurmasız, sabit 40 turdur. Tek ekran kartlı bilgisayarda eğitildi. Betikler: `training/egit_yolo26n.py` (YOLO26n), `training/yolox/` (YOLOX yedeği); dönüştürme ve derleme `training/` altında.
- **Çözünürlük:** eğitim 1280. Kartta bakılan kare 3280×1845: tam kare ×0,39, 2×2 parça ×0,70 küçültülerek modele girer.
- **Metrik seçimi:** mAP@0.5. Küçük nesnelerde birkaç piksellik konum farkı IoU'yu belirgin etkileyebildiği için 0,5 IoU eşiği seçildi. Sınıf bazında AP, her sınıfın etiket sayısı ve 0,25 çalışma eşiğinde kesinlik/duyarlılık da `sonuc.json`'a yazılır.
- **Eşik politikası:** mAP, puan eşiğinden bağımsızdır (tespitler 0,001 eşiğinde alınır, eğri bütünüyle hesaplanır). 0,25 yalnız kesinlik/duyarlılık için sabit bir raporlama noktasıdır; bir doğrulama kümesinde eşik taranarak seçilmedi. Ultralytics'in tahmin varsayılanıyla aynı değerdir (`ultralytics/cfg/default.yaml`, 8.4.220: predict 0,25). Bedeli: jüri test setinde 0,25'te tam kare kesinlik 0,4675 / duyarlılık 0,3495, 2×2 kesinlik 0,3264 / duyarlılık 0,4563 (parçalar ek doğru tespitle birlikte ek yanlış alarm da getirir). Bu kesinlik taşıt tespitlerini de sayar; sette taşıt etiketi olmadığı için ≥ 0,25 taşıt tespitlerinin hepsi (tam kare 19, 2×2 43) yanlış alarmdır. Yalnız insan sınıfında: tam kare 58 tespitten 36 doğru, kesinlik 0,621 / duyarlılık 0,350; 2×2 101 tespitten 47 doğru, kesinlik 0,465 / duyarlılık 0,456 (103 insan; `degerlendir.sh`'in `tahminler.json`'undan sayıldı). Kartta canlı kullanım için eşik ayrıca seçilmelidir.
- **Taşıt AP:** jüri setinde ölçülemez (taşıt etiketi 0). Doğrulama listesinde (`karma5_dogrulama`, 582 kare, 1280'e, Ultralytics val; 12.158 taşıt / 8.134 insan kutusu): taşıt AP50 **0,779**, insan AP50 0,591, mAP50 0,685. Bu liste en iyi turun seçiminde kullanıldığı için bağımsız test değildir. Ayrıntı: `model/README.md`.
- **OpenCV olmadan:** Kart imajında (t3-gem-o1-edgeai 11.0) OpenCV'nin hazır gelip gelmediğini depodaki yarışma belgelerinden doğrulayamadık (şablonun `requirements.txt`'i `opencv-python-headless`'i yalnız örnek satır olarak verir). Bu yüzden `src/tespit.py` ve `src/degerlendir.py` cv2 yoksa Pillow ile çalışır: okuma `Image.open`, küçültme BOX (alan ortalaması), büyütme BILINEAR, NMS numpy. `kurulum.sh` ikisi de yoksa açık hata verir. Ölçüm (bilgisayar, CPU, float, jüri test seti 100 kare; Pillow yolu `GOZCU_CV2=0` ile zorlandı; OpenCV 5.1.0, Pillow 13.0.0):

  | Kip | cv2 yolu: mAP@0.5 (kesinlik / duyarlılık @0,25, ms/kare) | Pillow yolu | Fark (mAP) |
  |---|---|---|---:|
  | tam kare + 2×2 | **0,4616** (0,3264 / 0,4563, 347) | 0,4626 (0,3197 / 0,4563, 406) | +0,0010 |
  | tam kare | 0,3677 (0,4675 / 0,3495, 72) | 0,3745 (0,4691 / 0,3689, 82) | +0,0068 |

  JPEG çözme iki yolda 100 karenin hepsinde bit bit aynı çıktı; fark küçültme yönteminden (INTER_AREA ↔ BOX) ve 2×2'de NMS uygulamasından (cv2.dnn.NMSBoxes ↔ numpy) gelir. README'deki sayılar cv2 yoluyladır. Hangi yolun kullanıldığı `sonuc.json` → `ek_metrikler.goruntu_kutuphanesi_no` alanında yazılır (0 cv2, 1 Pillow).
- **Sızıntı denetimi:** karma5 eğitiminde NOMAD kareleri var. Jüri test setinin 25 NOMAD dizisinin hiçbiri karma5 eğitim listesinde yok (12 Aralık'ta denetlendi).
- **Kar hakkında:** karma5'in eğitim verisinde karlı zeminli az sayıda drone karesi var (eğitim satırlarının yaklaşık %0,5'i). Etiketli gerçek kar yağışı ya da sabit kamera kar görüntüsü yok. VisDrone ve Okutama-Action'da kar sahnesi olup olmadığı doğrulanmadı.

## Sonuçlar

Özet tablo en üstteki doğruluk merdivenidir. Aşağıda her adımın ayrıntısı, Z3 ölçümü, kartta ölçülecekler ve tutmayan denemeler var. Sayıların tamamı bilgisayar ölçümüdür (kart henüz yok).

### 2×2 tarama: uzak küçük insan için

Model tam karenin yanında, kareyi %20 örtüşen 2×2 parçaya bölüp her parçayı da ayrı çalıştırır. Parça kenarına değen (kesilmiş) kutular atılır, kalanlar sınıf bazında NMS (IoU 0,5) ile birleştirilir. Kartın 3280×1845 karesinde tam kare ×0,39 küçülürken parça (1822×1025) ×0,70 küçülür; yani parça, tam karenin küçültmede kaybettiği ayrıntıyı geri getirir. Bedeli kare başına 5 çıkarımdır (bilgisayar CPU'sunda karma5 ile jüri test setinin 100 karesinde kare başına 347 ms; tam kare 72 ms; ölçüm: Model → OpenCV olmadan tablosu. Süre makinedeki başka yüke göre değişir).

| Küme (bilgisayar, CPU, float, karma5) | Tam kare | Tam kare + 2×2 |
|---|---:|---:|
| NOMAD kilitli test, 3280 genişlik, 100 görüntü (103 insan) | 0,375 | **0,453** (fark +0,078, %95 GA [+0,014, +0,157]) |
| Jüri test seti, 1920×1080, 100 kare | 0,368 | **0,462** |

Jüri test setinin irtifa kırılımı (AP sütunlarını `degerlendir.sh` kendisi üretir: `sonuc.json` → `ek_metrikler.ap50_insan_a30/_a50/_a70`; irtifa `test-seti/kaynak.csv`'den okunur):

| İrtifa | Kare | İnsan kutusu | AP@0.5 tam kare | AP@0.5 tam kare + 2×2 | Duyarlılık (eşik 0,25) tam kare → 2×2 |
|---|---:|---:|---:|---:|---:|
| 30 m | 28 | 28 | 0,668 | 0,664 | 0,607 → 0,643 |
| 50 m | 48 | 48 | 0,313 | 0,496 | 0,313 → 0,500 |
| 70 m | 24 | 27 | 0,146 | 0,162 | 0,148 → 0,185 |
| **Tümü** | **100** | **103** | **0,368** | **0,462** | **0,350 → 0,456** |

Bu setin sınırları: (a) jüri test seti 1920×1080'dir; parçalar (1067×600) modele 1,2 kat **büyütülerek** girer, yeni piksel bilgisi gelmez. Buradaki kazanç hedef düzenin kazancı sayılmaz; hedef düzene yakın olan 3280 genişlikli NOMAD satırıdır. (b) İki küme de drone görüntüsüdür (30–70 m irtifa). Hedef senaryomuz yüksekte duran sabit kameradır; bu setler yalnız genellemeyi gösterir. (c) 70 m'de kişiler model girişinde birkaç piksel kaplar; sonuç hâlâ zayıftır.

### Z3 sahne boy önseli: sahneden insan boyunu öğrenmek

Sabit kamerada bir insanın görüntüdeki boyu, ayağının bulunduğu satıra bağlıdır: uzakta (üstte) küçük, yakında (altta) büyük. Z3 bu ilişkiyi çalışırken doğrusal bir haritayla öğrenir (aşağıdaki ölçümler kazancın bu eğimden değil, haritanın taşıdığı tipik insan boyundan geldiğini gösterdi: Z3 ek çözümleme ve Z3 küçültme koşulunda):

1. Aynı sahnede daha önce görülen güvenilir insan tespitlerinden (puan ≥ 0,5) "boy = a · y_alt + b" doğrusu kestirilir (boy = max(yükseklik, genişlik), yatan kişi cezalanmasın). En az 8 nokta ve kare yüksekliğinin %10'u kadar satır yayılımı gerekir; iki tur aykırı nokta ayıklanır.
2. Yeni bir insan tespitinin boyu beklenene uyuyorsa (oran 0,67–1,5) puanı yükseltilir (p → p^0,7); çok uyumsuzsa (oran < 0,4 ya da > 2,5) yarıya indirilir.
3. Şimdiki karenin tespitleri haritaya ancak karar verildikten sonra eklenir (yalnız geçmiş kareler kullanılır; canlı akışta çalışabilir).

Eğitim gerektirmez, ek çıkarım yapmaz, yalnız numpy kullanır (`src/boy_haritasi.py`). Parametreler ölçümden önce kayda geçirildi ve sonra değiştirilmedi.

**Yöntem:** kendi çektiğimiz karlı sabit kamera videoları (elde 4K çekim, yazılımla sabitlendi, 3280×1845'e küçültüldü) "durak" (kameranın sabit kaldığı aralık) birimine bölündü. Ayar, doğrulama ve test bölmesi videolara bakmadan yapıldı. Adaylar ve kabul ölçütü ön kayda yazıldı (`docs/on_kayit_z3.md`, SHA256 özetleriyle); test bir kez koşuldu. Güven aralıkları durak düzeyinde küme bootstrap ile hesaplandı. Model karma5 ara ağırlığı (eğitim 1280), bakılan kare 3280×1845, bilgisayar CPU'su, float. Taban: 2×2.

| Ölçüm (Z3 − 2×2, insan AP@0.5) | Tüm kişi | Zor kişi (duran/oturan/yatan/örtülü) |
|---|---:|---:|
| Ayar videosu (5 durak) | +0,018 [+0,012, +0,022] | +0,027 [+0,018, +0,040] (5/5 durakta artı) |
| Doğrulama (1 durak, 24 kare; yalnız nokta tahmini) | +0,025 | +0,007 |
| **Kilitli TEST (144 kare, 6 durak)** | **0,431 → 0,458 (+0,028, %95 GA [+0,013, +0,059])** | **+0,033 (GA [−0,009, +0,066], anlamlı değil)** |

Okuma: tüm kişilerde durak bootstrap GA'sı sıfırın üstünde; durak düzeyindeki permütasyon testi ise anlamlı değil (aşağıda). Ön kayıttaki ana kabul ölçütü (zor kişide ≥ +0,03 ve GA alt ucu > 0) ise GA alt ucu negatif olduğu için **geçilmedi**. Test küçüktür: 263 kişi, 23 zor kişi. Artış, ayar videosuyla aynı manzaradaki 3 duraktan geldi; yeni manzaradaki kişili tek durakta fark 0, kalan iki durakta fark hesaplanamadı. Bu testte tam kare (0,448) 2×2'den (0,431) yüksekti; kişiler büyüktü (tam kare model girişinde 16 pikselin altında kişi yok). Bu yüzden Z3 varsayılan değil, sabit kamera için seçenek (`--kip 2x2+z3`).

**Ön kayıttaki permütasyon ve Holm sonucu:** Ön kayıt, durak başına farklar üzerinde işaret çevirmeli kesin permütasyon ve iki aday (Z3 birincil, Z9 ikincil) için Holm düzeltmesi öngörüyordu. 6 durağın bazılarında hedef kişi olmadığı için fark tanımsızdır; permütasyon tüm kişide 4 durak (2⁴ = 16 işaret), zor kişide 3 durak (2³ = 8 işaret) üzerinden yapıldı. Tek yönlü p: Z3 tüm kişi 0,125 (3/4 durakta artı, biri 0), zor kişi 0,25 (2/3 durakta artı, biri 0); Z9 tüm kişi 0,5625, zor kişi 0,75. Holm sonrası: Z3 tüm kişi 0,25, zor kişi 0,50; Z9 0,5625 ve 0,75. Bu kadar az durakla en küçük ulaşılabilir p tüm kişide 1/16, zor kişide 1/8'dir; Holm'la ikiye katlanınca 0,125 ve 0,25 olur. Yani bu test, durak düzeyinde α = 0,05'te anlamlı sonuç veremeyecek kadar küçüktür (ön kayıtta α yazılmadı). İki ölçü farklı soruyu yanıtlar: bootstrap GA havuzlanmış AP farkının belirsizliğini, permütasyon ise artışın duraklar arasında tutarlı olup olmadığını sınar.

**Bilinen yanlılık ve sınırlar:** (1) Test karelerinin etiketi, karma5 2×2 çıktısından alınan ön etiketin elle kontrol edilmesiyle hazırlandı. Ön kayıtta yazıldığı gibi bu, ölçümü 2×2 tabanının lehine yanlı yapabilir; yanlılığın büyüklüğü ölçülmedi. (2) Z3 testi karma5'in **ara ağırlığıyla** (`karma5_K1_ara_best_11ara.pt`) yapıldı; ön kayıt modeli böyle sabitledi. Teslim modeli (`model/model.onnx`) karma5 eğitiminin son en iyi ağırlığıdır (`karma5_K1_best_kopya.pt`). Z3'ün kazancı teslim ağırlığıyla kendi çekimlerde ölçülmedi; açık veri tekrarında ölçüldü (aşağıda). (3) Test bölümünde 6 durak 5 fps ile işlendi: toplam 624 akış karesi. Z3 haritası bu karelerin hepsiyle, yalnız geçmişe bakarak güncellenir; AP ise yalnız elle kontrol edilmiş 144 karede (durak başına 24) hesaplanır. "624" ile "144" bu yüzden farklıdır.

**Yeniden hesaplama:** kilitli testin durak bazında görüntüsüz verisi `docs/sonuclar/` altındadır (`z3_test_duraklar.csv`: durak başına kare/kişi sayısı; `z3_test_tespitler.csv`: her tespitin puanı ve eşleşip eşleşmediği; video adları yerine durak 1–6). `python src/analiz/bootstrap_durak.py` bu dosyalardan yukarıdaki AP'leri, farkları ve %95 GA'ları (tüm kişi [+0,013, +0,059], zor kişi [−0,009, +0,066]) birebir yeniden üretir; durak başına farkı, kesin permütasyon p'sini ve Holm sonucunu yazar (Z9'un durak başına farkları betikte sabit olarak durur, çünkü Z9 tespitleri CSV'de yok).

**Kişisel veri** (ayrıntı: `docs/kisisel_veri.md`): Z3 ölçümünde kullanılan kendi çekimlerimiz kamuya açık alanda, sabit yüksek bir noktadan çekildi. Görüntülerdeki yoldan geçenlerden rıza alınmadı; bu yüzden videolar ve kareler yayımlanmadı, depoda yok ve üçüncü kişilerle paylaşılmadı. Depoda yalnız toplu sayısal sonuçlar var. Kişilerin kimliği ve yaşı bilinmiyor; kimlik tespiti yapılmadı. Jüri isterse bu ölçüm değerlendirme dışı bırakılabilir; Z3'ün açık veride tekrarı aşağıdadır (Z3 açık veri tekrarı). Demo ve teslim videosu yalnız yazılı rızası alınmış yetişkin takım üyeleriyle, kontrollü bir alanda çekilecek.

**Canlı akışta bellek sınırı:** boy haritası en çok son 2000 noktayı tutar (`src/boy_haritasi.py`), böylece saatlerce süren akışta bellek ve süre büyümez. Ölçüm videolarında bir durakta biriken en çok nokta 797 olduğu için bu sınır ölçülen sonucu değiştirmez; ayar (1007 akış karesi) ve test (624 akış karesi; AP bunların içindeki 144 elle kontrol edilmiş karede) bölümlerinde sınırlı sürüm ölçüm koduyla birebir aynı puanları verdi.

### Z3 açık veri tekrarı (MOTChallenge sabit kamera dizileri)

**Açık veri tekrarı; çözünürlük kart senaryosundan küçük.** Kendi çekimlerimiz yayımlanamadığı için Z3, aynı kilitli parametrelerle (yeni parametre ya da ayar yok) yayımlanmış beş sabit kamera dizisinde yeniden ölçüldü. Ön kayıt koşudan önce yazıldı (`docs/on_kayit_z3_acik.md`); veri, lisans ve atıf: `docs/veri_kaynagi_acik.md` (CC BY-NC-SA 3.0; görüntü/video depoda yok). Model: teslim ağırlığı (karma5 son en iyi, `karma5_K1_best_kopya.pt`), eğitim 1280 px; bilgisayar CPU'su, fp32. Taban: 2×2. Ölçüt: tüm kişi AP@0.5.

**Bu tekrar neyi sınar, neyi sınamaz:** (a) Yalnız **tüm kişi** ölçütünü sınar. Kendi testimizde ön kayıtlı **ana** ölçüt **zor kişi**ydi (duran/oturan/yatan/örtülü) ve **geçilmedi** (yukarıda); MOT etiketlerinde bu tanım yok, zor kişi ölçütü açık veride **sınanmadı**. (b) Açık veride kare modele **küçültülerek değil büyütülerek** girer (aşağıda Sınırlar (1)); kartın senaryosu (3280'den küçültülen uzak, küçük insan) bu tekrarda yoktur. (c) Bu yüzden sonuç, Z3'ün yönünün başka sabit kamera sahnelerinde de tuttuğunu gösterir; kart senaryosunda kazanç kanıtı değildir.

| Dizi | Bakılan kare | Kare (adım) | Etiketli kişi | 2×2 | 2×2 + Z3 | Fark (ön kayıtlı koşu: PyTorch, sınırsız harita) | Fark (teslim kod yolu: ONNX, sınır 2000) | Sınırın devrede olduğu kare |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MOT17-02 | 960×540 | 100 (6) | 3092 | 0,307 | 0,332 | +0,025 | +0,025 | 0 |
| MOT17-04 | 960×540 | 175 (6) | 7920 | 0,558 | 0,596 | +0,038 | +0,038 (Z3 0,5962 ↔ 0,5964) | 82 |
| MOT17-09 | 960×540 | 88 (6) | 891 | 0,493 | 0,551 | +0,058 | +0,058 | 0 |
| MOT20-01 | 960×540 | 86 (5) | 3982 | 0,521 | 0,558 | +0,037 | +0,037 | 0 |
| PETS09-S2L1 | 768×576 | 795 (1) | 4650 | 0,930 | 0,933 | +0,003 | +0,003 | 480 |
| **Havuzlanmış (5 dizi)** | | 1244 | 20535 | **0,605** | **0,632** | **+0,028, %95 GA [+0,011, +0,043]** | **+0,0275, %95 GA [+0,0112, +0,0429]** (ön kayıtlı: +0,0276, [+0,0112, +0,0430]) | |

GA dizi düzeyinde bootstrap ile (2000 tekrar). 5/5 dizide artı; ön kayıttaki ölçüte göre (fark > 0 ve GA alt ucu > 0) sonuç **"tekrarlandı"**. Ek olarak (ön kayıtta yoktu): dizi başına farklar üzerinde kesin işaret permütasyonu, 5 dizi, 2⁵ = 32 işaret, tek yönlü **p = 1/32 = 0,031** (5 diziyle ulaşılabilecek en küçük değer; ara ağırlıkta da 0,031). Yalnız 5 kümeyle yüzdelik bootstrap GA'sının kapsamı düşük olabileceği için bu p birlikte verildi; `src/analiz/bootstrap_durak.py --z3-acik` yazar. Ara ağırlıkla (`karma5_K1_ara_best_11ara.pt`, kendi çekim testinde kullanılan) da benzer: +0,029, GA [+0,013, +0,043], 5/5 dizide artı. Teslim ağırlığıyla Z3 ilk kez bu tekrarda ölçüldü.

**Teslim kod yolu doğrulaması (13 Aralık; yeni seçim değil):** Ön kayıtlı koşu PyTorch ağırlığıyla ve harita nokta sınırı olmadan yapılmıştı. Aynı beş dizi, teslim edilen yolla baştan koşuldu: `model/model.onnx` (onnxruntime CPU, fp32), `src/tespit.py` 2×2 yolu, `src/boy_haritasi.py` varsayılan 2000 nokta sınırı açık. Sonuç tablonun son iki sütunundadır. 2×2 tabanı beş dizinin hepsinde PyTorch koşusuyla 4 ondalıkta aynı çıktı. Sınır yalnız MOT17-04 (175 karenin 82'sinde) ve PETS09-S2L1'de (795 karenin 480'inde) devreye girdi; etkisi MOT17-04'te Z3 AP'sinde −0,0002, PETS'te 4 ondalıkta 0, havuzlanmış farkta −0,0001 oldu. Aynı ONNX tespitleriyle sınırsız haritada sonuç ön kayıtlı koşuyla 4 ondalıkta birebir aynı (+0,0276, [+0,0112, +0,0430]); yani ONNX'e geçiş farkı 4 ondalıkta görünmüyor, küçük fark sınırdan geliyor. Kesin işaret permütasyonu p yine 1/32 (5/5 dizide artı). Ön kayıttaki ölçüte göre teslim yolunda da "tekrarlandı".

**Sınırlar:** (1) Kartın senaryosu 3280×1845'tir; burada bakılan kare 960×540 / 768×576'dır (MOT17/MOT20 resmî videoları asıl 1920×1080 çözünürlüğün yarısı ve sıkıştırılmış). Model girişinde kare küçültülmez, büyütülür (MOT'ta tam kare ×1,33, 2×2 hücresi ×2,4; PETS'te ×1,28 ve ×2,3. Ön kayıtta PETS için yazılan ×1,67 / ×3,0 yalnız genişliğe göre hesaplanmıştı; 1280×736 girişte 4:3 karede yükseklik sınırlar). Bu yüzden sonuç kart senaryosunda kazanç kanıtı değil, Z3'ün yönünün başka sahnelerde de tuttuğunun göstergesidir. (2) Sahneler yaya sahneleridir, arama-kurtarma alanı değildir. (3) Yalnız 5 dizi var; GA dizi düzeyinde olduğu için geniştir. PETS09-S2L1'de taban zaten yüksektir (0,930) ve fark küçüktür. (4) Sızıntı: karma5 eğitim listesinde (48.834 satır) MOT, PETS ya da VIRAT karesi yok (0 eşleşme); bu denetim koşudan sonra yapıldı. Üst zincirdeki COCO'nun bu dizileri içermediği doğrulanmadı. (5) Ön kayıtlı koşuda harita noktası için üst sınır yoktu; MOT17-04 ve PETS09-S2L1'de nokta sayısı canlı kipteki 2000 sınırını aşar. Sınırlı sürümle (teslim kod yolu) sonradan ölçüldü: yukarıdaki son iki sütun. (6) **En küçük insanlarda etkisiz:** aynı beş dizi, ortanca insan tam kare model girişinde 16 px olacak kadar küçültülünce Z3'ün farkı +0,001 [−0,007, +0,004] (3/5 dizi) çıktı; < 16 px ve 16–32 px dilimlerinde de ≈ 0. Z3, kartın hedeflediği "uzak, çok küçük insan" koşulunda kazanç getirmiyor (Z3 küçültme koşulunda, `docs/z3_kucultme.md`).

**Yeniden hesaplama:** `docs/sonuclar/z3_acik_dizi.csv` (yukarıdaki tablo, iki model) ve `docs/sonuclar/z3_acik_tespitler.csv.gz` (her tespitin dizisi, kipi, puanı, eşleşip eşleşmediği; görüntü ya da kutu yok). `python src/analiz/bootstrap_durak.py --z3-acik` bu dosyalardan havuzlanmış AP'leri, farkı ve GA'yı yeniden hesaplar: teslim ağırlığı +0,0276, GA [+0,0112, +0,0430]; ara ağırlık +0,0291, GA [+0,0127, +0,0426] — ön kayıtlı koşuyla birebir aynı. Videoyla baştan koşu: `python src/analiz/z3_acik.py --model model/model.onnx --video <klasör> --etiket <klasör>` (Z3 için `src/boy_haritasi.py`, 2×2 için `src/tespit.py` kullanır; ayrıntı `docs/veri_kaynagi_acik.md`). `2×2`, `2×2 + Z3` ve ilk fark sütunu PyTorch ağırlığıyla yapılan ön kayıtlı koşudandır. Teslim kod yolu koşusu: `python src/analiz/z3_acik.py --model model/model.onnx --ad teslim_onnx --en-cok-nokta 2000 --video <klasör> --etiket <klasör> --cikti docs/sonuclar/z3_acik_onnx`; çıktıları `docs/sonuclar/z3_acik_onnx/` altında, `python src/analiz/bootstrap_durak.py --z3-acik --klasor docs/sonuclar/z3_acik_onnx` bunlardan farkı, GA'yı ve permütasyon p'sini birebir yeniden hesaplar.

### Z3 hangi koşulda ne verdi (koşul tablosu)

Yalnız eldeki ölçümler. Fark: Z3 − 2×2, insan AP@0.5. Ölçek: kare model girişine (1280×736) girerken tam kare / 2×2 hücre
çarpanı (< 1 küçültme, > 1 büyütme). Kişi boyu: etiketli kişi kutusunun yüksekliği, bakılan karenin pikseliyle p10/p50/p90.
Yoğunluk: ölçülen kare başına etiketli kişi.

| Küme | Birim | Bakılan kare; ölçek tam / hücre | Kişi boyu | Yoğunluk (kişi/kare) | Model | Fark tüm kişi | Fark zor kişi |
|---|---|---|---|---:|---|---:|---:|
| Kendi çekim, manzara A (ayar videosuyla aynı) | 3 durak, 72 kare, 261 kişi | 3280×1845; ×0,39 / ×0,70 | tam kare girişinde 16 px altında kişi yok (dağılım burada verilmedi) | 3,6 | karma5 ara | +0,037, +0,050, +0,013 (durak başına) | +0,078, +0,061, tanımsız |
| Kendi çekim, manzara B (yeni) | 3 durak, 72 kare, 2 kişi | 3280×1845; ×0,39 / ×0,70 | aynı | 0,03 | karma5 ara | 0 (tek kişili durak), 2 durakta tanımsız | 0 |
| Kendi çekim, havuz (kilitli test) | 6 durak, 144 kare, 263 kişi | | | 1,8 | karma5 ara | +0,028 [+0,013, +0,059] | +0,033 [−0,009, +0,066], ana ölçüt geçilmedi |
| MOT17-02 | 100 kare | 960×540; ×1,33 / ×2,4 | 28 / 51 / 175 | 30,9 | teslim | +0,025 | sınanmadı |
| MOT17-04 | 175 kare | 960×540; ×1,33 / ×2,4 | 70 / 86 / 122 | 45,3 | teslim | +0,038 | sınanmadı |
| MOT17-09 | 88 kare | 960×540; ×1,33 / ×2,4 | 94 / 142 / 310 | 10,1 | teslim | +0,058 | sınanmadı |
| MOT20-01 | 86 kare | 960×540; ×1,33 / ×2,4 | 56 / 88 / 114 | 46,3 | teslim | +0,037 | sınanmadı |
| PETS09-S2L1 | 795 kare | 768×576; ×1,28 / ×2,3 | 65 / 80 / 106 | 5,8 | teslim | +0,003 (taban 0,930) | sınanmadı |
| Jüri test seti (NOMAD) | 100 bağımsız kare | 1920×1080 | — | — | — | ölçülmez: Z3 aynı kameranın ardışık karelerini ister | — |

Okuma: Z3 artısı, bakılan karenin model girişinde büyütüldüğü ve kişilerin kalabalık olduğu açık veri dizilerinde
(10–46 kişi/kare) görüldü. Bu tablodaki kümelerde kart koşuluna (küçültme) tek yakın kanıt kendi çekimimizdir; orada artı
yalnız ayar videosuyla aynı manzaradan geldi, yeni manzarada kişi sayısı ölçmeye yetmedi (2 kişi). Bu tabloda kişileri model
girişinde 16 pikselin altında olan bir küme yoktur. Sonradan yapılan küçültme ölçümünde (aşağıda, Z3 küçültme koşulunda)
kart oranında artı tekrarlandı, ortanca 16 px koşulunda ise Z3'ün kazancı yok. Açık veride kişi boyları
`src/analiz/z3_acik.py`'nin kullandığı etiket ve kare adımlarıyla hesaplandı.

### Z3 ek çözümleme (ablasyon): kazanç nereden geliyor

Betimleyici, karar için kullanılmayan ek çözümleme (MOT beş dizi + Z3 ayar videosu; teslim kod yolu, sınır 2000). Tam tablo: `docs/z3_ablasyon.md`.

- Yalnız puan ölçekleme (tüm puanlara aynı p^0,7) farkı **0,000**: kazanç tespitleri birbirine göre yeniden sıralamaktan gelir.
- Kazancın çoğu perspektif eğiminden değil, sahnedeki **tipik insan boyundan** gelir: y konumu karıştırılmış ya da eğimsiz (sabit boy) harita kazancın MOT'ta ~%80'ini (+0,023'e karşı +0,029), kendi videomuzda tamamını veriyor; Z3 ile farkı iki veride de anlamlı değil.
- Harita 10–25 karede doluyor; ilk 10 karede dondurulsa da kazanç korunuyor (MOT +0,032, kendi videomuz +0,018).
- Kendi videomuzda kazanç 16–32 px (model girişinde) insanlarda: +0,018 [+0,011, +0,028]; 32 px üstünde −0,002 (anlamsız).
- Maliyet: kare başına 1,4–1,6 ms (medyan) ve ~0,2–0,4 MB bellek (dizüstü CPU, numpy; kartta ölçülmedi).

### Z3 küçültme koşulunda (kart oranı, en küçük insan, çalışma eşiği)

Betimleyici, ön kayıtlı (EK v9.19) ölçüm; MOT beş dizisi kartın ölçekleriyle (tam kare ×0,39, parça ×0,70) ve ortanca insan 16 px olacak kadar küçültülerek 2×2 önbelleğinden, kendi videomuz (3280×1845, Z3 ayar videosu, önbellek karma5 ara ağırlığıyla) ayrıca ölçüldü. Kollar: Z3, sabit ortanca boy (eğimsiz), Lee-2016 tarzı dondurulmuş doğru + Gauss. Tam tablo, boy dilimleri ve sınırlar: `docs/z3_kucultme.md`.

- Kart oranında kazanç var: +0,018 [+0,007, +0,034] 5/5 dizi; kendi videomuzda +0,018 [+0,012, +0,022] 5/5 durak.
- En küçük insanlarda (ortanca 16 px) kazanç **yok**: +0,001 [−0,007, +0,004].
- Kazanç sabit ortanca boydan ayrışmıyor (Z3 − sabit: +0,008 [−0,004, +0,034] ve +0,000 [−0,005, +0,004]); konum haritasının ek katkısı gösterilemedi.
- Dondurulmuş doğrusal + Gauss kolu (Lee 2016 tarzı, etiketsiz uyarlama) zarar veriyor: −0,059 (16 px) / −0,075 (kendi videomuz), 0/5. Z3'ün çevrim içi güncellemesi ve yumuşak puanlaması bundan ayrışıyor.
- 0,250 eşiğinde Z3 duyarlılığı artırır, kesinliği düşürür. Eğitim 1280 px. MOT K1 (özgün 1920×1080 px ızgara, tam ×0,390, parça ×0,702 (kart oranı)) · MOT K2 (tam kare girişinde ortanca insan boyu 16 px) · Kendi sabit kamera videomuz (3280×1845 px, tam ×0,390, parça ×0,702). Kollar ayrı eşiklerle 1,000 YA/kareye getirildiğinde Z3 − 2×2 duyarlılık farkı sırasıyla +0,025 / +0,002 / +0,030.

**Eşik denetimi (EK v9.23a)** — Yanlış alarmdaki düşüş eşiğin yükseltilmesinden kaynaklanıyor. Aynı eşikte Z3 hem duyarlılığı hem de yanlış alarm sayısını artırıyor, kesinliği düşürüyor. B, Z3 kapalı 2×2 kipidir. Eğitim 1280 px. MOT K1 (özgün 1920×1080 px ızgara, tam ×0,390, parça ×0,702 (kart oranı)) · MOT K2 (tam kare girişinde ortanca insan boyu 16 px) · Kendi sabit kamera videomuz (3280×1845 px, tam ×0,390, parça ×0,702). MOT K1, MOT K2 ve kendi videomuz sırasıyla ele alındığında, yalnızca B eşiğini 0,250’den 0,379’a yükseltmek YA/kareyi −0,910 / −0,773 / −1,658 değiştiriyor. Aynı 0,379 eşiğinde Z3 − B farkı YA/karede +0,399 / +0,666 / +0,883, duyarlılıkta +0,043 / +0,055 / +0,095, kesinlikte −0,024 / −0,057 / −0,058 oluyor. Bu sonuçlar 0,379’u çalışma noktası olarak önermek için yeterli değildir. Varsayılan insan çıkış eşiği 2x2+z3 kipinde 0,25^0,7 ≈ 0,379, diğer kiplerde 0,250. Bu seçim tüm puanlarla hesaplanan AP’yi etkilemez. Ayrıntılar için [eşik karşılaştırmasına](docs/z3_kucultme.md) bakın.

### Hızlandırıcı planı ve kartta ölçülecekler

Kart henüz elimizde değil. Kartta ölçülecek her şey bu tabloda toplandı; README'nin başka yerindeki sayılar bilgisayar ölçümüdür.

| Konu | Plan | Bilgisayarda bilinen | Kartta ölçülecek |
|---|---|---|---|
| TIDL 8 bit derleme | karma5'i edgeai-tidl-tools 11_00_06_00 ile 8 bit derlemek (`training/derle_tidl.py`, `docs/kart_gunu.md` Adım 5) | Eski model 360/360 düğümle C7x'te derlendi; 8 bit benzetimde mAP 0,663 → 0,610 (eski model, 30 karelik model seçimi doğrulaması). **karma5 ara durumu (13 Aralık):** x86 bilgisayarda derlendi, 360/360 düğüm tek alt çizgede C7x'te. Ancak x86 benzetiminde 8 bit (ilk/son katman 16 bit, 20 kalibrasyon karesi) jüri setinin 30 karesinde tam kare insan AP50 **0,282 → 0,153** düştü; ham çıktıların fp32 ile korelasyonu düşük (iki karede çıkış başına r 0,37–0,74). Depodaki eski modelin eski 8 bit yapıtı da aynı karşılaştırmada sapıyor (r 0,70–0,87). Dikkat bloğunun MatMul'unu 16 bite almak derleyicide hata verdi (desteklenmeyen veri akışı). Baş ayrımı (aynı 30 kare): TIDL kutu + fp32 sınıf 0,282, fp32 kutu + TIDL sınıf 0,152 → kaybın tamamı sınıf dalında; dalın ara Conv katmanları 8 bitte doyuyor. Sınıf çıkışını ±12'de kırpma denemesi (K12) bozuk çıktı verdi, ama deney geçersizdir: Clip eklenince sınıf Conv'ları grafik çıkışı olmaktan çıkıp 16 bit listesinden düştü (iki değişken birden değişti); kırpma yolu sınanmamış sayılır. Bu derlemelerin hepsi `accuracy_level=1` ve 1 kalibrasyon turuyla yapıldı (TI belgesi en az 10 tur önerir); sınıf dalının 39 ara tensörünü 16 bite alan derleme (S16) daha kötü sonuç verdi (aynı 30 karede 0,000; kutu çıkışları da bozuldu), derleyici günlüğünde `TIDL_MAX_NUM_GROUPS` hatası var. **Karar (13 Aralık): 8 bit hızlandırıcı yolu bu teslimde kapatıldı**; daha uzun kalibrasyon ve `accuracy_level=9` denenmedi (sınır olarak not edilir). Bu yüzden karma5 yapıtı depoya **konmadı**: `model/yapitlar/` yok, varsayılan güvenli yol CPU'dur (`sonuc.json`'a `hizlandirici_kullanildi: 0`) | 8 bit doğruluk kaybı, model süresi |
| 16 bit derleme | 8 bit kayıp büyükse 16 bit derlemek | `training/derle_tidl.py --bit 16` yalnız **tüm ağı** 16 bit derler. Yalnız ilk/son katmanları 16 bit yapan katman bazlı seçenek betikte **yok** (eklenmedi). Depo dışı bir deneme betiğiyle ilk/son katman 16 bit denendi; TIDL benzetiminde kaybı gidermedi (yukarıdaki satır) | doğruluk ve süre farkı |
| İki C7x çekirdeği | 5 pencereyi iki oturuma bölmek (`canli_3280.py --oturum 2`, `core_number` 1 ve 2) | AM67A veri sayfasında C7x+MMA "Dual Core"; iki oturumun aynı yapıtı paylaşması doğrulanmadı | kare başına süre |
| MSC ile donanımda küçültme | Tam kare + 4 parçanın küçültmesini A53 yerine VPAC MSC'de yapmak (tek geçişte 5 çıkış; ölçekler 4× sınırı içinde) | MSC benzeri iki-doğrusal küçültme INTER_AREA'ya göre insan AP50 −0,021; Gauss ön süzgeçle −0,008 (250 kendi karemiz, etiket model ön etiketi, GA yok: ön fikir) | gerçek MSC çıktısıyla aynı karelerde doğruluk; ön işleme süresi |
| Kamera ve canlı akış | IMX219 3280×2464 kipi, 16:9 kırpım, `canli_3280.py` | Kartta denenmedi | kare hızı, gecikme (p50/p95), görüntü kalitesi |
| Jüri koşusu | `olcum/calistir.py --takim gozcu` | CPU'da 0,462 | kart üstünde doğruluk, FPS, gecikme |

Ön işleme, kutu çözme ve çizim CPU'da (A53) yürür; model grafiğinin derlenmiş düğümleri C7x'te çalışacak şekilde hazırlandı.

### Denedik, tutmadı

Her aday tek değişkenli olarak, parametreleri ölçümden önce kayda geçirilerek ve aynı durak düzeyi istatistikle ölçüldü (ön kayıt + kilitli test). Ölçülenler (insan AP@0.5, 2×2'ye göre fark):

- **Z14 sahne seçici** (`--kip z14`): Z3'ün haritasıyla, beklenen insan boyu tam karede yeterince büyük olan parçaları atlar. Fikri doğuran videoda zor kişi +0,035 [0,000, +0,185] (kanıt sayılmadı). Ayrı videodaki geçerli ölçümde (5 durak, 120 kare) zor kişi −0,010 [−0,031, +0,012], kare başına ortalama 3,34 çıkarım (2×2: 5). "Aynı doğruluk, daha az çıkarım" için önceden yazılan eşik (GA alt ucu > −0,02) geçilmedi; deneysel seçenek olarak duruyor.
- **Kar temizleme** (ilk ayar videosu, 3 durak, tüm kişi): geçici parlak kar tanesini bastırıp yeniden çıkarım −0,110, kar izini tamamlama −0,058, kar maskesiyle yanlış alarm bastırma 0,000.
- **Kontrast artırma** (Z9, CLAHE; zor kişi): bir videoda +0,054, diğerinde −0,104; kilitli testte −0,014.
- **İz tutma ve bellek** (kaybolan kişiyi son yerinde tutma, zayıf tespiti izle güçlendirme): kilitli testte tüm kişi −0,016 ve −0,019.
- **Z16 sabit yanlış alarm bastırma** (son 10 karenin 5'inde aynı yerde duran ve Z3'e göre boyu uyumsuz düşük puanlı kutunun puanını yarıya indirme; eğitimsiz): ayar videosunda yanlış alarm 2,85 → 2,38 /kare (puan ≥ 0,25) ve ön kayıtlı "kişi kaybettirmeden yanlış alarm azaltma" ölçütü geçildi; ama zor kişide AP kazancı yalnız +0,009 [+0,001, +0,022] (C2 ölçütü +0,03 ister). Kilitli testte (test o noktada üçüncü kez kullanıldığı için keşif etiketli) tüm kişi +0,001, zor kişi −0,003: etkisi ~0. Eklenmedi.
- **Parlaklık yüzdelik eşleme** (Z15: karenin gri p1/p99'unu eğitim verisinin ortancasına çeken tek doğrusal tablo; seçim, ayar sonuçlarına bakılarak yapıldı): kilitli testte (test ikinci kez kullanıldı) tüm kişi ortalama +0,116 ama GA [−0,077, +0,209] sıfırı kapsıyor (4 durağın 2'sinde artı), yanlış alarm 0,42 → 1,22 /kare (puan ≥ 0,3). Jüri setinde 2×2 ile 0,462 → 0,459. Eklenmedi.
- **Tek karede eğitimsiz son işlemler** (jüri setine yönelik hat; ön kayıt EK v9.18): NMS eşiği, soft-NMS, WBF, parça kenar süzmesi/puan çarpanı, örtüşme, yatay çevirme, 3×2 / 3×3 parça. Ayar seti 603 NOMAD karesi (jüri dizileri dışında; 504'ü teslim modelinin eğitimde gördüğü dizilerden, 99'u görülmemiş). Ön kayıtlı kuralı (fark > 0, GA alt > 0, iki alt kümede de artı) geçenler: WBF +0,024 [+0,008, +0,038] ve yatay çevirme (10 çıkarım) +0,018 [+0,007, +0,028]; 3×3 parça −0,038. Ancak WBF'nin kazancı çoğunlukla eğitimde görülen karelerden geliyordu (görülmemiş 99 karede +0,004). Jüri setinde her biri tek koşu: WBF 0,462 → 0,452 (−0,010 [−0,034, +0,006]), yatay çevirme 0,450 (−0,011 [−0,050, +0,027]). **Dürüstlük notu:** bu hatta jüri setine iki kez bakıldı (birinci aday tutmayınca ikinci aday); ikisi de tutmadı, depo değiştirilmedi. Teşhis (ayar setinde, 2×2): 618 insanın %17'sinde (107; medyan boy 7,7 px) hiçbir pencerede aday yok, birleştirmede kaybolan yalnız %4 (24). Yani tek kare son işlemin tavanı düşük; kazanç modelin küçük insan için aday üretmesine (eğitim tarafına) bağlı.

Hata analizimiz kaçırılan kişilerin çoğunun küçük olduğu için değil, eğilmiş/çömelmiş, tepeden görünen ya da yarı örtülü olduğu için kaçtığını gösterdi; bu yüzden çalışma model eğitimine yönlendirildi.

### İlgili çalışmalar ve fark

- **Parçalı çıkarım (2×2):** SAHI (Akyon, Altinuc, Temizel, "Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection", ICIP 2022, arXiv:2202.06934) örtüşen dilimler + tam kare tarayıp sonuçları birleştirir. Bizim 2×2 taramamız bunun sabit 2×2 dilimli, ince ayarsız sade hâlidir; yeni bir yöntem iddia etmiyoruz. Katkımız kartın 3280×1845 karesine göre geometri seçimi ve ölçümüdür.
- **Sahne geometrisiyle nesne ölçeği:** Hoiem, Efros, Hebert, "Putting Objects in Perspective" (CVPR 2006) sahne geometrisi ile nesne konumu/ölçeği hipotezlerini birlikte çıkarır. Z3'ün "satıra göre beklenen insan boyu" fikri bu öncülün içindedir.
- **Z3'e en yakın emsal:** Lee, Cha, Yang, Oh, "Individualness and Determinantal Point Processes for Pedestrian Detection" (ECCV 2016) sabit kamera sahnelerinde (PETS 2009, EPFL Terrace) beklenen kişi boyunu görüntü konumunun doğrusal bir fonksiyonu olarak **eğitim kümesinden** kestirir ve tespit puanını boy farkının Gauss ağırlığıyla yeniden puanlar. Yuan, Stathaki, Ren (arXiv:2408.13646, 2024; hakemsiz ön baskı) satır başına ortalama boyu etiketlerden ya da etiketle eğitilmiş bir ağdan alır ve NMS'ten sonra kutu eler; deneyleri araç kameralı veride. Zhu ve ark. (Optics Express 16(3), 2008) sabit, kalibresiz kamerada zaman içinde toplanan yaya tespitlerinden konum başına yaya boyu haritası öğrenir; bu çalışmayı yalnız özetinden doğruladık (tam metni okunmadı), özete göre harita tespiti düzeltmek için değil sahne bilgisi çıkarmak için kullanılır.
- **Z3'ün farkı ve iddiamızın sınırı:** konuma bağlı boy önseli ve buna dayalı yeniden puanlama fikri Lee ve ark. 2016'ya aittir. Z3 bu fikrin etiketsiz ve çevrim içi uyarlamasıdır: harita çalışırken, yalnız geçmiş karelerdeki güvenli (p ≥ 0,5) kendi tespitlerimizden kurulur; kalibrasyon, etiket ve eğitim gerektirmez, ek çıkarım yapmaz. Ek çözümleme (`docs/z3_ablasyon.md`) ve küçültme ölçümü (`docs/z3_kucultme.md`) kazancın konum eğiminden değil sahnenin tipik insan boyundan geldiğini gösterdi (Z3, eğimsiz sabit ortanca boydan ayrışmıyor; başka sahnelerden dondurulmuş tek boy ise MOT'ta zarar veriyor, Z3 onu +0,032 [+0,001, +0,067] geçiyor, 5/5 dizi — kazanç sahneye uyarlanmaktan geliyor, `docs/z3_ablasyon.md` EK v9.21a); bu yüzden Z3'ü "sahne boy önseli" diye adlandırıyoruz. Lee ve ark. tarzı dondurulmuş doğru + Gauss yeniden puanlamanın etiketsiz uyarlaması ise aynı ölçümde zarar verdi (−0,059 / −0,075).
- **Açık veri tekrarında kullanılan benchmark'lar:** MOT16/MOT17 (Milan, Leal-Taixé, Reid, Roth, Schindler, arXiv:1603.00831), MOT20 (Dendorfer vd., arXiv:2003.09003), MOTChallenge 2015 (Leal-Taixé vd., arXiv:1504.01942; PETS09-S2L1 dizisi PETS 2009'dan alınmıştır, tam künyesi doğrulanmadı). Bu benchmark'lar çoklu nesne izleme içindir; biz yalnız sabit kamera dizilerinin kişi etiketlerini tespit AP'si için kullandık. Ayrıntı: `docs/veri_kaynagi_acik.md`.
- **Ölçek / bölge seçimi:** ClusDet (Yang vd., arXiv:1904.08008) küme bölgeleri önerip her bölgenin ölçeğini ayrı bir ağla kestirir; AdaScale (Chin, Ding, Marculescu, SysML 2019, arXiv:1902.02910) videoda bir sonraki karenin girdi ölçeğini öğrenilmiş bir regresörle seçer. İkisi de eğitilmiş ek ağ gerektirir; Z3 ve Z14 eğitimsizdir. Z14'ün (sahneye göre parça seçimi) bu çalışmalara benzer amacı geçerli ölçümümüzde tutmadı.

## Demo videosu

Demo videosu kart geldikten sonra kesintisiz tek çekimle (30–90 sn) kaydedilecek ve bağlantısı buraya eklenecek. Çekim akışı `docs/demo_senaryosu.md` dosyasındadır.

## Bu yarışmadaki katkı

Çalışma, TEKNOFEST Havacılıkta Yapay Zeka hazırlığı için bilgisayarda geliştirilen modelden türetildi. Bu yarışma kapsamında karma5 ince ayarı, ONNX aktarımı, kutu çözmenin model dışına alınması, PyTorch-ONNX eşdeğerlik kontrolü (`training/esdegerlik.py`), TIDL derleme ve 8 bit nicemleme hazırlığı, kartta çalıştırmaya yönelik çıkarım kodu (3280×2464 kamera modu kurulumu ve 16:9 kırpım dahil), ölçüm betiği, 2×2 tarama, Z3 sahne boy önseli ve Z14 sahne seçici hazırlandı. Benzer fikirlerin yayındaki karşılıkları ve farkımız: Sonuçlar → İlgili çalışmalar ve fark.

## Kullanılan yapay zekâ araçları

Claude, ChatGPT ve DeepSeek; kod yazımı, deney planlama, hata ayıklama, belge taslağı ve sonuçların gözden geçirilmesi için kullanıldı.

## Takım ve lisans

- **Takım:** gozcu (klasör: `takimlar/gozcu/`).
- **GitHub deposu:** takımın `challenge-01` fork'u (bağlantı başvuru formunda).
- **Üyeler:** Takım üyeleri başvuru formunda.
- **Lisans:** Depo kodu MIT lisanslıdır; ayrıntı için [LICENSE](LICENSE) dosyasına bakın.
- **Model ağırlıkları:** `model/` altındaki ağırlıklar Ultralytics YOLO26n'den ince ayarlanmıştır ve Ultralytics'in lisans sayfasına göre **AGPL-3.0** lisanslıdır; depo kodunun MIT lisansı bu ağırlıkları kapsamaz. Apache-2.0 lisanslı YOLOX-nano ile ikinci bir model aynı veriyle eğitilmektedir; başarımı yeterli olursa teslim modeli o olacak ve bu satır güncellenecek.
- **Veri lisansları:**
  - Test seti: NOMAD, CC BY 4.0 (atıf `test-seti/README.md` içinde).
  - Eğitim: VisDrone-DET (AISKYEYE ekibi, Tianjin Üniversitesi). Resmi GitHub sayfasında açık bir lisans metni yoktur; veri akademik araştırma amacıyla kullanılmış ve depoda paylaşılmamıştır.
  - Eğitim: Okutama-Action. Takımın okuduğu indirme formuna göre yalnız akademik araştırma içindir, yeniden dağıtılamaz ve ticari kullanılamaz (13 Aralık denetiminde birincil kaynakta doğrulanmadı: GitHub sayfasında lisans metni yok; tüm veri/ağırlık lisanslarının denetimi `model/README.md` → Veri ve ağırlık lisansları). Veri yalnız eğitimde kullanılmış, depoda paylaşılmamıştır.
  - Eğitim: Tulpar (Roboflow'da paylaşılan TEKNOFEST tarzı drone veri seti). Takım beyanıyla kullanılıyor; lisans metni ve kaynak adresi birincil kaynaktan doğrulanmadı. Veri yalnız eğitimde kullanılmış, depoda paylaşılmamıştır.
  - Eğitim: TEKNOFEST Havacılıkta Yapay Zekâ 2025 oturum kareleri (O1–O3, RGB). Takım beyanıyla yalnız ekip içi eğitimde, kaynak gösterilerek kullanılıyor; yeniden dağıtılmaz; lisans metni birincil kaynaktan doğrulanmadı. Depoda paylaşılmamıştır.
  - Eğitim: TEKNOFEST 2026 örnek videosu (kareleri takım elle etiketledi). Takım beyanıyla kullanılıyor; lisans metni doğrulanmadı. Depoda paylaşılmamıştır.
  - Eğitim: NOMAD (CC BY 4.0). Test setindeki 25 NOMAD dizisi karma5 eğitiminde yok (denetlendi).
  - Z3 açık veri tekrarı (yalnız ölçüm, eğitimde yok): MOTChallenge MOT15/MOT17/MOT20 dizileri, CC BY-NC-SA 3.0 (PETS09-S2L1 için özgün kaynağın koşulları da geçerli olabilir). Görüntü depoda yok; atıf `docs/veri_kaynagi_acik.md`.
- **Diğer yazılımlar:** ONNX Runtime (MIT), OpenCV (Apache-2.0), NumPy (BSD-3-Clause), TI edgeai-tidl-tools (TI lisans koşulları).
