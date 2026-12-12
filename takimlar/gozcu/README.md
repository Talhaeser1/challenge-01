# Yüksekten bakan sabit kamerayla arama-kurtarma alanında insan ve taşıt tespiti (T3 Gemstone O1)

T3 Gemstone O1 üzerinde çalışan nesne tespit uygulaması, karta bağlı sabit kameradan gelen yüksek açı görüntüsünde insan ve taşıtları bulur. İHA/drone görüntüleri yalnızca hedeflenen kullanım alanını ve eğitim verisinin kaynaklarından birini tanımlar; yarışma düzeneği drone değildir.

## Problem ve kullanım senaryosu

Arama-kurtarma alanını yüksek açıdan gören sabit bir kamerada küçük görünen insanları ve taşıtları tespit etmek hedeflenir. İHA/drone görüntülerindeki benzer bakış açısı, hedef kullanım senaryosunu ve eğitim verisi kaynaklarından VisDrone ile Okutama-Action'ı açıklar.

Çıkarımın kartta yapılması; ağ bağlantısı olmasa da çalışmayı, uzak sunucuya gidiş-dönüş beklenmediği için düşük gecikmeyi ve ham görüntü göndermeye kıyasla düşük bant genişliği kullanımını sağlar. Görüntü cihazdan çıkmadığı için mahremiyet riski de azalır.

## Donanım düzeneği

- Kart: T3 Gemstone O1 (TI AM67A), T3 Gemstone OS Minimal v2026.1.
- Kamera: karta bağlanan sabit konumlu kamera; yarışma sunumunda canlı çevre görüntüsü kullanılacak.
- Canlı görüntü ve kart üzerindeki tespit çıktısı: Kart üstünde ölçülecek (henüz ölçülmedi).
- Demo düzenek fotoğrafı: Kart üstünde ölçülecek (henüz ölçülmedi).

## Kurulum ve çalıştırma

Referans yazılım ortamı T3 Gemstone OS Minimal v2026.1 (Ubuntu 22.04) ve t3-gem-o1-edgeai 11.0'dır. Kurulumdan sonra uygulama internet bağlantısı olmadan çalışır; çalışma sırasında indirme yapmaz.

```bash
sudo apt update
sudo apt install t3-gem-o1-edgeai git
git clone https://github.com/<kullanici-adi>/<fork-adi>.git
cd challenge-01
sudo -i                       # root kabuğu; aşağıdaki satırlar bu kabukta, AYRI AYRI yazılır
source /opt/t3-edgeai-env
cd <depo-yolu>/challenge-01
python3 takimlar/gozcu/src/canli_3280.py --kaynak imx219-ham --kip 2x2 --port 8080
python3 olcum/calistir.py --takim gozcu
```

Test seti değerlendirmesi için depo kökünde `sudo python3 olcum/calistir.py --takim gozcu` komutu kullanılır. Canlı kamera uygulamasının kart üzerindeki doğrulaması: Kart üstünde ölçülecek (henüz ölçülmedi). Kart günü adımları (kamera modu, derleme, ölçüm, demo): `docs/kart_gunu.md`.

**Çıkarım kipleri** (`--kip`, değerlendirmede `KIP=`): `2x2` **varsayılan**: tam kare + %20 örtüşen 2×2 parça, kare başına 5 çıkarım. `tam`: yalnız tam kare, 1 çıkarım. `z14`: sahne seçici. Tam kare her karede çalışır, 2×2 parçalarından yalnız sahnede beklenen insan boyu küçük olanlar çalışır (`src/sahne_secici.py`; sabit kamera ve ardışık kareler için). Kartın CSI kamerası için `src/canli_3280.py`, USB kamera için `src/canli.py` kullanılır.

## Model

- **Mimari:** Ultralytics YOLO26n, 2 sınıf (0 = taşıt, 1 = insan), 1280×736 giriş, yaklaşık 2,5 milyon parametre. Model ham özellik haritaları üretir; kutu çözme `src/tespit.py` içinde yapılır.
- **Biçim:** ONNX opset 17 ve TIDL ile derlenmiş yapıtlar.
- **Dosyalar:** `model/model.onnx` (teslim modeli: karma5). Eski modelin TIDL yapıtları `model/eski/yapitlar_gunduz/` altına taşındı; yeni model için kartta derlenip `model/yapitlar/` altına konacak. Derlenene kadar betikler CPU ile çalışır; komut `docs/kart_gunu.md` Adım 5'te. Ayrıntı: `model/README.md`.
- **Görev:** Nesne tespiti.
- **Başarım metriği:** mAP@0.5, iki sınıfın AP@0.5 ortalamasıdır. Küçük nesnelerde birkaç piksellik konum farkı IoU'yu belirgin etkileyebildiği için 0.5 IoU eşiği seçilmiştir. Sınıf dengesizliği genel ortalamayı tek başına yorumlamayı güçleştirebileceğinden sınıf bazında AP ve her sınıfın etiket sayısı da raporlanır; ayrıca 0.25 çalışma eşiğinde kesinlik ve duyarlılık verilir.
- **Eğitim verisi (teslim modeli karma5):** Başlangıç ağırlığı, VisDrone-DET + Okutama-Action ile eğitilen eski modelin NOMAD ile ince ayarlanmış sürümüdür. karma5 ince ayarında Tulpar drone veri seti ağırlıktadır: 4K karelerin tamamı ve aynı karelerden üretilen 2×2 parçalar. Bunun yanında NOMAD kareleri de kullanıldı. Sınıflar taşıt/insan olarak birleştirildi. Veri depoda paylaşılmıyor. Bileşimin tam listesi `model/README.md`'de.
- **Eğitim:** COCO ile önceden eğitilmiş YOLO26n aşamalı olarak ince ayarlandı. Önce VisDrone-DET gündüz, sonra VisDrone + Okutama-Action (eski teslim modeli), sonra NOMAD, en son karma5. karma5 aşamasında giriş 1280, AdamW, öğrenme oranı 0,0003, yığın 6, erken durdurma (sabır 20); doğrulamada en iyi tur seçildi. Eğitim tek ekran kartlı bilgisayarda yapıldı. Betikler: `training/egit_yolo26n.py` (YOLO26n), `training/yolox/` (YOLOX yedeği), dönüştürme ve derleme `training/` altında.
- **TIDL derleme:** edgeai-tidl-tools 11_00_06_00 ve c7x_firmware 11_00_00_00. Eski model 360/360 düğümle C7x'te derlendi (tek alt çizge, bilgisayarda). Yeni modelin grafiği eskisiyle aynı yapıdadır: 360 düğüm, işleç dağılımı aynı, Shape düğümü 0, dinamik Slice 0. Ama henüz **derlenmedi**. Bu yüzden `model/yapitlar/` şu an yoktur; `degerlendir.sh` CPU'ya düşer ve bunu `sonuc.json`'a yazar.
- **Kart üstü hız ve gecikme:** Kart üstünde ölçülecek (henüz ölçülmedi).
- **Ön işleme ve son işleme:** Görüntü ön işleme, kutu çözme ve çizim CPU'da yürütülür; model grafiğinin derlenmiş düğümleri C7x'te çalışacak şekilde hazırlanmıştır.
- **Üçüncü taraf model:** Ultralytics YOLO26n'den ince ayarlandı; ağırlıklar AGPL-3.0 lisanslıdır (ayrıntı: Takım ve lisans). Apache-2.0 lisanslı YOLOX-nano yedeği eğitilmektedir; eğitim betikleri `training/` altındadır.

## Sonuçlar

Aşağıdaki doğrulama sonuçları **eski model** (gunduz1280_es_oku) içindir ve model seçimi için kullanılmıştır; bağımsız test veya kart ölçümü değildir. Yeni modelin 8 bit sonucu henüz yok.

| Bilgisayarda doğrulama, eski model (30 kare, TIDL benzetimi karşılaştırması) | Float ONNX | TIDL 8 bit benzetimi |
|---|---:|---:|
| mAP@0.5 | 0,663 | 0,610 |
| Taşıt AP@0.5 | 0,781 | 0,729 |
| İnsan AP@0.5 | 0,546 | 0,491 |

8 bit benzetim bilgisayarda yapılmıştır; kart ölçümü değildir. Değerler model seçimi doğrulama verisinden geldiğinden bağımsız yarışma test sonucu olarak yorumlanmamalıdır. Kart üstünde doğruluk, hız ve gecikme: Kart üstünde ölçülecek (henüz ölçülmedi).

Daha önceki 324 karelik model seçimi doğrulamasında, tam kare karşılaştırmalarında insan AP'sinin küçük ve orta boy insanlarda daha düşük olduğu görülmüştür.

### Bağımsız test seti (NOMAD, 100 kare, yalnız insan)

Test seti 25 kişiden oluşur (ayrıntı: `test-seti/README.md`). Ölçüm bilgisayarda, float ONNX ile `src/degerlendir.py --cihaz cpu` komutuyla yapıldı; kart ölçümü değildir. Teslim modeli (karma5) için ölçüm 2026-12-12'de güncel kodla yapıldı.

| İrtifa | Kare | İnsan kutusu | AP@0.5 tam kare | AP@0.5 tam kare + 2×2 parça | Duyarlılık (eşik 0,25) tam kare → parçalı |
|---|---:|---:|---:|---:|---:|
| 30 m | 28 | 28 | 0,668 | 0,664 | 0,607 → 0,643 |
| 50 m | 48 | 48 | 0,313 | 0,496 | 0,313 → 0,500 |
| 70 m | 24 | 27 | 0,146 | 0,162 | 0,148 → 0,185 |
| **Tümü** | **100** | **103** | **0,368** | **0,462** | **0,350 → 0,456** |

Jürinin koşacağı varsayılan (`KIP=2x2 ./degerlendir.sh`), CPU'da float ile **0,462** verir. Kartta TIDL 8 bit ile sonuç farklı olabilir, çünkü yeni model henüz derlenmedi. Eski model aynı kodla tam karede 0,130, 2×2'de 0,247 vermişti.

**Parçalı çıkarım (varsayılan, `KIP=2x2 ./degerlendir.sh`):** Model tam karenin yanında, kareyi %20 örtüşen 2×2 parçaya bölüp her parçayı da ayrı çalıştırır. Parça kenarına değen (kesilmiş) kutular atılır, kalanlar sınıf bazında NMS ile birleştirilir. Bedeli: model bir kare için 5 kez çalışır (bilgisayar CPU'sunda, karma5 ile 100 karelik ölçümde kare başına ortalama 337 ms; tam karede yaklaşık 5 kat daha az çıkarım). Kartta hız kart gelince ölçülecek. Tek çıkarımlı eski davranış: `KIP=tam`.

Çözünürlük notu: bu test seti 1920×1080'dir. Burada her parça 1067×600 olup modele 1,2 kat **büyütülerek** girer; yeni piksel bilgisi gelmez, yalnız nesneler model girişinde daha büyük görünür. Yukarıdaki kazanç bu yüzden hedef düzenin kazancı sayılmaz. Hedef düzende kamera 3280×1845 verir. Tam kare ×0,39 küçültülür, her parça (1822×1025) ise ×0,70 küçültülür. Yani parça, tam karenin küçültmede kaybettiği ayrıntıyı geri getirir.

**Bu test setinin sınırı:** Set drone görüntüsüdür (NOMAD, 30–70 m irtifa, 1920×1080'e küçültülmüş). Hedef senaryomuz ise yüksekte duran sabit kameradır. Bu yüzden set yalnız genellemeyi gösterir. Ana iddia (sabit kamerada uzak küçük insan) bu setle **doğrulanmaz**. Sabit kamerayla çektiğimiz iç test videolarında yoldan geçen kişiler var ve görüntülenme rızaları yok, bu yüzden o videolar depoya konmadı (aşağıda yalnız sayılar var).

70 m'de sonuç hâlâ zayıftır. Bu irtifada kişiler model girişinde birkaç piksel kaplar, 1920 genişlikli karede de yeni ayrıntı yoktur. karma5 eğitiminde NOMAD kareleri de var. Test setinin 25 NOMAD dizisinin hiçbiri karma5 eğitim listesinde yok (12 Aralık'ta denetlendi).

### Sahne seçici (Z14): denendi, geçerli ölçümde tutmadı

`--kip z14`, sabit kamerada her parçayı her karede çalıştırmak yerine sahneden öğrenir. Çalışma sırasında görülen güvenilir insan tespitlerinden "ayak satırı → insan boyu" doğrusu kestirilir. Bir parçada beklenen en küçük insan boyu tam kare model girişinde 24 pikselin altındaysa o parça çalışır, değilse atlanır. Sahnenin ilk 10 karesinde ve sonra her 50 karede bir dört parça da çalışır (keşif). Eğitim gerektirmez, yalnız numpy kullanır. Parametreler ölçümden önce kayda geçirildi.

Fikir, kendi çektiğimiz bir karlı sokak videosunun ara sonucundan doğdu. Sonra ölçüm kuralları önceden yazılıp **ayrı bir videoda** sınandı. Koşullar: elde 4K çekim, yazılımla sabitlendi, 3280×1845'e küçültüldü; kişiler yoldan geçenler, görüntüler yayımlanmadı. Model karma5 (ara ağırlık), eğitim 1280, bilgisayar CPU'sunda float.

| Ölçüm | Zor kişi AP@0.5 farkı (2×2'ye göre) | Kare başına çıkarım |
|---|---:|---:|
| Fikri doğuran video (3 durak) | Z14 +0,035 [0,000, +0,185]; tam kare +0,058 | Z14 2,25; tam kare 1; 2×2 5 |
| **Geçerli ölçüm, ayrı video (5 durak, 120 kare)** | **Z14 −0,010 [−0,031, +0,012]**; tam kare −0,017 | Z14 3,34; 2×2 5 |

Sonuç: Z14 geçerli ölçümde 2×2'den iyi değil; "aynı doğruluk, daha az çıkarım" iddiası da önceden yazdığımız eşiği (güven aralığının alt ucu −0,02'nin üstünde) geçmedi. Bu yüzden varsayılan kip 2×2 kaldı; Z14 yalnız deneysel seçenek olarak duruyor. Aynı süreçte 13 eğitimsiz aday daha denendi (iz tutma, bellek, kar temizleme, kontrast artırma vb.); hiçbiri önceden belirlenen kabul eşiğini her veri parçasında tutarlı geçmedi. Hata analizimiz kaçırılan kişilerin çoğunun küçük değil, eğilmiş/çömelmiş, tepeden görünen ya da yarı örtülü olduğunu gösterdi; bu yüzden çalışma model eğitimine yönlendirildi.

Kar hakkında: karma5'in eğitim verisinde karlı zeminli az sayıda drone karesi var (eğitim satırlarının yaklaşık %0,5'i). Etiketli gerçek kar yağışı ya da sabit kamera kar görüntüsü yok. Başlangıç zincirindeki VisDrone ve Okutama-Action'da kar sahnesi olup olmadığı doğrulanmadı. NOMAD'da kış kareleri bulunduğu belirtiliyor; karma5'e girenlerden hangilerinin karlı olduğuna bakılmadı.

## Demo videosu

Demo videosu kart geldikten sonra kesintisiz tek çekimle (30–90 sn) kaydedilecek ve bağlantısı buraya eklenecek. Çekim akışı `docs/demo_senaryosu.md` dosyasındadır.

## Bu yarışmadaki katkı

Çalışma, TEKNOFEST Havacılıkta Yapay Zeka hazırlığı için bilgisayarda geliştirilen modelden türetildi. Bu yarışma kapsamında ONNX aktarımı, kutu çözmenin model dışına alınması, PyTorch-ONNX eşdeğerlik kontrolü, TIDL derlemesi ve 8 bit nicemleme, kartta çalıştırmaya yönelik çıkarım kodu (3280×2464 kamera modu kurulumu ve 16:9 kırpım dahil) ve ölçüm betiği hazırlandı. Parçalı çıkarım (2×2) ile Z14 sahne seçici de bu kapsamda eklendi. Benzer ölçek ve bölge seçimi fikirleri yayında var (ör. AdaScale, ClusDet). Literatürle ayrıntılı karşılaştırma tamamlanmadı. Canlı kamera uygulaması ve yarışma test setinin kartta çalıştırılması yarışma düzeneğinde doğrulanacaktır.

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
  - Eğitim: Okutama-Action. Resmi indirme formuna göre yalnız akademik araştırma içindir, yeniden dağıtılamaz ve ticari kullanılamaz. Veri yalnız eğitimde kullanılmış, depoda paylaşılmamıştır.
  - Eğitim: Tulpar (Roboflow'da paylaşılan TEKNOFEST tarzı drone veri seti). Lisans: takım beyanı, kullanım izni var. Lisans metni ve kaynak adresi birincil kaynaktan doğrulanmadı. Veri yalnız eğitimde kullanılmış, depoda paylaşılmamıştır.
  - Eğitim: NOMAD (CC BY 4.0). Test setindeki 25 NOMAD dizisi karma5 eğitiminde yok (denetlendi).
- **Diğer yazılımlar:** ONNX Runtime (MIT), OpenCV (Apache-2.0), NumPy (BSD-3-Clause), TI edgeai-tidl-tools (TI lisans koşulları).

