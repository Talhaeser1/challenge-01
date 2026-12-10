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
source /opt/t3-edgeai-env
sudo -E python3 takimlar/gozcu/src/canli.py --kamera 0
sudo python3 olcum/calistir.py --takim gozcu
```

Test seti değerlendirmesi için depo kökünde `sudo python3 olcum/calistir.py --takim gozcu` komutu kullanılır. Canlı kamera uygulamasının kart üzerindeki doğrulaması: Kart üstünde ölçülecek (henüz ölçülmedi).

## Model

- **Mimari:** Ultralytics YOLO26n, 2 sınıf (0 = taşıt, 1 = insan), 1280×736 giriş, yaklaşık 2,5 milyon parametre. Model ham özellik haritaları üretir; kutu çözme `src/tespit.py` içinde yapılır.
- **Biçim:** ONNX opset 17 ve TIDL ile derlenmiş yapıtlar.
- **Dosyalar:** `model/model.onnx` ve `model/yapitlar/`.
- **Görev:** Nesne tespiti.
- **Başarım metriği:** mAP@0.5, iki sınıfın AP@0.5 ortalamasıdır. Küçük nesnelerde birkaç piksellik konum farkı IoU'yu belirgin etkileyebildiği için 0.5 IoU eşiği seçilmiştir. Sınıf dengesizliği genel ortalamayı tek başına yorumlamayı güçleştirebileceğinden sınıf bazında AP ve her sınıfın etiket sayısı da raporlanır; ayrıca 0.25 çalışma eşiğinde kesinlik ve duyarlılık verilir.
- **Eğitim verisi:** 4607 kare: VisDrone-DET türevi 2190 gündüz karesi ve Okutama-Action'dan 2417 kare. Sınıflar taşıt/insan olarak birleştirilmiş, kutular YOLO metin biçiminde etiketlenmiştir. Veri depoda paylaşılmıyor. Model seçimi için ayrı 324 karelik doğrulama kümesi kullanıldı.
- **Eğitim:** COCO ile önceden eğitilmiş YOLO26n iki aşamada ince ayarlandı: (1) VisDrone-DET gündüz kareleriyle 40 tur, AdamW, öğrenme oranı 0,001, yığın 4; (2) VisDrone + Okutama-Action ile AdamW, öğrenme oranı 0,0005, yığın 8, erken durdurma (sabır 8; 37 turda durdu). İki aşamada da giriş 1280; doğrulamada en iyi tur seçildi. Eğitim tek ekran kartlı bilgisayarda yapıldı. Betikler: `training/egit_yolo26n.py` (YOLO26n), `training/yolox/` (YOLOX yedeği), dönüştürme ve derleme `training/` altında.
- **TIDL derleme:** edgeai-tidl-tools 11_00_06_00 ve c7x_firmware 11_00_00_00 kullanıldı. 360/360 düğüm C7x'te, CPU'da 0 düğüm; tek alt çizge. Bu derleme sonucu bilgisayarda alınmıştır, kart üstü çalışma doğrulaması değildir.
- **Kart üstü hız ve gecikme:** Kart üstünde ölçülecek (henüz ölçülmedi).
- **Ön işleme ve son işleme:** Görüntü ön işleme, kutu çözme ve çizim CPU'da yürütülür; model grafiğinin derlenmiş düğümleri C7x'te çalışacak şekilde hazırlanmıştır.
- **Üçüncü taraf model:** Ultralytics YOLO26n'den ince ayarlandı; ağırlıklar AGPL-3.0 lisanslıdır (ayrıntı: Takım ve lisans). Apache-2.0 lisanslı YOLOX-nano yedeği eğitilmektedir; eğitim betikleri `training/` altındadır.

## Sonuçlar

Aşağıdaki doğrulama sonuçları model seçimi için kullanılmıştır; bağımsız test veya kart ölçümü değildir.

| Bilgisayarda doğrulama (30 kare, TIDL benzetimi karşılaştırması) | Float ONNX | TIDL 8 bit benzetimi |
|---|---:|---:|
| mAP@0.5 | 0,663 | 0,610 |
| Taşıt AP@0.5 | 0,781 | 0,729 |
| İnsan AP@0.5 | 0,546 | 0,491 |

8 bit benzetim bilgisayarda yapılmıştır; kart ölçümü değildir. Değerler model seçimi doğrulama verisinden geldiğinden bağımsız yarışma test sonucu olarak yorumlanmamalıdır. Kart üstünde doğruluk, hız ve gecikme: Kart üstünde ölçülecek (henüz ölçülmedi).

Daha önceki 324 karelik model seçimi doğrulamasında, tam kare karşılaştırmalarında insan AP'sinin küçük ve orta boy insanlarda daha düşük olduğu görülmüştür.

### Bağımsız test seti (NOMAD, 100 kare, yalnız insan)

Test seti eğitimde ve model seçiminde hiç kullanılmamış 25 kişiden oluşur (ayrıntı: `test-seti/README.md`). Ölçüm bilgisayarda, float ONNX ile `src/degerlendir.py --cihaz cpu` komutuyla yapıldı; kart ölçümü değildir.

| İrtifa | Kare | İnsan kutusu | AP@0.5 tam kare | AP@0.5 tam kare + 2×2 parça | Duyarlılık (eşik 0,25) tam kare → parçalı |
|---|---:|---:|---:|---:|---:|
| 30 m | 28 | 28 | 0,546 | 0,641 | 0,536 → 0,643 |
| 50 m | 48 | 48 | 0,060 | 0,236 | 0,063 → 0,292 |
| 70 m | 24 | 27 | 0,009 | 0,021 | 0,037 → 0,111 |
| **Tümü** | **100** | **103** | **0,129** | **0,258** | **0,185 → 0,340** |

**Parçalı çıkarım (`--parca 2`, `PARCA=2 ./degerlendir.sh`):** Model tam karenin yanında, kareyi %20 örtüşen 2×2 parçaya bölüp her parçayı da ayrı çalıştırır. 1920×1080'lik karede her parça modele yaklaşık 1,2 kat büyütülerek girer; uzaktaki küçük insanlar daha çok piksel kaplar. Parça kenarına değen (kesilmiş) kutular atılır, kalanlar sınıf bazında NMS ile birleştirilir. Bedeli: model bir kare için 5 kez çalışır (bilgisayar CPU'sunda kare başına yaklaşık 110 ms yerine 590–920 ms). Kartta hız kart gelince ölçülecek. Varsayılan şimdilik tam karedir (`PARCA=0`).

Bu sonuç zayıftır ve nedeni bellidir: eğitim verisinde (VisDrone, Okutama) yatan, oturan ve bitki arasında kısmen gizlenmiş, 50–70 m'den görülen insan yok denecek kadar azdır. Bu yüzden 30 m'de model kişilerin yarısını bulurken 50 m ve üstünde neredeyse hiçbirini bulamıyor. Bir sonraki adım, test setindeki 25 kişiden tamamen ayrı NOMAD kişileriyle (kişi bazında bölme) ince ayar yapmaktır.

## Demo videosu

Demo videosu kart geldikten sonra kesintisiz tek çekimle (30–90 sn) kaydedilecek ve bağlantısı buraya eklenecek. Çekim akışı `docs/demo_senaryosu.md` dosyasındadır.

## Bu yarışmadaki katkı

Çalışma, TEKNOFEST Havacılıkta Yapay Zeka hazırlığı için bilgisayarda geliştirilen modelden türetildi. Bu yarışma kapsamında ONNX aktarımı, kutu çözmenin model dışına alınması, PyTorch-ONNX eşdeğerlik kontrolü, TIDL derlemesi ve 8 bit nicemleme, kartta çalıştırmaya yönelik çıkarım kodu ve ölçüm betiği hazırlandı. Canlı kamera uygulaması ve yarışma test setinin kartta çalıştırılması yarışma düzeneğinde doğrulanacaktır.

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
- **Diğer yazılımlar:** ONNX Runtime (MIT), OpenCV (Apache-2.0), NumPy (BSD-3-Clause), TI edgeai-tidl-tools (TI lisans koşulları).

