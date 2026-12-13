# model/

- `model.onnx` — YOLO26n, 2 sınıf (0 tasit, 1 insan), giriş `images` 1×3×736×1280 (RGB, 0–1), opset 17.
  Çıkışlar: `kutu8, sinif8, kutu16, sinif16, kutu32, sinif32` (ham özellik haritaları; kutu çözme
  `src/tespit.py` içinde). Sınıf adları, adımlar ve giriş boyutu dosyanın üst verisinde yazılıdır.
- `yapitlar/` — yeni model x86-64 Linux bilgisayarda (`training/derle_tidl.py`) derlenince buraya konacak (şu an yok;
  TIDL derleyicisi kartta çalışmaz). Eski modelin derlemesi: `eski/yapitlar_gunduz/`. Derleme betiği yapıtların
  yanına `model_ozeti.json` (derlenen ONNX'in adı ve SHA256'sı) yazar. `src/tespit.py` ve `src/canli_3280.py` bu özeti
  `model.onnx` ile karşılaştırır: özet yoksa ya da tutmazsa `CIHAZ=oto`'da uyarı yazıp CPU'da çalışır, `CIHAZ=tidl`'de
  hata verir (başka bir model için derlenmiş yapıtla sessizce yanlış sonuç üretilmesin diye).
  Eski derleme bilgisayarda yapılmıştır; kart üstünde çalıştırma kart gelince doğrulanacak. Klasör
  silinirse `degerlendir.sh` modeli CPU'da çalıştırır ve `sonuc.json`'a `hizlandirici_kullanildi: 0` yazar.

Dosyalar depo içindedir; `indir.txt` kullanılmıyor.

## Teslim modeli (2026-12-12'den beri): karma5

- `model.onnx`: karma5 son ağırlığı (`karma5_K1_best_kopya.pt`), YOLO26n, 2 sınıf. `training/disa_aktar.py --boyut 736 1280
  --opset 17 --uc ham6` ile dışa aktarıldı ve onnxslim ile sadeleştirildi. Giriş sabit 1×3×736×1280, 360 düğüm.
  Shape, Gather ve dinamik Slice düğümü yok; işleç dağılımı eski modelle aynı.
  PyTorch ↔ ONNX (ORT CPU) en büyük çıktı farkı: 3 gerçek 3280×1845 karede 0,0065–0,0178, rastgele girişte 0,0020.
  Çıktı büyüklüğü 250–420 olduğu için bağıl fark yaklaşık 3e-5'tir. Denetim betiği: `training/esdegerlik.py`
  (12 Aralık'ta yeniden koşuldu: rastgele giriş 0,0020, test setinden 2 karede 0,0044 ve 0,0090; en büyük bağıl
  fark 2,9e-5; SPPF 5×5 → iki 3×3 dönüşümünün farkı 0). 13 Aralık koşusunun tam günlüğü (girdi SHA256'ları, sürüm
  satırları, betik çıktısı): `docs/sonuclar/esdegerlik_gunlugu.txt` (başka iki test karesinde bağıl fark en çok 6,1e-5).
- Eğitim çözünürlüğü 1280 (giriş 1280×736). Kartta bakılan kare 3280×1845: tam kare ×0,39, 2×2 hücre ×0,70.
- Eğitim zinciri: COCO → VisDrone-DET (gündüz) → VisDrone + Okutama-Action (eski teslim modeli) → NOMAD ince ayarı →
  karma5. Aşama ayarları `training/egit_yolo26n.py` içinde (aşama 4 = karma5); değerler ağırlık dosyalarındaki
  Ultralytics eğitim kaydından (train_args) okundu.
- Lisanslar: aşağıdaki tabloda. Ağırlıklar AGPL-3.0 (Ultralytics). Veri depoda paylaşılmıyor.

### karma5 eğitim verisi

Kaynak: eğitimde kullanılan liste dosyası (`karma5_K1`, 48.834 satır; ev bilgisayarındaki kopyadan sayıldı). Satır =
listedeki görüntü yolu; bir kare listede birden çok kez geçebilir (tekrar = örnekleme ağırlığı). "Tam kare": görüntü uzun
kenarı en çok 1280 olacak şekilde küçültülmüş kare. "2×2 parça": 4K kareden kartın 2×2 geometrisiyle (%20 örtüşme) kesilip
1280×720'ye küçültülmüş parça. Etiketleme biçimi: YOLO metin (0 tasit, 1 insan); kaynakların kendi sınıfları bu iki
sınıfa eşlendi.

| Kaynak | Tam kare: satır (tekil) | 2×2 parça: satır | Lisans / kullanım durumu |
|---|---:|---:|---|
| VisDrone-DET (gündüz) | 2.190 (2.190) | — | Resmi sayfada açık lisans metni yok; akademik araştırma amacıyla |
| Okutama-Action TRAIN | 2.417 (2.417) | — | Takımın indirme formu okumasına göre yalnız akademik araştırma, yeniden dağıtılamaz (birincil kaynakta doğrulanmadı; aşağıya bakın) |
| Okutama-Action TRAIN, yatan kişi kareleri | 1.399 (1.399) | — | aynı |
| NOMAD (test setindeki 25 kişi hariç) | 1.512 (504; her kare 3 kez) | — | CC BY 4.0 |
| Tulpar TRAIN | 13.134 (13.134) | 16.096 | Takım beyanıyla kullanılıyor; lisans metni ve kaynak adresi doğrulanmadı |
| TEKNOFEST HYZ 2025 oturum kareleri (O1–O3) | 2.250 (2.250) | 5.683 | Takım beyanıyla ekip içi eğitimde; yeniden dağıtılmaz; lisans metni doğrulanmadı |
| TEKNOFEST 2026 örnek videosu (takımın kendi etiketi) | 1.938 (969; her kare 2 kez) | 2.215 | Takım beyanıyla kullanılıyor; lisans metni doğrulanmadı |
| **Toplam** | **24.840** | **23.994** | 48.834 satır, 46.857 tekil görüntü |

- Kutu sayısı: 46.857 tekil görüntüde 141.783 insan ve 290.314 taşıt kutusu (aynı listeyle yapılan zor örnek
  taramasının kare bazında kaydından; her tekil görüntü bir kez sayıldı, tekrar satırları sayılmadı).
- Bölme: eğitim bu liste; doğrulama ayrı bir liste (`karma5_dogrulama`): **582 kare** (22'si etiketsiz arka plan),
  iki sınıf toplamı **20.291 kutu** (Ultralytics val günlüğü, 12 Aralık ara ölçümü; sınıf bazında kutu sayısı bu
  günlükte yok). Aynı ölçümde teslim ağırlığı mAP50 0,685, mAP50-95 0,378 verdi (eğitim kaydındaki 0,686 / 0,376
  ile aynı liste, ayrı koşu). Sınıf bazında (aynı koşu, 12 Aralık 23:48): **taşıt AP50 0,779**, insan AP50 0,591.
  Etiket dosyalarından sayım (model ekibi, ev bilgisayarı): 12.158 taşıt + 8.134 insan = 20.292 kutu (val günlüğündeki
  20.291 ile 1 fark; nedeni doğrulanmadı). Liste kaynakları: VisDrone gündüz 324, TEKNOFEST 2026 örnek videosu 172,
  NOMAD 86 kare; Tulpar karesi yok. Bu liste en iyi tur seçiminde kullanıldığı için bağımsız test değildir.
  Ayrıntı: `docs/egitim_manifestosu.md`.
  Jüri test setinin 25 NOMAD kişisi eğitim listesinde yok (liste 12 Aralık'ta tarandı); Tulpar satırlarının hepsi
  `tulpar_train` klasöründen. TEKNOFEST 2026 örnek videosunun 969 karesi eğitimde olduğu için bu video bağımsız test
  sayılmaz.
- Eğitim ayarları (aşama 4): başlangıç NOMAD aşamasının ağırlığı, giriş 1280, AdamW lr0 0,0003, warmup 1, yığın 6,
  ölçek artırımı 0,3, en çok 300 tur, erken durdurma sabır 20, seed 0. Teslim ağırlığı doğrulamada en iyi tur:
  mAP50 0,686, mAP50-95 0,376 (doğrulama listesinde, Ultralytics val).

### Veri ve ağırlık lisansları: birincil kaynak denetimi (13 Aralık 2026)

Yalnız kaynağın kendi sayfasında okunan lisans "doğrulandı" sayıldı. Diğerleri "doğrulanmadı"dır; bu, verinin lisanssız
olduğu anlamına gelmez, yalnız bizim birincil kaynaktan gösteremediğimiz anlamına gelir. Eğitim verisinin hiçbiri depoda
paylaşılmıyor.

| Veri / ağırlık | Nerede kullanıldı | Birincil kaynak | Bulunan | Durum |
|---|---|---|---|---|
| NOMAD | test seti, eğitim | github.com/ArtRuss/NOMAD (README) | CC BY 4.0 | doğrulandı |
| MOTChallenge MOT17 | yalnız Z3 açık veri ölçümü | motchallenge.net/data/MOT17/ | CC BY-NC-SA 3.0; bazı diziler üçüncü taraf kaynaklı, onların koşulları ek olarak geçerli olabilir | doğrulandı |
| MOTChallenge MOT15, MOT20 | yalnız Z3 açık veri ölçümü | motchallenge.net/data/MOT15/, /MOT20/ | CC BY-NC-SA 3.0 (12 Aralık'ta okundu, `docs/veri_kaynagi_acik.md`) | 12 Aralık'ta doğrulandı |
| Ultralytics YOLO26n (ağırlıkların kaynağı) | model | github.com/ultralytics/ultralytics (README) | AGPL-3.0 (ticari kullanım için ayrı kurumsal lisans) | doğrulandı |
| VisDrone-DET | eğitim | github.com/VisDrone/VisDrone-Dataset | README'de lisans metni yok, LICENSE dosyası yok | lisans metni bulunamadı |
| Okutama-Action | eğitim | github.com/miquelmarti/Okutama-Action | README'de lisans metni yok; "yalnız akademik" ifadesi indirme formundan, bu denetimde açılmadı | doğrulanmadı |
| COCO (ilk ön eğitim, Ultralytics) | model zinciri | cocodataset.org kullanım koşulları | sayfa metni bu denetimde okunamadı | doğrulanmadı |
| Tulpar | eğitim | kaynak adresi doğrulanmadı | — | doğrulanmadı |
| TEKNOFEST HYZ 2025 oturum kareleri | eğitim | — | — | doğrulanmadı |
| TEKNOFEST 2026 örnek videosu | eğitim | — | — | doğrulanmadı |

Şartname (s.8) veri setlerinin "lisans ve kullanım koşullarını ihlal etmemesini" ister; "doğrulanmadı" satırları bu
yüzden açık risk olarak yazıldı.

### karma6 ince ayar denemesi (teslim edilmedi)

karma5 teslim ağırlığından, zor örnek madenciliğiyle seçilen karelerin ağırlığı artırılmış bir listeyle (28.523 satır)
ince ayar denendi. Eğitim sürerken alınan ara en iyi ağırlık (12 Aralık 23:45 kopyası; tur numarası bu ölçüm kaydında
yok) karma5 son ağırlığıyla aynı ayarlarla ölçüldü (Ultralytics val ve 2×2 tarama, eğitim 1280 px):

| Ölçüm | karma5 (teslim) | karma6 ara ağırlık |
|---|---:|---:|
| `karma5_dogrulama` mAP50 (582 kare, 1280'e) | 0,685 | 0,695 |
| `karma5_dogrulama` insan AP50 | 0,591 | 0,608 |
| Tulpar doğrulama bölümü (TEKNOFEST HYZ drone klipleri, kamera çoğu klipte hareketli), 3280×1845, 2×2 (tam kare ×0,39 + 4 parça ×0,70), insan AP50 (4.132 kare, 15.692 insan) | **0,641** | **0,610** |
| aynı küme, yalnız tam kare, insan AP50 | 0,526 | 0,493 |

Karma doğrulama listesinde küçük bir artış, hedef çözünürlükteki (3280, 2×2) insan AP50'de ise düşüş görüldü. Kartın
senaryosu 3280 + 2×2 olduğu için teslim modeli **karma5 kaldı**. GA hesaplanmadı; tek ara ağırlık, tek ölçüm.
Not (13 Aralık sızıntı denetimi): Tulpar doğrulama bölümü sabit kamera değil, hareketli drone görüntüsüdür. Bu bölümün
4.132 tam karesi ve 16.528 parçası ayrı bir listededir (`karma5_dogrulama_tulpar`, 20.660 satır); karma5 eğitim listesinde
bu bölümden kare ya da klip yoktur (0 eşleşme). **Düzeltme:** önceki sürümdeki "bu set karma5'in en iyi tur seçiminde
kullanıldı, karşılaştırma karma5 lehine yanlıdır" notu yanlıştı. Model ekibinin eğitim kaydı okumasına göre karma5'in
en iyi turu 582 karelik `karma5_dogrulama` ile seçildi (`args.yaml` → `karma5_K1.yaml`, `val: karma5_dogrulama.txt`);
4.132 karelik liste seçimde kullanılmadı, yalnız sonradan ayrıca ölçüldü. Bununla tutarlı olarak eğitim kaydındaki en
iyi doğrulama mAP50'si (0,686) 582 karelik listenin ayrı ölçümüyle (0,685) örtüşür, Tulpar listesininkiyle (2×2 0,803,
tam kare 0,746) örtüşmez. Eğitim kaydının kendisi ev bilgisayarında; bu depodan doğrulanamaz. Bu bölümün karelerinin
bir kısmının (2.066) daha önceki karma4 eğitiminde bulunduğu iddiası doğrulanmadı.

### TIDL yapıtları eski modele aittir

`eski/yapitlar_gunduz/` **eski model** `eski/gunduz1280_es_oku.onnx` için derlendi (edgeai-tidl-tools 11_00_06_00, 8 bit, 360/360 düğüm
C7x'te). Yeni `model.onnx` için kullanılamaz. Kartta TIDL ile çalıştırmadan önce yeni model derlenecek
(`training/derle_tidl.py`, komut `docs/kart_gunu.md` Adım 5). Derlenene kadar ek ayar gerekmez: varsayılan
`CIHAZ=oto`, uyumlu yapıt bulamadığında uyarı yazıp CPU'da çalışır.

**karma5 derleme ara durumu (13 Aralık):** karma5 x86 bilgisayarda edgeai-tidl-tools 11_00_06_00 ile derlendi; 360/360
düğüm tek alt çizgede C7x'te. Ancak x86 benzetiminde 8 bit (ilk ve son katman 16 bit, 20 kalibrasyon karesi, 1 tur) jüri
setinin 30 karesinde tam kare insan AP50 fp32'de 0,282, TIDL benzetiminde 0,153 çıktı. Ham çıktıların fp32 ile korelasyonu
düşük (iki karede çıkış başına r 0,37–0,74); depodaki eski modelin eski 8 bit yapıtı da aynı karşılaştırmada sapıyor
(r 0,70–0,87), yani sorun yalnız karma5'e özgü olmayabilir. Dikkat bloğundaki MatMul'u 16 bite almak derleyicide hata
verdi (desteklenmeyen veri akışı). Tam 16 bit ve daha uzun kalibrasyonlu (50 kare, 10 tur) derlemeler henüz sonuçlanmadı.
Bu yüzden karma5 yapıtı depoya konmadı; varsayılan ve güvenli yol CPU'dur.

### Sonuçlar (bilgisayar, float, CPU)

| Küme | Kip | karma5 (teslim) | gunduz1280_es_oku (eski) |
|---|---|---:|---:|
| Depo test seti (NOMAD 1920×1080, 100 kare, `degerlendir.sh`) | tam kare | 0,368 | 0,130 |
| Depo test seti | tam kare + 2×2 | **0,462** | 0,247 |
| NOMAD kilitli test (100 görüntü, 3280 genişlik) | tam kare + 2×2 | 0,453 (karma5 − eski: +0,155, %95 GA [+0,068, +0,248]) | 0,298 |
| NOMAD kilitli test | tam kare | 0,375 | — |

Uyarı: iki küme de drone görüntüsüdür ve hedef senaryo (yüksekte sabit kamera) dışındadır. Bu sayılar senaryodaki
başarımı göstermez. 1920 genişlikli kümede 2×2 parçalar büyütülür. Denetlendi (12 Aralık): test setinin 25 NOMAD dizisinin (actor001_a30 … actor097_a30) hiçbiri karma5 eğitim
listesinde yok; eğitimdeki NOMAD dizileri farklı oyunculardan.

## Eski model

`eski/gunduz1280_es_oku.onnx`: önceki teslim modeli (VisDrone-DET + Okutama-Action, eğitim 1280). `eski/yapitlar_gunduz/` bu dosyanın
derlemesidir. Sadeleştirilmiş, aynı biçimde.
