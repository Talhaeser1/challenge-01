# Eğitim manifestosu: karma5 (teslim modeli)

Teslim modeli `model/model.onnx`, karma5 eğitiminin en iyi tur ağırlığıdır. Bu belge eğitim ve doğrulama verisini
denetlenebilir kılmak için yazıldı (13 Aralık 2026). Veri depoda paylaşılmıyor (lisans ve kişisel veri nedeniyle).
Her sayının yanında nereden geldiği yazılı. "Doğrulanmadı", bizim birincil kaynaktan ya da dosyadan gösteremediğimiz
anlamına gelir.

## 1. Eğitim listesi ve özeti

- Dosya: `karma5_K1` listesi, **48.834 satır, 46.857 tekil görüntü**. Satır = görüntü yolu; bir görüntü listede birden
  çok kez geçebilir (tekrar = örnekleme ağırlığı).
- Sayım ve özet, eğitimden sonra ev bilgisayarından alınan liste kopyasından yapıldı (13 Aralık). Kopyanın eğitimde
  kullanılan dosyayla bayt bayt aynı olduğu bu bilgisayardan doğrulanamaz; satır ve tekil sayısı eğitim kaydındakiyle aynı.
- SHA256 (kopyanın kendisi; satırlar ev bilgisayarının mutlak yollarını içerir):
  `356433031a2517677cacfdf079e4e43c5b85c31705ddb9fdcc45e84fefde240d`
- SHA256 (makineden bağımsız biçim: her satırda yol, veri kökü `veri/` klasörüne göre göreli; LF satır sonu, son satır
  da LF ile biter; sıra değişmedi): `4b7794ef2b03b0f589fbfc16dc41ffe345bb1d31d9c7eb0f4cde7d0fb4198815`
- Liste dosyasının kendisi depoya konmadı (yollar kişisel klasör adları içerir; görüntüler zaten paylaşılmıyor).

## 2. Kaynak bazında eğitim verisi

"Tam kare": görüntünün uzun kenarı en çok 1280 olacak şekilde küçültülmüş kare. "2×2 parça": kartın çıkarım
geometrisiyle kesilmiş parça: kare 3280×1845'e küçültülür, %20 örtüşmeli 2×2 hücreye (1822×1025) bölünür, her hücre
1280×720'ye küçültülür (parça satırlarının dosya adları `_p0`–`_p3` ile biter; ölçek bilgisi model ekibinin notundan).
Parça satırları eğitim listesinin yarısına yakınıdır: 23.994 / 48.834.

| Kaynak | Tam kare: satır (tekil) | 2×2 parça: satır | Bağlantı / sürüm | Lisans durumu |
|---|---:|---:|---|---|
| VisDrone-DET (gündüz kareleri) | 2.190 (2.190) | — | github.com/VisDrone/VisDrone-Dataset; hangi yıl sürümü olduğu kayıtlı değil (doğrulanmadı) | lisans metni bulunamadı |
| Okutama-Action TRAIN | 2.417 (2.417) | — | github.com/miquelmarti/Okutama-Action; TRAIN bölümü kareleri | doğrulanmadı |
| Okutama-Action TRAIN, yatan kişi kareleri | 1.399 (1.399) | — | aynı | doğrulanmadı |
| NOMAD (jüri test setinin 25 kişisi hariç) | 1.512 (504; her kare 3 kez) | — | github.com/ArtRuss/NOMAD (atıf: `test-seti/README.md`); depo sürümü kayıtlı değil | **CC BY 4.0, doğrulandı** |
| Tulpar TRAIN bölümü | 13.134 (13.134) | 16.096 | kaynak adresi doğrulanmadı | doğrulanmadı |
| TEKNOFEST HYZ 2025 oturum kareleri (3 oturum) | 2.250 (2.250) | 5.683 | yarışma oturum kayıtları; yeniden dağıtılmaz | doğrulanmadı |
| TEKNOFEST 2026 örnek videosu (takımın kendi etiketi) | 1.938 (969; her kare 2 kez) | 2.215 | yarışma örnek verisi | doğrulanmadı |
| **Toplam** | **24.840** | **23.994** | | |

- Sayılar liste kopyasından yeniden sayıldı ve `model/README.md`'deki tabloyla birebir aynı çıktı (Tulpar satırlarının
  toplamı 29.230; hepsi Tulpar'ın eğitim (TRAIN) klasöründen).
- Lisans sütunu `model/README.md` → "Veri ve ağırlık lisansları: birincil kaynak denetimi" tablosuyla aynıdır. Ağırlıklar
  AGPL-3.0 (Ultralytics, doğrulandı). COCO (ilk ön eğitim) koşulları doğrulanmadı.
- Kutu sayısı: 46.857 tekil görüntüde **141.783 insan, 290.314 taşıt** kutusu (zor örnek taramasının kare bazında
  kaydından; her tekil görüntü bir kez sayıldı). **Kaynak bazında kutu sayısı** bu kayıtlarda yok; bu belgeye yazılmadı.
- Sınıflar: kaynakların kendi sınıfları 0 = taşıt, 1 = insan olarak eşlendi; etiket biçimi YOLO metin.

## 3. Bölme kuralı

| Küme | İçerik | Nasıl bölündü | Ne için kullanıldı |
|---|---|---|---|
| Eğitim | `karma5_K1`, 48.834 satır (yukarıda) | kaynakların eğitim bölümleri | eğitim |
| Doğrulama | `karma5_dogrulama`, **582 kare** (22'si etiketsiz arka plan): VisDrone gündüz 324, TEKNOFEST 2026 örnek videosu 172, NOMAD 86. Tulpar karesi yok | TEKNOFEST 2026 videosunda her dizinin kare numarasına göre son %15'i; NOMAD'da jüri test kişileri dışındaki kişiler; VisDrone karelerinin hangi resmi bölümden geldiği kayıtlı değil (doğrulanmadı) | **en iyi turun seçimi** (erken durdurma) ve doğrulama ölçümleri |
| Ayrı ölçüm | `karma5_dogrulama_tulpar`: Tulpar doğrulama bölümünün 4.132 tam karesi + 16.528 parça (20.660 satır) | Tulpar'ın kendi doğrulama bölümü | yalnız sonradan ayrıca ölçüldü (karma5 ↔ karma6 karşılaştırması); seçimde **kullanılmadı** |
| Jüri test | `test-seti/`, NOMAD 100 kare, 25 kişi | kişi bazında: NOMAD aktör listesinde her 4. aktör | yalnız değerlendirme |

**En iyi tur hangi listeyle seçildi (582 / 4.132):** 582 karelik `karma5_dogrulama` ile. Kanıt: model ekibinin eğitim
kaydı okuması (`args.yaml` → `data: karma5_K1.yaml`, o dosyada `val: karma5_dogrulama.txt`; ev bilgisayarında, bu
depodan doğrulanamaz) ve sayıların tutarlılığı: eğitim kaydındaki en iyi doğrulama mAP50'si 0,686; 582 karelik listenin
ayrı ölçümü 0,685; 4.132 karelik Tulpar listesinin ölçümü ise 0,803 (2×2) / 0,746 (tam kare). Algoritma ekibinin ön kayıt
notundaki (EK v9.16b) "karma5 en iyi ağırlığı Tulpar listesiyle seçildi" yargısı bu bilgiyle düzeltildi; aynı notun
"bu bölümün 2.066 karesi karma4 eğitimindeydi" iddiası doğrulanmadı.

## 4. Doğrulama listesinde ölçüm (teslim ağırlığı)

Ultralytics val, imgsz 1280 (bakılan: kayıtlı kare ≤ 1280 → 1280), conf 0,001, IoU 0,7; 12 Aralık 23:48:

| Sınıf | AP50 | Kutu |
|---|---:|---:|
| taşıt | 0,7792 | 12.158 |
| insan | 0,5907 | 8.134 |
| mAP50 (mAP50-95) | 0,6850 (0,3778) | 20.292 |

Kutu sayıları etiket dosyalarından sayıldı (model ekibi); Ultralytics val günlüğü 20.291 der (1 fark, nedeni
doğrulanmadı). Bu liste tur seçiminde kullanıldığı için bu sayılar bağımsız test başarımı değildir.

## 5. Sızıntı denetimleri

| Denetim | Sonuç | Nerede / nasıl |
|---|---|---|
| Jüri test setinin 25 NOMAD kişisi ↔ eğitim listesi | **0 ortak** (eğitimdeki NOMAD: 42 kişi, 126 dizi) | `model/README.md`, `test-seti/README.md` (12 Aralık); bu belge için liste kopyasıyla dosya adındaki kişi numarasına göre yeniden yapıldı (13 Aralık) |
| MOTChallenge / PETS / VIRAT ↔ eğitim listesi | **0 eşleşme** | README → Z3 açık veri tekrarı → Sınırlar (4); liste kopyasında yol adında bu adlar geçen satır yok. Yalnız ad tabanlı; COCO'nun bu dizileri içermediği doğrulanmadı |
| Tulpar doğrulama bölümü ↔ eğitim listesi | **0 kare, 0 ortak klip** | algoritma ekibinin ön kayıt notu EK v9.16b (ev bilgisayarı); liste kopyasında Tulpar satırlarının hepsi eğitim klasöründen |
| Doğrulama listesi ↔ eğitim listesi | **ÖRTÜŞÜYOR (düzeltme)** | Önceki "0 ortak kare" notu yanlıştı: dosya adları farklı olsa da `test1` ile `Ornek-Veri-1-RGB` aynı TEKNOFEST 2026 örnek videosudur. Doğrulamanın bu videodan gelen 172 karesinin **30'u** eğitimdeki karelerle bayt düzeyinde aynı (SHA256), **52'si** daha eğitimdeki bir kareye 1–2 kare uzaklıkta (toplam 82/172 = %47,7; doğrulamanın tamamının 82/582'si). Ortak görüntülerin çoğunda iki listenin etiket dosyaları da farklı. Sonuç: en iyi turun seçimi ve doğrulama sayıları (0,685 / insan 0,591 / taşıt 0,779) iyimser olabilir; jüri seti (NOMAD) bu örtüşmeden etkilenmez (jüri aktörleri eğitim ve doğrulamada yok). |
| TEKNOFEST 2026 örnek videosu ↔ bağımsız test | bağımsız değil | 969 karesi eğitimde; bu video test için kullanılmadı (`model/README.md`) |

## 6. Sınırlar

- Liste dosyası, görüntüler ve `.pt` ağırlıkları depoda yok; jüri yukarıdaki sayıları yalnız özet ve kayıtlar üzerinden
  denetleyebilir.
- Kaynak sürümleri (VisDrone yılı, NOMAD ve Okutama depo durumu) eğitim sırasında kaydedilmedi.
- Tulpar ve iki TEKNOFEST kaynağının kullanım dayanağı birincil kaynaktan gösterilemedi; bu, satır sayısı olarak eğitim
  listesinin %85'idir (41.316 / 48.834).
