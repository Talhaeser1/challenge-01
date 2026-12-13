# Z3 sahne boy önseli: küçültme koşulunda ölçüm ve çalışma eşiği (13 Aralık 2026)

Betimleyici ölçümdür; kabul kuralı yoktur. Ön kayıt (EK v9.19) önbellek üretilmeden ve sonuç görülmeden yazıldı; betiklerin
SHA256 özetleri ön kayıtta duruyor. Sonuçlar EK v9.19a'ya yazıldı; parametre değişmedi. Yeni seçim, ayar ya da aday yoktur.

Soru: (1) Z3 kartın küçültme koşulunda (3280×1845 karenin modele küçültülerek girdiği durumda) ve çok küçük insanlarda da
kazanç veriyor mu? (2) Z3'ün konuma bağlı boy haritası, eğimsiz sabit ortanca boydan ve Lee-2016 tarzı dondurulmuş
haritadan ayrışıyor mu? (3) Sabit 0,25 eşiğinde ve sabit yanlış alarm düzeyinde ne değişiyor?

## Yöntem

**Model ve çözünürlük.** MOT kümelerinde teslim modeli `model/model.onnx` (karma5 son en iyi ağırlık), CPU fp32, giriş
1280×736, eğitim 1280 px. Kendi videomuzda mevcut 2×2 önbelleği kullanıldı; bu önbellek **karma5 ara ağırlığıyla**
(`karma5_K1_ara_best_11ara.pt`) üretilmiştir, teslim ONNX ile değil.

**Kart geometrisinin taklidi.** Teslim kodu her pencereyi 1280×736'yı dolduracak şekilde ölçekler; MOT karesi bu yüzden kart
ölçeğine ancak ölçek sabitlenerek getirilebilir. Bu ölçüm için ayrı bir önbellek betiği (`src/analiz/kucult_onbellek.py`) her pencereyi özgün
ızgarada keser, sabit ölçekle küçültür (INTER_AREA), 1280×736 gri tuvalin ortasına koyar; birleştirme teslimle aynıdır (en çok
3000 aday, sınıf bazında NMS 0,5, en çok 300, parça kenar süzmesi kartın 1,40 giriş pikseline denk). Mekanik denetim
(ölçümden önce): teslim ölçeklerinde teslim `Tespitci` 2×2 ile ilk 200 puan birebir aynı (fark 0).

**Koşullar** (ölçek, özgün ızgaraya göre; parça/tam oranı kartla aynı):

| Koşul | Tam kare ölçeği | 2×2 parça ölçeği | Veri |
|---|---|---|---|
| K1 "kart oranı" | ×0,390 | ×0,702 | MOT, 5 dizi |
| K2 "küçük insan" | dizi başına, ortanca hedef insan tam kare girişinde **16 px** olacak şekilde: MOT17-02 0,157, MOT17-04 0,094, MOT17-09 0,056, MOT20-01 0,091, PETS09-S2L1 0,200 | tam × 0,702/0,390 | MOT, 5 dizi |
| Kendi videomuz | ×0,390 (3280×1845 kare) | ×0,702 | gerçek kart geometrisi |

K2'nin ölçeği yalnız etiket boy istatistiğinden hesaplandı (tespit sonucu görülmeden). K2 şu yüzden eklendi: K1'de hedef
insanların tam kare girişinde 32 px altında kalan oranı MOT17-02 %35, MOT17-04 %0, MOT17-09 %0, MOT20-01 %2, PETS %54'tür;
K1 tek başına küçük insan koşulunu sağlamıyor.

**Kümeler.** MOT: 5 dizi (MOT17-02/04/09, MOT20-01, PETS09-S2L1), 1244 kare, 20.535 hedef insan; kare adımı ve etiket
kuralları açık veri tekrarıyla aynı (`docs/on_kayit_z3_acik.md`). Kendi videomuz: Z3'ün **ayar videosu** (3280×1845,
5 durak; bu ölçümün önbelleğinde 557 kare, bunların 120'si etiketli, 1531 insan; video yayımlanmadı, `docs/kisisel_veri.md`). Bu video Z3'ün
ayarında kullanıldığı için bağımsız kanıt değildir.

**Kollar** (kutular aynı, yalnız insan puanı değişir):

- **2×2 (taban):** önbellekteki puanlar.
- **Z3:** teslim `src/boy_haritasi.py`, `BoyHaritasi(en_cok_nokta=2000)`; doğrusal boy(y_alt), çevrim içi sürekli güncellenir;
  uyumlu boyda p → p^0,7, çok uyumsuzda yarıya indirme.
- **Sabit ortanca boy:** eğimsiz; beklenen boy harita noktalarının ortancası, Z3 ile aynı nokta/yayılım/oran kuralları.
- **Lee-2016 tarzı:** etiketsiz uyarlama; sıfırlamadan sonraki ilk 25 karenin p ≥ 0,5 insanlarından Z3'le aynı kırpmalı doğru
  kurulur ve **dondurulur**; σ = 1,4826·MAD(ln oran) (alt sınır 0,05); p' = p·exp(−½(ln r/σ)²). Lee ve ark. (ECCV 2016)
  doğruyu eğitim kümesinden kestirir; burada etiket kullanılmaz, yalnız çarpımsal Gauss yeniden puanlama ve dondurma taklit
  edilir.

**İstatistik.** Kişi AP@0.5 (101 nokta, IoU 0,5, açgözlü; yok sayılan etikete eşleşen tespit atılır). Küme = dizi / durak.
%95 GA: küme bootstrap, 2000 tekrar. p: kesin permütasyon, 2^5 kol takası, havuz AP farkı üzerinden, çift yönlü; en küçük
olası değer 0,0625. "a/5": kolun tabandan iyi olduğu küme sayısı. Önceden yazılan yorum kuralı: Z3 − sabit ortanca farkının
GA'sı 0'ı kapsıyorsa "Z3 sabit ortancadan ayrışmıyor" yazılır.

## 1. AP@0.5 farkları (tüm insanlar)

| Veri | 2×2 | Z3 − 2×2 | Sabit ortanca − 2×2 | Lee tarzı − 2×2 | Z3 − sabit ortanca |
|---|---:|---|---|---|---|
| MOT K1 (×0,39) | 0,649 | **+0,018** [+0,007, +0,034] p=0,38, 5/5 | +0,010 [−0,016, +0,027] 4/5 | +0,004 [−0,011, +0,021] 3/5 | +0,008 [−0,004, +0,034] 2/5 |
| MOT K2 (ortanca 16 px) | 0,528 | +0,001 [−0,007, +0,004] p=0,81, 3/5 | −0,003 [−0,017, +0,004] 2/5 | **−0,059** [−0,074, −0,044] 0/5 | +0,004 [+0,000, +0,011] 4/5 |
| Kendi videomuz (3280, tümü) | 0,631 | **+0,018** [+0,012, +0,022] p=0,19, 5/5 | **+0,017** [+0,013, +0,022] 5/5 | **−0,075** [−0,104, −0,045] 0/5 | +0,000 [−0,005, +0,004] 3/5 |
| Kendi videomuz, zor kişi | 0,698 | **+0,027** [+0,018, +0,040] 5/5 | **+0,029** [+0,021, +0,042] 5/5 | **−0,098** 0/5 | −0,002 [−0,008, +0,005] 3/5 |

Ön kayıtlı yorum kuralına göre:

- **MOT K1:** Z3 − sabit ortanca GA'sı 0'ı kapsıyor → **Z3 sabit ortancadan ayrışmıyor.**
- **Kendi videomuz:** tümde ve zor kişide 0'ı kapsıyor → **Z3 sabit ortancadan ayrışmıyor.**
- **MOT K2:** aralık [+0,0004, +0,011] 0'ı kapsamıyor; ama iki kolun da 2×2'ye göre farkı yaklaşık 0 (Z3 +0,001, sabit −0,003).

## 2. Boy dilimleri

Tam kare model girişindeki boy (h·s_f). Hücre: Z3 − 2×2 [GA] / sabit ortanca − 2×2 / Z3 − sabit ortanca [GA].

| Veri | < 16 px | 16–32 px | > 32 px |
|---|---|---|---|
| MOT K1 | 37 kişi: AP her kolda ≈ 0 (ölçülemez) | 3638 kişi: +0,011 [−0,003, +0,054] / −0,015 / +0,026 [−0,004, +0,083] | 16.860 kişi: **+0,012** [+0,004, +0,031] / +0,004 / +0,009 [−0,000, +0,035] |
| MOT K2 | 10.138 kişi: +0,003 [−0,010, +0,012] / −0,003 / +0,006 [−0,001, +0,014] | 9652 kişi: −0,001 [−0,008, +0,003] / −0,003 / +0,003 [−0,001, +0,012] | 745 kişi (2 dizi): +0,004 / −0,010 / +0,014 |
| Kendi videomuz | 10 kişi: +0,011 (küçük örnek) | 835 kişi: **+0,018** [+0,011, +0,028] / **+0,015** [+0,008, +0,024] / +0,003 [+0,001, +0,005] 5/5 | 686 kişi: −0,002 / −0,003 / +0,001 |

Lee tarzı kol, K1 dışındaki bütün verilerde ve bütün dilimlerde negatif (K2'de dilimlere göre −0,04 / −0,075 / −0,086).

## 3. Çalışma eşiği (puan ≥ 0,25) ve sabit yanlış alarm düzeyi

2×2 satırı mutlak değerdir; diğer satırlar kol − 2×2 farkıdır [küme bootstrap %95 GA]. YA/kare: kare başına yanlış alarm.
"Duy @ L YA/kare": yanlış alarm kare başına L olacak şekilde eşik her kolda ayrı seçildiğinde duyarlılık.

| Veri | Kol | Kesinlik | Duyarlılık | YA/kare | Duy @ 0,1 YA/kare | Duy @ 1,0 YA/kare |
|---|---|---|---|---|---|---|
| MOT K1 | 2×2 | 0,816 | 0,568 | 2,11 | 0,240 | 0,504 |
| | Z3 | −0,054 [−0,075, −0,022] | **+0,038** [+0,016, +0,052] | +1,01 | +0,033 [−0,001, +0,085] | **+0,025** [+0,003, +0,056] |
| | Sabit ortanca | −0,012 | +0,018 [−0,019, +0,037] | +0,25 | +0,026 [+0,001, +0,064] | +0,024 [−0,017, +0,040] |
| | Lee tarzı | +0,121 | −0,134 | −1,63 | +0,003 | +0,000 |
| MOT K2 | 2×2 | 0,818 | 0,425 | 1,57 | 0,181 | 0,393 |
| | Z3 | −0,161 | +0,064 [+0,018, +0,093] | +2,66 | +0,017 [−0,001, +0,035] | +0,002 [−0,001, +0,008] |
| | Sabit ortanca | −0,146 | +0,057 | +2,32 | +0,018 [+0,001, +0,042] | +0,001 |
| | Lee tarzı | +0,106 | −0,172 | −1,22 | −0,015 | −0,066 |
| Kendi videomuz | 2×2 | 0,713 | 0,554 | 2,85 | 0,236 | 0,428 |
| | Z3 | −0,088 | **+0,084** [+0,058, +0,109] | +2,03 | +0,010 [−0,016, +0,050] | **+0,030** [+0,007, +0,038] |
| | Sabit ortanca | −0,095 | +0,084 | +2,18 | +0,018 [−0,020, +0,052] | +0,033 [+0,008, +0,046] |
| | Lee tarzı | +0,077 | −0,165 | −1,53 | −0,075 | −0,072 |
| Kendi videomuz, zor kişi | Z3 | −0,098 | +0,106 [+0,063, +0,143] | +2,03 | +0,017 [−0,017, +0,068] | **+0,043** [+0,014, +0,059] |
| | Sabit ortanca | −0,105 | +0,106 | +2,18 | +0,029 | +0,050 [+0,017, +0,065] |

Not: Z3 ve sabit ortanca uyumlu boydaki puanları p^0,7 ile yükselttiği için, aynı 0,25 eşiğinde duyarlılık artarken yanlış
alarm da artar ve kesinlik düşer. Adil karşılaştırma sabit yanlış alarm sütunlarıdır: 1,0 YA/karede Z3 duyarlılığı MOT K1'de
+0,025, kendi videomuzda +0,030; MOT K2'de +0,002.

## 4. Eşik ve yöntemin birlikte değiştiği deney (EK v9.20 / v9.20a)

Eğitim 1280 px. MOT K1 (özgün 1920×1080 px ızgara, tam ×0,390, parça ×0,702 (kart oranı)) · MOT K2 (tam kare girişinde ortanca insan boyu 16 px) · Kendi sabit kamera videomuz (3280×1845 px, tam ×0,390, parça ×0,702).

Ön kayıtlı tek koşuda 2×2 @0,250 ile Z3 @0,379 karşılaştırıldı (küme bootstrap %95 GA). Aşağıdaki tarihsel tablo iki değişikliğin toplamını gösterir. Z3’ün tek başına etkisi için “Aynı eşikte karşılaştırma” bölümüne bakın.

| Veri | Kesinlik | Duyarlılık | YA/kare |
|---|---|---|---|
| MOT K1 (kart oranı) | 0,816 → 0,854 (+0,038 [+0,018, +0,063]) | 0,568 → 0,566 (−0,002 [−0,004, −0,001]) | 2,11 → 1,60 |
| MOT K2 (ortanca 16 px) | 0,818 → 0,827 (+0,010 [+0,007, +0,015]) | 0,425 → 0,423 (−0,002 [−0,005, −0,001]) | 1,57 → 1,46 |
| Kendi videomuz (3280) | 0,713 → 0,768 (+0,055 [+0,033, +0,085]) | 0,554 → 0,537 (−0,017 [−0,026, −0,009]) | 2,85 → 2,08 |
| Kendi videomuz, zor kişi | 0,594 → 0,663 (+0,068 [+0,039, +0,114]) | 0,698 → 0,681 (−0,017 [−0,026, −0,007]) | 2,85 → 2,08 |

Yanlış alarmdaki düşüş eşiğin yükseltilmesinden kaynaklanıyor. Aynı eşikte Z3 hem duyarlılığı hem de yanlış alarm sayısını artırıyor, kesinliği düşürüyor. Bu deneyden bir çalışma noktası önerisi çıkarılamaz. Varsayılan insan çıkış eşiği 2x2+z3 kipinde 0,25^0,7 ≈ 0,379, diğer kiplerde 0,250. Bu seçim tüm puanlarla hesaplanan AP’yi etkilemez. Kendi videomuz Z3 ayarında da kullanıldı. Bağımsız yeni veriyle doğrulama yapılmadı.

## Aynı eşikte karşılaştırma (EK v9.23a)

Eğitim 1280 px. MOT K1 (özgün 1920×1080 px ızgara, tam ×0,390, parça ×0,702 (kart oranı)) · MOT K2 (tam kare girişinde ortanca insan boyu 16 px) · Kendi sabit kamera videomuz (3280×1845 px, tam ×0,390, parça ×0,702).

B, Z3 kapalı 2×2 kipidir. Tabloda tüm insanlar için mutlak değerler yer alır. 0,379 hesapta kullanılan 0,25^0,7 eşiğinin yuvarlanmış gösterimidir. YA/kare, kare başına yanlış alarm sayısıdır.

| Veri | Kol ve eşik | Kesinlik | Duyarlılık | YA/kare |
|---|---|---:|---:|---:|
| MOT K1 | B@0,250 | 0,816 | 0,568 | 2,113 |
| MOT K1 | B@0,379 | 0,878 | 0,523 | 1,203 |
| MOT K1 | Z3@0,379 | 0,854 | 0,566 | 1,601 |
| MOT K2 | B@0,250 | 0,818 | 0,425 | 1,565 |
| MOT K2 | B@0,379 | 0,885 | 0,368 | 0,793 |
| MOT K2 | Z3@0,379 | 0,827 | 0,423 | 1,458 |
| Kendi sabit kamera videomuz | B@0,250 | 0,713 | 0,554 | 2,850 |
| Kendi sabit kamera videomuz | B@0,379 | 0,826 | 0,442 | 1,192 |
| Kendi sabit kamera videomuz | Z3@0,379 | 0,768 | 0,537 | 2,075 |

MOT K1, MOT K2 ve kendi videomuz sırasıyla ele alındığında, yalnızca B eşiğini 0,250’den 0,379’a yükseltmek YA/kareyi −0,910 / −0,773 / −1,658 değiştiriyor. Aynı 0,379 eşiğinde Z3 − B farkı YA/karede +0,399 / +0,666 / +0,883, duyarlılıkta +0,043 / +0,055 / +0,095, kesinlikte −0,024 / −0,057 / −0,058 oluyor. Her kolun eşiği ayrı ayrı 1,000 YA/kareye ayarlandığında Z3 − B duyarlılık farkı aynı sırayla +0,025 / +0,002 / +0,030 (EK v9.19).

## Okuma

- **Kart oranında kazanç var:** MOT K1 +0,018 [+0,007, +0,034] 5/5 dizi; kendi videomuzda +0,018 [+0,012, +0,022] 5/5 durak.
- **En küçük insanlarda (ortanca 16 px, K2) kazanç yok:** +0,001 [−0,007, +0,004]; < 16 px ve 16–32 px dilimlerinde de ≈ 0.
- **Kazanç sabit ortanca boydan ayrışmıyor:** K1'de ve kendi videomuzda Z3 − sabit ortanca GA'sı 0'ı kapsıyor. Konuma bağlı
  boy haritasının (perspektif eğimi) ek katkısı gösterilemedi; kazanç sahnenin tipik insan boyu bilgisinden geliyor. Bu,
  ek çözümlemeyle (`docs/z3_ablasyon.md`, (b) ve (b')) tutarlı.
- **Lee-2016 tarzı dondurulmuş doğru + Gauss yeniden puanlama zarar veriyor:** K2'de −0,059, kendi videomuzda −0,075 (0/5).
  Z3'ün çevrim içi güncellemesi ve eşikli yumuşak puanlaması (p^0,7 / yarıya indirme) bu koldan ayrışıyor. Ek çözümlemede
  yalnız ilk 10 karede dondurulmuş Z3 haritası kazancı koruduğu için zararın büyük olasılıkla dondurmadan değil çarpımsal Gauss
  puanlamasından geldiğini düşünüyoruz; bu ayrıca sınanmadı.
- **Eşik (EK v9.23a)** — Yanlış alarmdaki düşüş eşiğin yükseltilmesinden kaynaklanıyor. Aynı eşikte Z3 hem duyarlılığı hem de yanlış alarm sayısını artırıyor, kesinliği düşürüyor. Eğitim 1280 px. MOT K1 (özgün 1920×1080 px ızgara, tam ×0,390, parça ×0,702 (kart oranı)) · MOT K2 (tam kare girişinde ortanca insan boyu 16 px) · Kendi sabit kamera videomuz (3280×1845 px, tam ×0,390, parça ×0,702). 1,000 YA/karede Z3 − 2×2 duyarlılık farkı sırasıyla +0,025 / +0,002 / +0,030.

## Sınırlar

- **Permütasyon gücü:** 5 kümeyle kesin permütasyonda en küçük olası p 0,0625'tir ve test havuz AP üzerindedir; p 0,19–0,81
  çıktı, anlamlı değil. GA'lar küme bootstrap'tır; yalnız 5 kümeyle kapsamları düşük olabilir.
- **K1'de parça büyütme:** MOT videoları özgün 1920×1080'in yarısıdır (960×540). K1'de 2×2 parça kaynağı 960'tan ×1,40
  büyütülerek modele girer; parçadaki ayrıntı kartınkinden azdır. Tam kare ise küçültülür.
- **Kendi videomuz bağımsız değil:** Z3'ün ayar videosudur ve önbelleği karma5 ara ağırlığıyla üretildi (teslim ONNX değil).
- **K2 yapay küçültmedir:** küçük insan, yaya sahnesi kareleri küçültülerek elde edildi; gerçek uzak insanın görünümü (sis,
  sıkıştırma, kamera çözünürlüğü) farklı olabilir. Sahneler arama-kurtarma alanı değil.
- Betimleyicidir; kabul kuralı yoktur, karar için kullanılmadı.

## Yeniden hesaplama

`python src/analiz/z3_kucultme_olc.py --onbellek <klasör> --etiket <MOT etiket klasörü> [--kendi <pkl>] --cikti <json>`
(yalnız numpy, Z3 için `src/boy_haritasi.py`). EK v9.20’deki farklı eşikli karşılaştırmanın betiği `python src/analiz/calisma_noktasi.py` (aynı argümanlar),
sayıları `docs/sonuclar/z3_calisma_noktasi.json`. Önbellek (yalnız kutu ve puan, görüntü yok) depoda değil; onu üreten betik `src/analiz/kucult_onbellek.py`
(aşağıda "Yeniden üretim"); MOT görüntüleri CC BY-NC-SA 3.0 lisanslıdır (`docs/veri_kaynagi_acik.md`), kendi videomuz kişisel veri nedeniyle
yayımlanmaz. Bu ölçümün tüm sayıları (dizi/durak başına farklar dahil) `docs/sonuclar/z3_kucultme_sonuc.json` dosyasındadır;
kendi videomuzun durakları `durak_1`…`durak_5` olarak adlandırıldı.

## Yeniden üretim

MOT önbelleği artık depodaki `src/analiz/kucult_onbellek.py` ile sıfırdan üretilebilir (teslim `model/model.onnx`, ONNX
Runtime CPU, K1 ve K2; MOT videoları ve etiketleri `docs/veri_kaynagi_acik.md`'deki gibi indirilir, yollar parametredir):

```
python src/analiz/kucult_onbellek.py --video <video klasörü> --etiket <etiket klasörü> --onbellek <önbellek>
python src/analiz/z3_kucultme_olc.py --onbellek <önbellek> --etiket <etiket klasörü> --cikti <json>
```

İlk komut 5 dizi × 2 koşul = 2 × 1244 kare üretir; ölçüm bilgisayarında (CPU) K1 ≈ 14 dk, K2 ≈ 13 dk (toplam ≈ 27 dk).
`--dizi` ve `--en-cok-kare` ile kısmi koşu yapılabilir; var olan kareler atlanır. Kendi videomuzun önbelleği bu betikle
üretilmez ve depoda yoktur (kişisel veri); `z3_kucultme_olc.py` o kolu yalnız `--kendi <pkl>` verilirse koşar, verilmezse
yalnız MOT K1/K2 sonuçları çıkar.

**Doğrulama (13 Aralık, MOT20-01, 86 kare, K1 + K2):** yeni betikle üretilen 172 npz, ölçümde kullanılan özgün önbellekle
kutu, puan ve sınıf olarak **birebir aynı** (en büyük fark 0). Bu önbellekten `z3_kucultme_olc.py` ile hesaplanan dizi
farkları `docs/sonuclar/z3_kucultme_sonuc.json`'daki MOT20-01 değerleriyle 30 sayının 30'unda aynı (en büyük fark 0; ör. K1
Z3 − 2×2 +0,021, K2 Z3 − 2×2 −0,0004, K2 Lee tarzı − 2×2 −0,057). Üretim süresi bu dizide 102 sn (özgün koşu 103 sn). Diğer
dört dizi yeniden üretilmedi.
