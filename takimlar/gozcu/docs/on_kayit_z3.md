# Z3 boy haritası — ön kayıt (sadeleştirilmiş kopya)

Bu belge, takımın iç ön kayıt dosyasındaki Z3 ile ilgili eklerin (EK v9, v9.1, v9.3, v9.9, v9.10, v9.11) sadeleştirilmiş
kopyasıdır. Kişisel bilgi, dosya yolları ve video adları çıkarıldı; videolar görevleriyle, duraklar numarayla anılır.
Anlam değiştirilmedi; Z3 dışındaki adayların (Z1, Z2, Z9) ayrıntısı yalnız karşılaştırma için gereken kadar bırakıldı.
Sonuçlar: README, "Z3 boy haritası" bölümü; durak bazında veri: `docs/sonuclar/`; yeniden hesaplama:
`python src/analiz/bootstrap_durak.py`.

İç dosyanın SHA256 özeti (12 Aralık 2026, bu kopya alınırken):
`9a5f2a9fa135cc9d0c6563294d61742b8a59012afaaf414cbef72eb053329dac`. İç dosya ve ölçüm kodu depoda değildir (veri
yayımlanmadığı için); aşağıdaki SHA'lar ön kayda yazılan değerlerdir ve 12 Aralık'ta dosyaların güncel hâliyle aynıdır.

## EK v9 — 11 Aralık 2026 (videolar geldi; ölçümden ve ön etiketten ÖNCE): bölme birimi = sabit durak

- Veri: yüksek bir pencereden, kar yağışı altında, elde tutularak çekilmiş 4K (3840×2160, 30 fps) videolar.
  Birim = "sabit durak" (kameranın sabit kaldığı aralık; 0,5 sn'de kayma < 25 px, toplam < 150 px, ≥ 15 sn).
- Bölme (videolara bakmadan, yalnız manzara/süre bilgisiyle):
  - AYAR: ayar videosu 1 (3 durak, yol/kaldırım) + ayar videosu 2 (5 durak, bahçe).
  - DOĞRULAMA: doğrulama videosu (1 durak, yakından yatan kişiler).
  - TEST (kapalı, bir kez): test videosu 1 (3 durak, ayar videosu 1 ile AYNI manzara) + test videosu 2 (3 durak, YENİ
    manzara). Depodaki CSV'de durak 1–3 ve 4–6.
- İşleme: yalnız duraklardan 5 fps; 3840 → 3280 INTER_AREA (büyütme yok) → 3280×1845 (kartın kamera karesi); durak içi
  titreme hizalanır. Boy haritası durak başında sıfırlanır.
- Veri küçük: güven aralıkları durak düzeyinde küme bootstrap ile; küçüklük açıkça yazılır.

## EK v9.1 — 11 Aralık (1. tur adayları; HİÇBİR kendi çekim sonucu görülmeden, parametreler önceden sabit)

Tüm adaylar 2×2 çıktısının üstünde çalışır, ek çıkarım yapmaz (kare başına 5), nedenseldir (yalnız geçmiş kareler),
durak başında sıfırlanır.

- **Z3 boy haritası:** durağın geçmiş karelerindeki p ≥ 0,5 insan tespitlerinden boy = max(h, w) ~ a·y_alt + b
  (2 tur kırpmalı en küçük kareler, n ≥ 8); r = boy / beklenen; 0,67 ≤ r ≤ 1,5 → p^0,7; r < 0,4 ya da r > 2,5 → 0,5·p.
- (Z1 iz tutma, Z2 bellek: aynı turda ölçülen diğer adaylar.)
- Izgara/ayar yok (veri küçük). Ölçü: ayar duraklarında elle kontrol edilmiş kareler; Z − 2×2 eşli fark, durak kümeli
  bootstrap (5000).
- Kabul ölçütü (C2): zor farkı ≥ +0,03 ve GA alt ucu > 0; tüm kişi farkı > −0,01.
- Bilinen yanlılık: ön etiket karma5 2×2'den geliyor (2×2 lehine olabilir); raporda yazılır.

## EK v9.3 — 11 Aralık (bağımsız denetim bulguları; ölçüm ÖNCESİ)

- Z3: y_alt yayılımı < 0,1·H ise kural uygulanmaz (eğim tanımsız); 2 tur kırpma gerçekten uygulanır (kod hatası
  düzeltildi).
- Kontrol örneklemi: durak başına 24 kare; yarısı zor an önerisinden, yarısı düz rastgele (tohum 11).
- İstatistik: durak başına fark tablosu + işaret çevirmeli kesin permütasyon. Doğrulama tek durak → yalnız nokta tahmini
  ve yön (GA yok).
- (EK v9.4, aynı gün, ölçüm öncesi: ana ölçü kişi düzeyinde; "zor kişi" = duran/oturan/yatan/örtülü, zor olmayan kişiye
  eşleşen tespit yok sayılır. Yan ölçü: tüm kişiler.)

## EK v9.9 — 12 Aralık (doğrulama ölçümünden ÖNCE; doğrulama etiketlerine/sonucuna bakılmadan)

- Kalan adaylar (ayar videosu 2 kanıt ölçümünden): Z9 (kontrast artırma, C2 geçti) ve Z3 (5/5 durakta artı, +0,027,
  eşik altı). Taban 2×2. Raporlanacak satırlar yalnız bunlar.
- Model: karma5 ara ağırlığı (`karma5_K1_ara_best_11ara.pt`). Parametreler aynı.
- Doğrulama tek durak, 24 kare → yalnız nokta tahmini + yön. Başarı yönü: Z − 2×2 > 0 (zor kişi) ve tüm kişi > −0,01.

SHA256 `86f82fa1c1cc955dc73e17d377ea47323d866ce82a99686cc9c618d5f2de6539` ölçüm kodu (Z1/Z2/Z3 kolları)
SHA256 `60b20a42b00919942d893e87e2acec9a7a1bbabff0977308a80057a75cd7389e` Z9 aday dosyası

## EK v9.10 — 12 Aralık (TEST ölçümünden ÖNCE; TEST etiketlerine/sonucuna bakılmadan)

- TEST = test videosu 1 + 2 (6 durak, 144 kare). Ölçüm bir kez, kilitli kipte.
- Adaylar: BİRİNCİL Z3 (ayar 5/5 durak artı, doğrulama artı), İKİNCİL Z9 (yalnız raporlanır). Çoklu karşılaştırma:
  Holm, 2 aday, durak permütasyonu p. Taban 2×2.
- Model: karma5 ara ağırlığı. Kabul: C2 (zor kişi ≥ +0,03, durak bootstrap GA alt ucu > 0, tüm kişi > −0,01).

SHA256 `60b20a42b00919942d893e87e2acec9a7a1bbabff0977308a80057a75cd7389e` Z9 aday dosyası
SHA256 `86f82fa1c1cc955dc73e17d377ea47323d866ce82a99686cc9c618d5f2de6539` ölçüm kodu
SHA256 `a79e32f5e3d60cc63e789e157f77f23a27f2966c1e46cbddbff5dd694534b6ea` analiz kodu (AP + bootstrap)

## EK v9.11 — 12 Aralık (TEST sonucuna bakılmadan)

- TEST açılış tarihi 18 Aralık'tan 12 Aralık'a çekildi (18 Aralık iç kuraldı). Aday listesi, model, ölçüt (C2) ve Holm
  EK v9.10'daki gibi; değişiklik yok. TEST bir kez koşulur; sonrasında hiçbir aday parametresi değişmez.

## Sonuç (ön kayıttan sonra; README ile aynı)

TEST'te tüm kişi 0,431 → 0,458 (+0,028, %95 GA [+0,013, +0,059]); zor kişi +0,033, GA [−0,009, +0,066]. C2'nin
"GA alt ucu > 0" şartı zor kişide sağlanmadığı için ana kabul ölçütü **geçilmedi**. Depodaki
`src/analiz/bootstrap_durak.py`, `docs/sonuclar/` CSV'lerinden bu sayıları birebir yeniden üretir.

EK v9.3 ve v9.10'da söz verilen ek raporlar:

- İşaret çevirmeli kesin permütasyon (tek yönlü; farkı tanımsız duraklar, yani hedef kişisi olmayanlar, dışarıda):
  tüm kişide 4 durak (16 işaret), zor kişide 3 durak (8 işaret). Z3 − 2×2: tüm kişi p = 0,125, zor kişi p = 0,25.
  Z9 − 2×2: tüm kişi p = 0,5625, zor kişi p = 0,75.
- Holm (2 aday): Z3 tüm kişi 0,25, zor kişi 0,50; Z9 tüm kişi 0,5625, zor kişi 0,75. Ön kayıtta α yazılmadı. Bu durak
  sayısıyla en küçük ulaşılabilir p (1/16 ve 1/8) Holm'la 0,125 ve 0,25 olur; α = 0,05'te anlamlılık mümkün değildi.
- Bilinen yanlılık (EK v9.1'de yazıldığı gibi): test etiketleri karma5 2×2 ön etiketinin elle kontrol edilmesiyle
  hazırlandı; ölçüm 2×2 tabanı lehine yanlı olabilir. Yanlılığın büyüklüğü ölçülmedi.
- Model: ön kayıt gereği karma5 ara ağırlığı. Teslim modeli (`model/model.onnx`) karma5'in son en iyi ağırlığıdır; Z3
  kazancı teslim ağırlığıyla ölçülmedi.
- Kare sayısı: test bölümünde 6 durak 5 fps ile işlendi (624 akış karesi; Z3 haritası hepsiyle güncellenir). AP yalnız
  durak başına 24, toplam 144 elle kontrol edilmiş karede hesaplandı.
