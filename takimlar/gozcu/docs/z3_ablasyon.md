# Z3 ek çözümleme (ablasyon) — 13 Aralık 2026

Betimleyici ek çözümlemedir: yeni seçim, ayar ya da aday yoktur; hesaplamadan önce ön kayda (EK v9.17) yazıldı ve karar
için kullanılmaz. Z3 kodu teslim kod yoludur: `src/boy_haritasi.py`, `BoyHaritasi(en_cok_nokta=2000)`.

- Model: YOLO26n karma5, eğitim 1280 px, fp32 CPU. "ara" = `karma5_K1_ara_best_11ara.pt`, "teslim" = `karma5_K1_best_kopya.pt`.
- Veri: (1) açık veri, beş MOTChallenge sabit kamera dizisi (bakılan kare MOT 960×540, PETS 768×576; 20.535 etiketli kişi;
  ayrıntı README → Z3 açık veri tekrarı); (2) kendi çekimimiz, Z3 ayar videosu (bakılan kare 3280×1845, 5 durak, 1531
  etiketli kişi; video yayımlanmadı). Ayar videosu Z3 için daha önce ayar/kanıt kümesiydi; burada yalnız betimleyicidir.
- Taban: 2×2 (tam kare + 2×2 parça). Ölçüt: kişi AP@0.5 farkı (kol − 2×2), küme (dizi/durak) bootstrap 2000 tekrar, seed 0,
  %95 GA. "Zor" = duran/oturan/yatan/örtülü kişi (yalnız kendi videomuzda etiketli).

## Kollar (tüm kişi AP@0.5 farkı, 2×2'ye göre)

| Kol | MOT, ara | MOT, teslim | Ayar videosu, ara, tüm | Ayar videosu, ara, zor |
|---|---|---|---|---|
| Z3 (teslim kod yolu) | +0,029 [+0,012, +0,043], 5/5 dizi | +0,0275 [+0,011, +0,043], 5/5 | +0,018 [+0,012, +0,022], 5/5 durak | +0,027 [+0,018, +0,040] |
| (a) yalnız puan ölçekleme (tüm puanlar p^0,7) | 0,000 | 0,000 | 0,000 | 0,000 |
| (b) y konumu karıştırılmış harita | +0,023 [+0,007, +0,036] | +0,022 | +0,019 | +0,031 |
| (b') eğimsiz sabit boy (ortanca) | +0,024 [+0,009, +0,035] | +0,023 | +0,017 | +0,029 |
| Z3 − (b) | +0,006 [−0,002, +0,020], 3/5 | +0,005 [−0,002, +0,019] | −0,002 [−0,007, +0,004] | −0,004 [−0,011, +0,004] |
| (c) ilk 10 karede dondurulmuş harita | +0,032 [+0,015, +0,044] | +0,030 | +0,018 | +0,029 |
| (c) ilk 50 karede dondurulmuş harita | +0,029 | +0,028 | +0,018 | +0,027 |

## (d) Isınma: harita sıfırlandıktan sonraki kare dilimi (ara ağırlık)

| Kare | MOT fark | MOT: haritanın tanımlı olduğu kare / ort. nokta | Ayar videosu fark | Ayar videosu: tanımlı / ort. nokta |
|---|---:|---|---:|---|
| 0–10 | +0,033 | %70 / 38 | +0,005 | %47 / 18 |
| 10–25 | +0,039 | %100 / 149 | +0,026 | %100 / 85 |
| 25–50 | +0,036 | %100 / 333 | +0,017 | %100 / 188 |
| 50–100 | +0,040 | %100 / 694 | +0,019 | %100 / 345 |
| 100+ | +0,015 | %100 / 1796 | +0,016 | %100 / 480 |

## (e) Kişi boyu dilimi (model girişinde, h·1280/W; ara ağırlık)

| Dilim | MOT (etiketli kişi) | Ayar videosu (etiketli kişi) |
|---|---|---|
| < 16 px | — (0) | +0,003 [−0,012, +0,029] (10) |
| 16–32 px | +0,016 (171, 2 dizi; GA alt ucu 0) | +0,018 [+0,011, +0,028], 5/5 durak (835) |
| > 32 px | +0,026 [+0,012, +0,039], 5/5 dizi (20.364) | −0,002 [−0,005, +0,001] (686) |

## (f) Maliyet

Dolu harita (2000 nokta), kare başına 40 tespit, numpy, dizüstü bilgisayar CPU'su: kare başına medyan 1,4–1,6 ms, p95 1,7–2,2 ms;
bellek dolu haritada 223 kB, tepe 423 kB (tracemalloc). Kartın A53 çekirdeklerinde **ölçülmedi**.

## Okuma

- (a) = 0: tüm puanları aynı tekdüze dönüşümle ölçeklemek AP'yi değiştirmez. Kazanç, tespitlerin birbirine göre yeniden
  sıralanmasından gelir.
- (b): konumu karıştırılmış harita ve eğimsiz sabit boy, kazancın MOT'ta yaklaşık %80'ini, ayar videosunda tamamını veriyor;
  Z3 − (b) iki veride de anlamlı değil. Yani kazancın çoğu perspektif eğiminden (satıra bağlı boy) değil, "bu sahnedeki tipik
  insan boyu" bilgisinden geliyor. Bu yüzden Z3'ü README'de "sahne boy önseli" diye adlandırıyoruz (küçültme koşulundaki ölçüm: `docs/z3_kucultme.md`).
- (c), (d): harita 10–25 karede doluyor; ilk 10 karede dondurmak kazancı koruyor. Sürekli güncellemenin ek katkısı görülmedi.
- (e): ayar videosunda kazanç 16–32 px insanda; 32 px üstünde yok. MOT'ta kişilerin neredeyse hepsi 32 px üstünde.
- Sınır: kendi videomuz Z3'ün ayar videosudur (bağımsız değil); MOT sahneleri model girişinde büyütülür (kart senaryosu
  küçültmedir). Bu tablo kazancın kaynağını betimler, yeni kanıt değildir.

## Sızıntı denetimi (EK v9.21a)

| Veri | Model eğitimi (uzun kenar) | Bakılan px ve özgün ızgaraya göre ölçek |
|---|---|---|
| MOT K1, kart oranında küçültme | 1280 px | 1920x1080 özgün ızgara, tam kare ×0,390, parça ×0,702 |
| Kendi sabit kamera videomuz (3280x1845, 5 durak) | 1280 px | 3280x1845 özgün ızgara, tam kare ×0,390, parça ×0,702 |

MOT için teslim `model.onnx` (CPU fp32) kullanıldı. Kendi videomuzun önbelleği aynı eğitim hattındaki ara kontrol noktası (`.pt`) ile alındı.

Sabit ortanca (SABIT) nedenseldir. Yalnız geçmiş karelerin p ≥ 0,500 olan insan tespitlerini kullanır ve her dizi veya alt-durak başında sıfırlanır. Her karede haritadaki nokta sayısını önceki karelerde biriken nokta sayısıyla karşılaştırdık.

| Sayısal denetim | Model eğitimi (uzun kenar) | Bakılan px | Hatalı kare |
|---|---|---|---:|
| MOT K1 | 1280 px | 1920x1080, tam ×0,390, parça ×0,702 | 0 |
| Kendi sabit kamera videomuz | 1280 px | 3280x1845, tam ×0,390, parça ×0,702 | 0 |

GENEL, aynı veri setindeki diğer dizilerin veya durakların tespitlerinden model girişi px cinsinden hesaplanıp dondurulan tek boy ortancasıdır. B, taban koldur.

| AP50 farkı (küme bootstrap GA95) | MOT K1 · eğitim 1280 px · 1920x1080, tam ×0,390, parça ×0,702 | Kendi sabit kamera videomuz · eğitim 1280 px · 3280x1845, tam ×0,390, parça ×0,702 |
|---|---|---|
| GENEL − B | −0,014 [−0,035, +0,009], 0/5 dizi | +0,018 [+0,014, +0,023], 5/5 durak |
| SABIT − B | +0,010 [−0,016, +0,027], 4/5 dizi | +0,017 [+0,013, +0,022], 5/5 durak |
| Z3 − GENEL | +0,032 [+0,001, +0,067], 5/5 dizi | −0,001 [−0,006, +0,003], 2/5 durak |
| SABIT − GENEL | +0,024 [−0,023, +0,056], 5/5 dizi | −0,001 [−0,003, +0,001], 1/5 durak |

Kendi sabit kamera videomuzda (eğitim 1280 px, bakılan 3280x1845, tam ×0,390, parça ×0,702) durak 1–5 aynı bahçede. Dondurulmuş ortancalar model girişinde 30,580–30,970 px aralığında. GENEL ile SABIT ayrışmıyor. Tablodaki 5/5, toplam 120 etiketli kare içeren tek videonun beş kamera durağının her birinde farkın pozitif olduğunu gösterir.

MOT ortancasını kendi videomuza taşıyan GENEL_X, B'ye göre +0,035 AP50 verdi (eğitim 1280 px, bakılan 3280x1845, tam ×0,390, parça ×0,702). Bu karşılaştırma ön kayıtlı değildi. Sonucun açıklaması yok ve karar için kullanılmadı.

Kazanç, sahneye uyarlanan boy önselinden geliyor. Konum eğimi ek kazanç göstermiyor (EK v9.19).
