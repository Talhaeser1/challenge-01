# Z3 açık veri tekrarı — ön kayıt (sadeleştirilmiş kopya)

Bu belge, takımın iç ön kayıt dosyasındaki EK v9.15'in sadeleştirilmiş kopyasıdır. Dosya yolları ve iç adlandırmalar
çıkarıldı; anlam değiştirilmedi. Ek, koşudan önce ve sonuçlar görülmeden yazıldı: ek 12 Aralık 2026 17:10'da, koşu
günlüğü aynı gün 17:59'da kapandı (yerel saat, dosya zaman damgaları). Sonuçlar: README, "Z3 açık veri tekrarı";
dizi başına sayılar: `docs/sonuclar/z3_acik_dizi.csv`; veri ve lisans: `docs/veri_kaynagi_acik.md`.

## EK v9.15 — 12 Aralık 2026 (açık veri tekrarı; koşudan ÖNCE, sonuçlar görülmeden)

- **Amaç:** Z3 boy haritasının (`src/boy_haritasi.py`; kilitli testteki parametreler AYNEN: en az 8 nokta, y_alt
  yayılımı ≥ 0,1·H, iki tur ln 1,5 kırpmalı en küçük kareler, boy = max(h, w), 0,67 ≤ r ≤ 1,5 → p^0,7, r < 0,4 ya da
  r > 2,5 → p × 0,5; harita yalnız geçmiş karelerin p ≥ 0,5 insanlarından, nedensel) yayımlanabilir açık veride
  tekrarı. Yeni parametre yok, ayar yok.
- **Veri:** MOTChallenge sabit kamera dizileri, 5 sahne: MOT17-02, MOT17-04, MOT17-09 (MOT17 train, FRCNN klasörü
  `gt.txt`), MOT20-01 (MOT20 train), PETS09-S2L1 (MOT15 train). Görüntü: MOTChallenge `sequenceVideos/<dizi>-raw.mp4`
  (her biri < 25 MB, toplam 79 MB; SHA256 `docs/veri_kaynagi_acik.md`); etiket: resmî `gt.txt`. Lisans:
  CC BY-NC-SA 3.0. Video kare sayıları `seqinfo.ini` `seqLength` ile birebir aynı.
- **Sızıntı:** eğitim zinciri COCO → VisDrone → Okutama → NOMAD → karma; MOT/PETS bilinen eğitim listelerinde yok.
  karma5'in tam listesi ön kayıt yazılırken elde değildi → "bulunamadı, kesin değil". (Koşudan sonra yapılan
  denetim: karma5 listesinde, 48.834 satır, MOT/PETS/VIRAT karesi 0.) Jüri test setinin NOMAD dizileri kullanılmıyor.
- **Çözünürlük (açıkça):** eğitim 1280 px. Bakılan: MOT 960×540 (resmî videolar özgün 1920×1080'in yarısı,
  sıkıştırılmış; etiket ×0,5 ölçeklenir) — model girişinde tam kare ×1,33, 2×2 hücresi (yaklaşık 533 px) ×2,4
  büyütülür; PETS 768×576 — tam kare ×1,67, hücre ×3,0. Kartın gördüğü 3280 senaryosu DEĞİL. Etiket: "AÇIK VERİ
  TEKRARI (senaryo dışı çözünürlük) — kazanç kanıtı değil, yön tekrarı".
- **Kareler:** her round(fps/5). kare (MOT17 6, MOT20 5, PETS 1 → yaklaşık 5–7 fps); dizi başında bellek sıfır;
  örneklenen bütün kareler ölçülür.
- **Modeller:** BİRİNCİL karma5 son en iyi ağırlık (teslim; `karma5_K1_best_kopya.pt`, SHA256 `4bff5e64…`),
  İKİNCİL karma5 ara ağırlık (`karma5_K1_ara_best_11ara.pt`, SHA256 `992b8ea8…`). Kollar: 2×2 (taban, 5 çıkarım) ve
  Z3 (aynı tespitler). fp32, CPU.
- **Ölçüt:** tüm kişi AP50 (101 nokta, IoU 0,5); hedef MOT17/MOT20'de sınıf 1 ve conf 1, MOT15'te tüm kutular;
  sınıf 2/7/8/12 ve conf 0 kutularına eşleşen tespit yok sayılır. Fark Z3 − 2×2; dizi bootstrap (2000) %95 GA;
  dizi başına fark.
- **Başarı (önceden yazıldı):** birincil modelde fark > 0 ve GA alt ucu > 0 → "tekrarlandı"; fark > 0 ve ≥ 3/5
  dizide artı ama GA 0'ı içeriyor → "yön tekrarlandı, anlamlı değil"; aksi → "tekrarlanmadı". Tek koşu; sonuç olduğu
  gibi raporlanır.

## SHA256 özetleri (ön kayıtta yazılan)

İç ek metninin (EK v9.15) SHA256 özeti, bu kopya alınırken:
`fde1a10da77203e75d7f7b4b5ff22b07de21d5a1a850fc8ddd7c09184836b946`.

Ön kayıtlı koşunun betikleri iç dosyalardır (yerel yollar ve iç modüller içerir); depodaki
`src/analiz/z3_acik.py` aynı kuralların yolları argümana çevrilmiş, `src/boy_haritasi.py` ve `src/tespit.py`
kullanan yeniden üretim sürümüdür.

```
6c84c4272f0576d111f1d2452576f4884f85a833ed7e87be2519d38b47073e6f  koşu betiği (z3_acik.py, iç sürüm)
2f9308c3b90bf8a4e58fd160e3e5798014a54f88e42269bcc21c5b2c8a6202a1  AP/eşleşme modülü (iç)
86f82fa1c1cc955dc73e17d377ea47323d866ce82a99686cc9c618d5f2de6539  Z3 ve 2x2 birleştirme modülü (iç)
```

12 Aralık 2026'da, bu kopya alınırken üç dosyanın güncel SHA256'sı ön kayıttaki değerlerle aynıdır.

## Sonuç (koşudan sonra)

Birincil modelde fark +0,0276, GA [+0,0112, +0,0430], 5/5 dizide artı → ön kayıtlı ölçüte göre **"tekrarlandı"**
(senaryo dışı çözünürlükte yön tekrarı; kazanç kanıtı değil). Ayrıntı: README.
