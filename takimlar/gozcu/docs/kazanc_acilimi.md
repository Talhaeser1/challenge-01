# 2x2 kazancının açılımı

Teslim `model.onnx` (CPU fp32) kullanıldı. Aşağıdaki tüm NOMAD sonuçlarında model eğitimi 1280 px (uzun kenar), bakılan kare 1920x1080, tam kare ölçeği ×0,667 ve 2x2 parça ölçeği ×1,200. TAM tam kareyi, PARCA yalnız parçaları, BIRLESIK her ikisini kullanır. YA yanlış alarmdır.

## Jüri NOMAD

100 kare, 25 aktör, 103 etiketli insan. Eğitim 1280 px, bakılan 1920x1080 (tam ×0,667, parça ×1,200). Boy dilimleri özgün karedeki insan yüksekliğine göre verildi.

| Kol | AP50 | Duyarlılık @0,250 | YA/kare @0,250 | ≤16 px | 17–32 px | >32 px |
|---|---:|---:|---:|---:|---:|---:|
| TAM | 0,368 | 0,350 | 0,220 | 1/41 | 19/43 | 16/19 |
| PARCA | 0,457 | 0,447 | 0,350 | 3/41 | 27/43 | 16/19 |
| BIRLESIK | 0,462 | 0,456 | 0,540 | 3/41 | 28/43 | 16/19 |

TAM ve BIRLESIK eşleşmeleri (puan eşiği 0,250, IoU 0,500). Eğitim 1280 px, bakılan 1920x1080 (tam ×0,667, parça ×1,200).

| Eşleşme | ≤16 px | 17–32 px | >32 px | Toplam |
|---|---:|---:|---:|---:|
| İkisi de buldu | 1 | 19 | 16 | 36 |
| Yalnız BIRLESIK buldu | 2 | 9 | 0 | 11 |
| Yalnız TAM buldu | 0 | 0 | 0 | 0 |
| İkisi de kaçırdı | 38 | 15 | 3 | 56 |

BIRLESIK − TAM AP50 farkı **+0,094**. Eşli kare bootstrap GA95 [+0,047, +0,145], aktör-kümeli bootstrap GA95 [+0,037, +0,156] (eğitim 1280 px, bakılan 1920x1080, tam ×0,667, parça ×1,200).

Yeni bulunan 11 insanın 9'u 17–32 px diliminde. ≤16 px dilimindeki 41 insanın 38'i iki kolda da kaçıyor. YA/kare 0,220'den 0,540'a çıkıyor (eğitim 1280 px, bakılan 1920x1080, tam ×0,667, parça ×1,200).

## NOMAD görülmemiş kareler

Eğitimde olmayan dizilerden 99 kare, 11 aktör ve 99 etiketli insan. **Bağımsız değil:** bu 99 karenin 86'sı karma5'in en iyi turunun seçildiği doğrulama listesindedir (yalnız 13'ü iki listenin de dışında); bu yüzden aşağıdaki +0,033 bağımsız bir tekrar sayılmaz. Eğitim 1280 px, bakılan 1920x1080 (tam ×0,667, parça ×1,200). Boy dilimleri özgün px cinsinden.

| Kol | AP50 | Duyarlılık @0,250 | YA/kare @0,250 | ≤16 px | 17–32 px | >32 px |
|---|---:|---:|---:|---:|---:|---:|
| TAM | 0,346 | 0,263 | 0,051 | 5/40 | 9/38 | 12/21 |
| PARCA | 0,372 | 0,323 | 0,141 | 5/40 | 14/38 | 13/21 |
| BIRLESIK | 0,380 | 0,354 | 0,182 | 6/40 | 15/38 | 14/21 |

BIRLESIK − TAM AP50 farkı **+0,033**. Eşli kare bootstrap GA95 [−0,021, +0,086], aktör-kümeli bootstrap GA95 [−0,028, +0,096]. İki aralık da sıfırı kapsıyor (eğitim 1280 px, bakılan 1920x1080, tam ×0,667, parça ×1,200).

## Jüri setinin kullanımı

2x2 parametreleri bu karelerde ayarlanmadı. Bu hatta jüri setine toplam 3 kez bakıldı (eğitim 1280 px, bakılan 1920x1080, tam ×0,667, parça ×1,200).

| Jüri bakışı | Sonuç · eğitim 1280 px · 1920x1080, tam ×0,667, parça ×1,200 |
|---|---|
| `wbf_kay` (EK v9.18a) | AP50 farkı −0,010 |
| Çevirme TTA, `cev_tum` (EK v9.18b) | AP50 farkı −0,011 |
| Bu açılım | Önceden raporlanan TAM 0,368 ve BIRLESIK 0,462 AP50 sonuçlarının dökümü. Yeni aday sınanmadı. |

## Denedik, tutmadı

Bütçeli parça seçicide (EK v9.22) bütçe çıkarım sayısıyla simüle edildi. Gerçek süre ölçülmedi ve jüri koşusu yapılmadı.

| %50 bütçede AP50 | Eğitim 1280 px · 1920x1080, tam ×0,667, parça ×1,200 |
|---|---|
| Jüri dışı ayar seti | En iyi `P_dusuk_top` ve eşit puanlı `P_dusuk_say` 0,607. Dosya sırası 0,603. Ham değerlerden hesaplanan +0,005 artış +0,010 kabul eşiğinin altında. |
| Görülmemiş 99 kare | Dosya sırası 0,364 ile en iyi. |
| Ayar setinde dosya sırası − rastgele ortalaması | +0,017. Dosya sırasının şanslı denk gelmesiyle açıklanabilir. |

Ayar setinde her bütçede en iyi parça düzeyi seçici, en iyi kare düzeyi seçiciyi geçti.

- **Güven kalibrasyonu (EK v9.24a)** — Aktör bazlı 5 katlı çapraz doğrulamada AP50 farkı (kalibre − 2×2, %95 GA) NOMAD jüri dışı 603 karede −0,058 [−0,081, −0,032], görülmemiş 99 karede −0,043 [−0,085, +0,004] (eğitim 1280 px, NOMAD 1920×1080 px, tam ×0,667, parça ×1,200). Jüri koşusu yapılmadı.
- **P3 bire-çok baş (EK v9.25a)** — HYB_ekle − BASE AP50 farkı (%95 GA) NOMAD jüri dışı 603 karede −0,002 [−0,010, +0,005], görülmemiş 99 karede +0,008 [−0,003, +0,024] (eğitim 1280 px, NOMAD 1920×1080 px, tam ×0,667, parça ×1,200). 603 karede ≤16 px insanlarda duyarlılık 0,016 artarken YA/kare de 0,184 arttı. Jüri koşusu yapılmadı.

## Yalnız parça kipi (tam kare yok, 4 çıkarım)

İnsan sınıfı (eğitim 1280 px, NOMAD 1920×1080 px, tam ×0,667, parça ×1,200). PARCA yalnızca dört parçayı işler. BIRLESIK bunlara tam kareyi ekler (5 çıkarım).

| Veri | Kol | AP50 | Duyarlılık @0,250 | YA/kare @0,250 | ΔAP50 (PARCA − BIRLESIK) |
|---|---|---:|---:|---:|---:|
| NOMAD jüri dışı 603 | PARCA | 0,592 | 0,583 | 0,224 | −0,019 |
| NOMAD jüri dışı 603 | BIRLESIK | 0,611 | 0,620 | 0,333 | — |
| Görülmemiş 99 | PARCA | 0,372 | 0,323 | 0,141 | −0,008 |
| Görülmemiş 99 | BIRLESIK | 0,380 | 0,354 | 0,182 | — |
| Jüri 100 | PARCA | 0,457 | 0,447 | 0,350 | −0,005 |
| Jüri 100 | BIRLESIK | 0,462 | 0,456 | 0,540 | — |

AP50 farkları, kaynak tabloların dört ondalıklı değerlerinden yuvarlama öncesinde hesaplandı. Bu farklar için güven aralığı hesaplanmadı.
