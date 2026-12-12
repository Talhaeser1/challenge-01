# Demo videosu senaryosu

Şartlar (şartname md. 5): 30–90 saniye, kesintisiz ve kurgusuz tek çekim; kart, düzenek ve canlı
çalışma görünür; gerçek ortam, gerçek zaman; YouTube'da liste dışı ya da herkese açık. Anlatım ya da
altyazı eklenebilir. Hedef süre: 70 saniye.

## Düzenek

- Kart + karta bağlı kamera, pencere kenarında; kamera sokağa / otoparka bakar (yüksekten bakış).
- Yanında dizüstü bilgisayar: tarayıcıda `http://<kart-adresi>:8080` (kartın canlı yayını) ve bir
  terminal (karta SSH).
- Çekim tek elde telefonla, hiç durdurmadan yapılır.

## Akış

| Saniye | Görüntü | Söylenen / altyazı |
|---|---|---|
| 0–10 | Kart yakından: üzerindeki yazı, kamera kablosu, güç. | "T3 Gemstone O1, kamera doğrudan karta bağlı. Çıkarımın tamamı kartta." |
| 10–20 | Terminal: `src/canli_3280.py --kip 2x2` başlatılır; çalışma yeri satırı ("HIZLANDIRICI" ya da "CPU") ve sağlayıcı listesi görünür. | Ekranda ne yazıyorsa o söylenir. Teslim modeli henüz TIDL için derlenmedi; derlenmeden "hızlandırıcıda" denmez. |
| 20–50 | Telefon, yüksek noktadan görünen, yoldan geçenlerin olmadığı kontrollü alan (izinli avlu ya da otopark) ile ekrandaki kutulu görüntüyü aynı karede gösterir; geçen araçlar ve sahnede yürüyen, duran, oturan **yazılı rızası alınmış yetişkin takım üyeleri** kutulanır; ekrandaki kare/sn sayısı okunur. | "Görüntü canlı; şu an sahnedeki araçlar ve takım arkadaşlarımız." |
| 50–62 | Kameranın önüne el sallanır; ekrandaki görüntü aynı anda değişir. Kamera çevrilmez (varsayılan `--kip 2x2`; `--kip 2x2+z3` kullanılırsa sahneden öğrenilen boy haritası kamera oynayınca geçersiz olur ve betik yeniden başlatılmalıdır). | "Kayıt değil, canlı görüntü; bu sahne test setinde de eğitimde de yok." |
| 62–70 | Ağ kablosu çekilir ya da `ip route` ile internet olmadığı gösterilir; tespit sürer. | "İnternet yok, kart kendi başına çalışıyor." |

## Dikkat

- Kişisel veri: kadrodaki kişiler yalnız yazılı rızası alınmış yetişkin takım üyeleridir; çekim kontrollü alanda yapılır; yoldan geçenleri hedefleyen çekim yapılmaz. Yüz ve plaka seçilemeyecek uzaklıkta kalmalı; gerekirse kamera daha yukarıdan baksın.
  Çekimde yakın plandan kişi görünürse o çekim kullanılmaz (kurgu yasak olduğu için bulanıklaştırma
  yapılamaz, yeniden çekilir).
- Yedek sahne (alan uygun değilse ya da hava karanlıksa): kamera, üzerinde oyuncak arabalar ve
  figürler bulunan bir masaya yukarıdan bakar. Bu durumda başarı düşebilir; önceden denenmeli.
- Hızlandırıcı çalışmıyorsa videoda "CPU" yazısı görünür; bunu gizlemeyin, README'ye de aynısını yazın.
- En az 3 deneme çekilir, en temizi yüklenir.
