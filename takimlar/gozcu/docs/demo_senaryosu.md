# Demo videosu senaryosu

Şartlar (şartname md. 5, s.6): 30–90 saniye, kesintisiz ve kurgusuz tek çekim; kart, düzenek ve canlı
çalışma görünür; gerçek ortam, gerçek zaman; YouTube'da liste dışı ya da herkese açık. Anlatım ya da
altyazı eklenebilir. Video ayrıca "model eğitimi sırasında test verisi olarak sunulan içeriğin modelin başarımında bir
avantaj yaratmadığını" göstermelidir (s.6, Teslim Edilecekler). Hedef süre: 82 saniye.

## Düzenek

- Kart + karta bağlı kamera, pencere kenarında; kamera sokağa / otoparka bakar (yüksekten bakış).
- Yanında dizüstü bilgisayar: tarayıcıda `http://<kart-adresi>:8080` (kartın canlı yayını) ve bir
  terminal (karta SSH).
- Çekim tek elde telefonla, hiç durdurmadan yapılır.

## Akış

| Saniye | Görüntü | Söylenen / altyazı |
|---|---|---|
| 0–10 | Kart yakından: üzerindeki yazı, kamera kablosu, güç. | "T3 Gemstone O1, kamera doğrudan karta bağlı. Çıkarımın tamamı kartta." |
| 10–20 | Terminal: `python3 src/canli_3280.py --kaynak imx219-ham --kip 2x2 --port 8080` başlatılır (`--port` verilmezse canlı yayın kapalıdır); çalışma yeri satırı ("HIZLANDIRICI" ya da "CPU") ve sağlayıcı listesi görünür. | Ekranda ne yazıyorsa o söylenir. Teslim modeli henüz TIDL için derlenmedi; derlenmeden "hızlandırıcıda" denmez. |
| 20–50 | Telefon, yüksek noktadan görünen, yoldan geçenlerin olmadığı kontrollü alan (izinli avlu ya da otopark) ile ekrandaki kutulu görüntüyü aynı karede gösterir; geçen araçlar ve sahnede yürüyen, duran, oturan **yazılı rızası alınmış yetişkin takım üyeleri** kutulanır; ekrandaki kare/sn sayısı okunur. | "Görüntü canlı; şu an sahnedeki araçlar ve takım arkadaşlarımız." |
| 50–62 | Kameranın önüne el sallanır; ekrandaki görüntü aynı anda değişir. Kamera çevrilmez (varsayılan `--kip 2x2`; `--kip 2x2+z3` kullanılırsa sahneden öğrenilen boy haritası kamera oynayınca geçersiz olur ve betik yeniden başlatılmalıdır). | "Kayıt değil, canlı görüntü; bu sahne test setinde de eğitimde de yok." |
| 62–70 | `ip route` ile varsayılan ağ geçidi (internet) olmadığı gösterilir; kart ile dizüstü arasındaki yerel bağlantı kesilmez, yoksa tarayıcıdaki canlı yayın da kesilir; tespit sürer. | "İnternet yok, kart kendi başına çalışıyor." |
| 70–82 | **Test verisinin avantaj sağlamadığının gösterimi (s.6).** (1) Kamera hâlâ canlı sahneye bakarken, çekimi yapan kişi bir takım üyesine sahnede önceden konuşulmamış bir yer söyler (ör. "arabanın arkasına geç, otur"); kişi oraya gider ve ekranda kutulanması görülür. (2) Terminalde README'nin "Sızıntı denetimi" satırı gösterilir. | "Bu sahne ve bu konum eğitim verisinde de test setinde de yok; yer çekim sırasında seçildi. Jüri test setindeki 25 NOMAD kişisinin hiçbiri eğitim listesinde yok (README → Model → Sızıntı denetimi)." |

## Dikkat

- Kişisel veri: kadrodaki kişiler yalnız yazılı rızası alınmış yetişkin takım üyeleridir; çekim kontrollü alanda yapılır; yoldan geçenleri hedefleyen çekim yapılmaz. Yüz ve plaka seçilemeyecek uzaklıkta kalmalı; gerekirse kamera daha yukarıdan baksın.
  Çekimde yakın plandan kişi görünürse o çekim kullanılmaz (kurgu yasak olduğu için bulanıklaştırma
  yapılamaz, yeniden çekilir).
- Yedek sahne (alan uygun değilse ya da hava karanlıksa): kamera, üzerinde oyuncak arabalar ve
  figürler bulunan bir masaya yukarıdan bakar. Bu durumda başarı düşebilir; önceden denenmeli.
- Hızlandırıcı çalışmıyorsa videoda "CPU" yazısı görünür; bunu gizlemeyin, README'ye de aynısını yazın.
- En az 3 deneme çekilir, en temizi yüklenir.
- 70–82 saniyedeki gösterim yalnız şunu kanıtlar: canlı ve önceden görülmemiş bir sahnede çalışma ve depodaki sızıntı
  denetiminin sonucu. Eğitim listesi depoda olmadığı için denetim videoda yeniden koşulamaz; README'deki sonuç gösterilir.
