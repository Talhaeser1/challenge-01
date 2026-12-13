# test-seti/

Biçim: nesne tespiti ([Test Seti Biçimleri](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/test-set-formats)).

```
test-seti/
├── siniflar.txt        tasit, insan (0'dan başlar)
├── goruntuler/         100 kare, 1920x1080 JPEG
├── etiketler/          aynı adla .txt (sinif x_merkez y_merkez genislik yukseklik; 0–1 arası)
└── kaynak.csv          her karenin özgün dosya adı, Drive kimliği, irtifası, kutu sayısı, görünürlük
```

## Kaynak ve lisans

Kareler **NOMAD** veri setinden alındı (yüksekten arama-kurtarma, insansız hava aracı görüntüsü):
A. M. Russell Bernal, W. Scheirer, J. Cleland-Huang, "NOMAD: A Natural, Occluded, Multi-Scale
Aerial Dataset, for Emergency Response Scenarios", WACV 2024, s. 8584–8595.
Kaynak: https://github.com/ArtRuss/NOMAD — lisans: **CC BY 4.0**
(https://creativecommons.org/licenses/by/4.0/). Değişiklikler: görüntüler 5472x3078'den 1920x1080'e küçültüldü; COCO
kutuları YOLO biçimine çevrildi; NOMAD'ın tek sınıfı (kişi) bizim `insan` (1) sınıfımıza eşlendi.

## Nasıl seçildi

- 25 farklı kişi (NOMAD aktör listesinde her 4. aktör, Actor001'den başlayarak), kişi başına 4 kare,
  toplam 100 kare, 103 insan kutusu.
- İrtifa: 30 m (28 kare), 50 m (48 kare), 70 m (24 kare).
- Kişiler yürürken, otururken, yatarken ve kısmen gizlenmiş hâlde; görünürlük %10–%100.
- Bu 25 kişinin hiçbir karesi eğitimde ve model seçiminde **kullanılmaz** (bölme: kişi bazında). Teslim modeli karma5'in eğitiminde de NOMAD kareleri var; 12 Aralık'ta karma5 eğitim listesi tarandı: bu 25 dizinin (actor001_a30 … actor097_a30) hiçbiri listede yok, eğitimdeki NOMAD dizileri başka oyunculara ait.
- Kişiler veri setinin gönüllü aktörleridir.

## Sınırlama

Set yalnız `insan` sınıfı içerir; `tasit` için AP bu sette ölçülmez (etiket sayısı 0).
Taşıt AP'si bu sette ölçülemez (doğrulama listesindeki taşıt AP50'si: `model/README.md`); `degerlendir.sh` etiketi olmayan sınıf için `ap50_tasit` alanını
`sonuc.json`'a yazmaz (yalnız `etiket_sayisi_tasit: 0`).

**Senaryo dışı.** Bu set drone görüntüsüdür (30–70 m irtifa) ve 1920×1080'e küçültülmüştür. Hedef senaryomuz ise
yüksekte duran sabit kamera ve 3280×1845 karedir. Set yalnız genellemeyi gösterir. Ana iddia (sabit kamerada uzak küçük
insan, 2×2 ve Z14) bu setle **doğrulanmaz**. 1920×1080'de 2×2 parçalar 1,2 kat büyütülür, yani yeni piksel bilgisi
gelmez. Z3 ölçümünde kullandığımız kendi sabit kamera çekimlerimizdeki yoldan geçenlerden rıza alınmadı; bu yüzden
videolar ve kareler yayımlanmadı, depoda yok ve üçüncü kişilerle paylaşılmadı. Depoda yalnız toplu sayısal sonuçlar var.
Ayrıntı: `docs/kisisel_veri.md`.
