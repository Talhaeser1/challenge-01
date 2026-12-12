# Test seti planı

> **Eski plan (12 Aralık 2026 notu).** Teslimde Seçenek B kullanıldı: NOMAD'dan 100 kare (`test-seti/README.md`).
> Aşağıdaki "0,66 mAP" eski modelin doğrulama sayısıdır; güncel sonuçlar README'dedir. Belge geçmiş kaydı olarak duruyor.

## Neden hazır veri konmuyor

Eğitimde kullandığımız VisDrone ve Okutama kareleri ile TEKNOFEST oturum kareleri depoya konmaz:
şablon "Eğitimde kullandığınız veriyi buraya koymayın" der, ayrıca bu verilerin yeniden dağıtım
izinleri doğrulanmadı ve depo MIT lisanslıdır.

## Seçenek A (önerilen): kendi çekimimiz

- Ne: yüksek bir noktadan (bina 3.–6. kat penceresi, üst geçit, tepe) aşağı doğru eğik bakışla sokak,
  otopark ya da kavşak. Drone şart değil; telefon ya da demoda kullanılacak kamerayla çekilir.
- Kaç kare: 80–120. Videodan en az 2 saniye arayla kare alınır (birbirinin kopyası kareler olmasın),
  en az 3 farklı yer / saat. En az 10 karede hiç nesne olmasın (boş etiket dosyası).
- Çözünürlük: en az 1920×1080; kareler küçültülmeden saklanır (JPEG, kalite 90).
- Etiket: `tasit` ve `insan` kutuları YOLO biçiminde. Önce model taslak etiket üretir, sonra HER kare
  elle düzeltilir (taslağı düzeltmeden bırakmak modelin lehine yanlı sonuç verir).
- Kişisel veri: yüz ve plaka seçilemeyecek uzaklıktan çekilir; yakın düşen yüz/plaka bulanıklaştırılır.
  18 yaş altı olduğu anlaşılan kişilerin bulunduğu kareler alınmaz (şartname md. 8).
- Dosya adları: `kare_0001.jpg` … (küçük harf, rakam, alt çizgi). Toplam boyut 50 MB altında tutulur.
- Avantaj yaratmadığının gösterimi: kareler model eğitildikten SONRA çekilir; çekim tarihi README'ye
  yazılır; demo videosunda model test setinde hiç olmayan canlı görüntüde çalışırken gösterilir.

## Seçenek B (yedek): açık lisanslı hazır veri

Kendi çekim yapılamazsa, yeniden dağıtıma izin veren veri setlerinden kare seçilir ve README'de
kaynak + lisans + atıf yazılır. Adaylar (lisansları karelerden önce kaynak sayfasından yeniden
doğrulanmalı):

| Veri seti | Adres | Lisans (proje notlarındaki kayıt) | Not |
|---|---|---|---|
| KIOS Small Object Aerial Person | zenodo.org/records/7740081 | CC BY 4.0 | Yalnız insan |
| NOMAD | github.com/ArtRuss/NOMAD | CC BY 4.0 | İnsan, YOLO biçimi |
| SeaDronesSee | seadronessee.cs.uni-tuebingen.de | CC0 | Deniz ortamı; konumuzdan uzak |

Bu setlerde taşıt etiketi yok ya da az; taşıt sınıfı için kareler elle etiketlenmelidir.

## Dürüstlük notu

Kendi çekimimizde sayılar, eğitim verisine benzeyen doğrulama kümesindeki 0,66 mAP'ten düşük
çıkabilir. Sonuç ne çıkarsa README'ye o yazılır.
