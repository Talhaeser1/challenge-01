# model/

- `model.onnx` — YOLO26n, 2 sınıf (0 tasit, 1 insan), giriş `images` 1×3×736×1280 (RGB, 0–1), opset 17.
  Çıkışlar: `kutu8, sinif8, kutu16, sinif16, kutu32, sinif32` (ham özellik haritaları; kutu çözme
  `src/tespit.py` içinde). Sınıf adları, adımlar ve giriş boyutu dosyanın üst verisinde yazılıdır.
- `yapitlar/` — edgeai-tidl-tools 11_00_06_00 ile derlenmiş TIDL dosyaları (8 bit; 360/360 düğüm C7x'te).
  Derleme bilgisayarda yapılmıştır; kart üstünde çalıştırma kart gelince doğrulanacak. Klasör
  silinirse `degerlendir.sh` modeli CPU'da çalıştırır ve `sonuc.json`'a `hizlandirici_kullanildi: 0` yazar.

Dosyalar depo içindedir; `indir.txt` kullanılmıyor.

## Teslim modeli ve eğitim verisi

- Teslim modeli: `gunduz1280_es_oku`. YOLO26n, VisDrone-DET (gündüz) + Okutama-Action ile ince ayarlandı.
  Eğitim çözünürlüğü 1280 (giriş 1280×736). Ağırlık lisansı AGPL-3.0 (Ultralytics). Veri lisansları ana README'de.
- `model.onnx` sadeleştirilmiş, sabit şekillidir (1×3×736×1280; Shape düğümü 0, dinamik Slice 0, 360 düğüm).
  `yapitlar/` bu dosyanın derlemesidir. Yeniden dışa aktarılan sadeleştirilmiş sürümle ONNX Runtime CPU çıktı farkı
  0,0 ölçüldü; dosya bu yüzden değiştirilmedi.

## Teslim edilmeyen aday: karma5 (iç deney)

karma5, Tulpar verisini de içeren karma bir eğitim kümesiyle ince ayarlandı (eğitim çözünürlüğü 1280).
Tulpar'ın kaynağı ve lisansı birincil kaynaktan doğrulanamadığı için teslim edilmedi. Karşılaştırma için tek ölçüm:
NOMAD, kişi bazında ayrılmış kilitli test kümesi, 100 görüntü, 3280 genişlik, bilgisayarda float.

| Model | İnsan AP@0.5, tam kare + 2×2 | İnsan AP@0.5, tam kare |
|---|---:|---:|
| gunduz1280_es_oku (teslim) | 0,298 | — |
| karma5 (teslim edilmedi) | 0,453 (fark +0,155, %95 GA [+0,068, +0,248]) | 0,375 |

Uyarı: bu küme drone görüntüsüdür ve hedef senaryo (yüksekte sabit kamera) dışındadır. Sonuç senaryodaki başarımı
göstermez.
