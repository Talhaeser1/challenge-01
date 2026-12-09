# model/

- `model.onnx` — YOLO26n, 2 sınıf (0 tasit, 1 insan), giriş `images` 1×3×736×1280 (RGB, 0–1), opset 17.
  Çıkışlar: `kutu8, sinif8, kutu16, sinif16, kutu32, sinif32` (ham özellik haritaları; kutu çözme
  `src/tespit.py` içinde). Sınıf adları, adımlar ve giriş boyutu dosyanın üst verisinde yazılıdır.
- `yapitlar/` — edgeai-tidl-tools 11_00_06_00 ile derlenmiş TIDL dosyaları (8 bit; 360/360 düğüm C7x'te).
  Derleme bilgisayarda yapılmıştır; kart üstünde çalıştırma kart gelince doğrulanacak. Klasör
  silinirse `degerlendir.sh` modeli CPU'da çalıştırır ve `sonuc.json`'a `hizlandirici_kullanildi: 0` yazar.

Dosyalar depo içindedir; `indir.txt` kullanılmıyor.
