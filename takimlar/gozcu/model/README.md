# model/

- `model.onnx` — YOLO26n, 2 sınıf (0 tasit, 1 insan), giriş `images` 1×3×736×1280 (RGB, 0–1), opset 17.
  Çıkışlar: `kutu8, sinif8, kutu16, sinif16, kutu32, sinif32` (ham özellik haritaları; kutu çözme
  `src/tespit.py` içinde). Sınıf adları, adımlar ve giriş boyutu dosyanın üst verisinde yazılıdır.
- `yapitlar/` — yeni model x86-64 Linux bilgisayarda (`training/derle_tidl.py`) derlenince buraya konacak (şu an yok;
  TIDL derleyicisi kartta çalışmaz). Eski modelin derlemesi: `eski/yapitlar_gunduz/`.
  Eski derleme bilgisayarda yapılmıştır; kart üstünde çalıştırma kart gelince doğrulanacak. Klasör
  silinirse `degerlendir.sh` modeli CPU'da çalıştırır ve `sonuc.json`'a `hizlandirici_kullanildi: 0` yazar.

Dosyalar depo içindedir; `indir.txt` kullanılmıyor.

## Teslim modeli (2026-12-12'den beri): karma5

- `model.onnx`: karma5 son ağırlığı (`karma5_K1_best_kopya.pt`), YOLO26n, 2 sınıf. `training/disa_aktar.py --boyut 736 1280
  --opset 17 --uc ham6` ile dışa aktarıldı ve onnxslim ile sadeleştirildi. Giriş sabit 1×3×736×1280, 360 düğüm.
  Shape, Gather ve dinamik Slice düğümü yok; işleç dağılımı eski modelle aynı.
  PyTorch ↔ ONNX (ORT CPU) en büyük çıktı farkı: 3 gerçek 3280×1845 karede 0,0065–0,0178, rastgele girişte 0,0020.
  Çıktı büyüklüğü 250–420 olduğu için bağıl fark yaklaşık 3e-5'tir.
- Eğitim çözünürlüğü 1280 (giriş 1280×736). Kartta bakılan kare 3280×1845: tam kare ×0,39, 2×2 hücre ×0,70.
- Eğitim zinciri: COCO → VisDrone-DET (gündüz) → VisDrone + Okutama-Action (eski teslim modeli) → NOMAD ince ayarı →
  karma5. karma5 kümesi: Tulpar TRAIN (4K karelerin tamamı ve aynı karelerden kartın 2×2 geometrisiyle üretilen parçalar),
  ve NOMAD kareleri (sayı kaydı A kümesinde 504; DOĞRULANMADI). Tam liste ve oranlar depoda yok; başka kaynak
  bulunup bulunmadığı bu belgede doğrulanmadı.
- Lisanslar: Tulpar için takım beyanı (kullanım izni var). Kaynak adresi ve lisans metni birincil kaynaktan
  doğrulanmadı. NOMAD CC BY 4.0. VisDrone ve Okutama-Action yalnız akademik araştırma içindir. Ağırlıklar
  AGPL-3.0 (Ultralytics). Veri depoda paylaşılmıyor.

### TIDL yapıtları eski modele aittir

`eski/yapitlar_gunduz/` **eski model** `eski/gunduz1280_es_oku.onnx` için derlendi (edgeai-tidl-tools 11_00_06_00, 8 bit, 360/360 düğüm
C7x'te). Yeni `model.onnx` için kullanılamaz. Kartta TIDL ile çalıştırmadan önce yeni model derlenecek
(`training/derle_tidl.py`, komut `docs/kart_gunu.md` Adım 5). Derlenene kadar yeni modeli CPU'da çalıştırın:
`CIHAZ=cpu ./degerlendir.sh`.

### Sonuçlar (bilgisayar, float, CPU)

| Küme | Kip | karma5 (teslim) | gunduz1280_es_oku (eski) |
|---|---|---:|---:|
| Depo test seti (NOMAD 1920×1080, 100 kare, `degerlendir.sh`) | tam kare | 0,368 | 0,130 |
| Depo test seti | tam kare + 2×2 | **0,462** | 0,247 |
| NOMAD kilitli test (100 görüntü, 3280 genişlik) | tam kare + 2×2 | 0,453 (karma5 − eski: +0,155, %95 GA [+0,068, +0,248]) | 0,298 |
| NOMAD kilitli test | tam kare | 0,375 | — |

Uyarı: iki küme de drone görüntüsüdür ve hedef senaryo (yüksekte sabit kamera) dışındadır. Bu sayılar senaryodaki
başarımı göstermez. 1920 genişlikli kümede 2×2 parçalar büyütülür. Denetlendi (12 Aralık): test setinin 25 NOMAD dizisinin (actor001_a30 … actor097_a30) hiçbiri karma5 eğitim
listesinde yok; eğitimdeki NOMAD dizileri farklı oyunculardan.

## Eski model

`eski/gunduz1280_es_oku.onnx`: önceki teslim modeli (VisDrone-DET + Okutama-Action, eğitim 1280). `eski/yapitlar_gunduz/` bu dosyanın
derlemesidir. Sadeleştirilmiş, aynı biçimde.
