# training/

Eğitim sonrası dönüştürme ve derleme betikleri.

| Dosya | Nerede çalışır | Ne yapar |
|---|---|---|
| `egit_yolo26n.py` | Bilgisayar (Ultralytics, NVIDIA GPU) | YOLO26n eğitim aşamaları 1–4 (4 = karma5, teslim modeli); ayarlar dosyanın başında, ağırlık dosyalarındaki eğitim kaydıyla aynı. |
| `esdegerlik.py` | Bilgisayar (PyTorch + Ultralytics + onnxruntime) | `.pt` ile dışa aktarılmış ONNX'in çıktılarını karşılaştırır (rastgele giriş + istenen kareler); SPPF 5×5 → iki 3×3 dönüşümünün farkını da yazar. |
| `yolox/` | Bilgisayar (YOLOX 0.3.0, Apache-2.0) | Lisans yedeği YOLOX-nano: `yolo2coco.py` YOLO listesini COCO JSON'a çevirir, `yolox_exp_gozcu.py` deney tanımı (ReLU, 736×1280, erken durdurma). |
| `disa_aktar.py` | Bilgisayar (PyTorch + Ultralytics) | Eğitilmiş `.pt` ağırlığını ONNX'e çevirir. `--uc ham6`: kutu çözme modelin dışında bırakılır, model 6 ham özellik haritası verir. SPPF içindeki 5×5 havuz, eşdeğeri olan iki 3×3 havuzla değiştirilir. |
| `derle_tidl.py` | x86-64 Linux, Ubuntu 22.04, Python 3.10 | ONNX'i edgeai-tidl-tools 11_00_06_00 ile 8 bit nicemleyip `model/yapitlar/` klasörünü üretir. |
| `yolo26n_dikkatsiz.yaml` | — | Yedek mimari: YOLO26n'in dikkat katmanları evrişimle değiştirilmiş hali (hızlandırıcıya tümüyle sığması için). |

## Adımlar

```bash
# 1) ONNX (bilgisayarda) ve PyTorch-ONNX eşdeğerlik denetimi
python training/disa_aktar.py --agirlik AGIRLIK.pt --cikti model --boyut 736 1280 --opset 17 --uc ham6
python training/esdegerlik.py --agirlik AGIRLIK.pt --onnx model/model.onnx --goruntu test-seti/goruntuler/actor001_a30_f0001.jpg

# 2) TIDL derlemesi (x86 Linux; bir kez kurulum)
git clone -b 11_00_06_00 --depth 1 https://github.com/TexasInstruments/edgeai-tidl-tools.git
cd edgeai-tidl-tools && export SOC=am67a && source ./setup.sh && cd ..
python3 training/derle_tidl.py --model model/model.onnx --kalibrasyon KALIBRASYON_KLASORU --cikti model/yapitlar
```

Kalibrasyon görüntüleri eğitim kümesinden alınır; `test-seti/` görüntüleri kalibrasyonda kullanılmaz.

Derleme sürümü neden 11_00_06_00: kartta C7x ürün yazılımı 11_00_00_00 olduğu için yarışma forumunda
yetkililer bu etiketi ve `advanced_options:c7x_firmware_version = 11_00_00_00` seçeneğini önerdi
(betikte varsayılan).

Dikkat katmanları hızlandırıcıda çalışmazsa: `--yasakli MatMul,Softmax` ile bu işleçler CPU'ya
bırakılarak derlenebilir; hız yetmezse `yolo26n_dikkatsiz.yaml` ile yeniden ince ayar yapılır.
