# src/

| Dosya | İş |
|---|---|
| `tespit.py` | Ön işleme (oran korunarak yeniden boyutlandırma), ONNX Runtime oturumu (TIDL yapıtları varsa hızlandırıcı, yoksa CPU), kutu çözme. |
| `degerlendir.py` | `test-seti/` üzerinde mAP@0.5, FPS ve gecikme ölçer; `sonuc.json` yazar. `degerlendir.sh` bunu çağırır. |
| `canli.py` | Kamera → tespit → tarayıcıdan izlenen canlı görüntü (MJPEG, port 8080). Demo bu betikle çekilir. |

Bağımlılıklar: Python 3, NumPy, OpenCV, ONNX Runtime (kartta Edge AI paketiyle gelen sürüm).
