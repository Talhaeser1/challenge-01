# src/

| Dosya | İş |
|---|---|
| `tespit.py` | Ön işleme (oran korunarak yeniden boyutlandırma), ONNX Runtime oturumu (TIDL yapıtları varsa hızlandırıcı, yoksa CPU; 2x2 kipinde iki C7x oturumu), kutu çözme, kipler (tam / 2x2 / 2x2+z3 / z14). Deneme: `python3 src/tespit.py --cihaz cpu RESIM.jpg`. |
| `degerlendir.py` | `test-seti/` üzerinde mAP@0.5, FPS ve gecikme ölçer; `sonuc.json` yazar. `degerlendir.sh` bunu çağırır. |
| `canli_3280.py` | **Kart betiği.** IMX219'u 3280x2464'e kurar, kareyi 16:9 (3280x1845) kırpar, `--kip tam\|2x2\|2x2+z3\|z14` (varsayılan 2x2) ile tespit eder. MJPEG yayını (`--port`), mp4 kaydı ve p50/p95 süre özeti verir. 2x2'de tam kare + 4 hücre = 5 çıkarım yapar. CSI kamera yolu kartta denenmedi (uzak kartlara kamera takılamıyor); kartta ölçülen yol `tespit.py` + `degerlendir.py`'dir. |
| `kamera_dogrula.py` | Kamera modlarını (media-ctl ile sensör + CSI köprüsü + ticsi2rx) kurar ve denetler: tam alan mı kırpım mı, fps. |
| `demo_kaydet.py` | `canli_3280.py` çıktısını 30–90 sn mp4 olarak yazar (yedek kayıt). |
| `boy_haritasi.py` | Z3 boy haritası (yalnız numpy): sabit kamerada sahneden insan boyunu öğrenip insan puanını düzeltir. `tespit.py` ve `canli_3280.py` `--kip 2x2+z3` ile kullanır; ardışık kare ister. |
| `sahne_secici.py` | Z14 sahne seçici (yalnız numpy). `tespit.py` ve `canli_3280.py` `--kip z14` ile kullanır. |
| `canli.py` | USB kamera / genel kaynak → tespit → MJPEG (port 8080). `--kip` varsayılanı 2x2 (`tespit.py` yolu: 4 çıkarım; `GOZCU_TAM_KARE=1` ile 5). |

Bağımlılıklar: Python 3, NumPy, OpenCV, ONNX Runtime (kartta Edge AI paketiyle gelen sürüm).
