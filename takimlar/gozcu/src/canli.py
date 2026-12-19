"""Kameradan canlı tespit: kareyi alır, kartta işler, kutuları çizer ve tarayıcıya yayınlar.

Kart ekransız (Minimal imaj) çalıştığı için görüntü, kartın kendi içindeki küçük bir web
sunucusundan MJPEG olarak verilir; aynı ağdaki bir bilgisayarın tarayıcısında
http://<kart-adresi>:8080/ açılır. Çıkarımın tamamı kartta yapılır; tarayıcı yalnız sonucu gösterir.

Kullanım (kartta, root olarak ve Edge AI ortamı yüklüyken):
  sudo su
  source /opt/t3-edgeai-env
  python3 src/canli.py --kamera /dev/video-usb-cam0 --model model/model.onnx --yapitlar model/yapitlar

Bu betik USB kamera / genel kaynak içindir. Kartın CSI kamerası (IMX219, 3280x2464) için src/canli_3280.py kullanılır.
Varsayılan kip 2x2'dir (src/tespit.py yolu: 4 çıkarım; GOZCU_TAM_KARE=1 ile tam kare de eklenir, 5 çıkarım). 1280x720 gibi küçük karelerde 2x2 parçalar büyütülür; yeni piksel bilgisi gelmez.

Bilgisayarda deneme (CPU):
  python src/canli.py --kamera 0 --model model/model.onnx --cihaz cpu
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tespit import Tespitci, cv2  # noqa: E402

RENK = {0: (0, 200, 255), 1: (80, 255, 80)}  # taşıt: turuncu, insan: yeşil (BGR)


class Durum:
    kilit = threading.Lock()
    jpeg = b""
    dur = False


def ciz(kare, kutular, puanlar, siniflar, adlar, bilgi):
    for (x1, y1, x2, y2), p, s in zip(kutular.astype(int), puanlar, siniflar):
        renk = RENK.get(int(s), (255, 255, 255))
        cv2.rectangle(kare, (x1, y1), (x2, y2), renk, 2)
        cv2.putText(kare, f"{adlar[int(s)]} {p:.2f}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, renk, 1)
    cv2.rectangle(kare, (0, 0), (kare.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(kare, bilgi, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return kare


def dongu(s):
    tespitci = Tespitci(s.model, s.yapitlar if s.yapitlar and Path(s.yapitlar).is_dir() else None, s.cihaz,
                        parca=s.parca, kip=s.kip)
    kaynak = int(s.kamera) if s.kamera.isdigit() else s.kamera
    kamera = cv2.VideoCapture(kaynak)
    if s.genislik:
        kamera.set(cv2.CAP_PROP_FRAME_WIDTH, s.genislik)
        kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, s.yukseklik)
    if not kamera.isOpened():
        raise SystemExit(f"kamera açılamadı: {s.kamera}")
    yer = "HIZLANDIRICI (TIDL)" if tespitci.hizlandirici else "CPU"
    fps, son = 0.0, time.perf_counter()
    while not Durum.dur:
        tamam, kare = kamera.read()
        if not tamam:
            time.sleep(0.01)
            continue
        kutular, puanlar, siniflar, sure = tespitci.tespit(kare, esik=s.esik)
        simdi = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(simdi - son, 1e-6) if fps else 1.0 / max(simdi - son, 1e-6)
        son = simdi
        insan = int((siniflar == 1).sum())
        tasit = int((siniflar == 0).sum())
        bilgi = (f"{yer} | {tespitci.kip} {sure.get('cikarim', 1)} cikarim | {fps:4.1f} kare/sn | model {sure['model_ms']:.0f} ms | "
                 f"insan {insan} tasit {tasit} | {time.strftime('%H:%M:%S')}")
        ciz(kare, kutular, puanlar, siniflar, tespitci.siniflar, bilgi)
        tamam, tampon = cv2.imencode(".jpg", kare, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if tamam:
            with Durum.kilit:
                Durum.jpeg = tampon.tobytes()
    kamera.release()


class Sunucu(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        if self.path == "/":
            govde = b"<html><body style='margin:0;background:#000'><img src='/akis' style='width:100%'></body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(govde)))
            self.end_headers()
            self.wfile.write(govde)
            return
        if self.path != "/akis":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
        self.end_headers()
        try:
            while not Durum.dur:
                with Durum.kilit:
                    veri = Durum.jpeg
                if veri:
                    self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(veri)).encode() + b"\r\n\r\n" + veri + b"\r\n")
                time.sleep(0.03)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main() -> int:
    a = argparse.ArgumentParser(description="Kameradan canlı insan/taşıt tespiti")
    a.add_argument("--kamera", default="0", help="kamera numarası ya da aygıt yolu (ör. /dev/video-usb-cam0)")
    a.add_argument("--model", default="model/model.onnx")
    a.add_argument("--yapitlar", default="model/yapitlar")
    a.add_argument("--cihaz", choices=("oto", "tidl", "cpu"), default="oto")
    a.add_argument("--esik", type=float, default=0.25)
    a.add_argument("--kip", choices=("tam", "2x2", "z14"), default=None,
                   help="tam: 1 çıkarım; 2x2: tam kare + 2x2 parça, 5 çıkarım (varsayılan); "
                        "z14: sahne seçici (denendi, tutmadı; önerilmez)")
    a.add_argument("--parca", type=int, default=None, help="eski seçenek (--kip verilmezse): 0 tam kare; 2 tam kare + 2x2 parça")
    a.add_argument("--genislik", type=int, default=1280)
    a.add_argument("--yukseklik", type=int, default=720)
    a.add_argument("--port", type=int, default=8080)
    s = a.parse_args()
    is_parcasi = threading.Thread(target=dongu, args=(s,), daemon=True)
    is_parcasi.start()
    sunucu = ThreadingHTTPServer(("0.0.0.0", s.port), Sunucu)
    print(f"yayın: http://<kart-adresi>:{s.port}/  (durdurmak için Ctrl+C)")
    try:
        sunucu.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        Durum.dur = True
        sunucu.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
