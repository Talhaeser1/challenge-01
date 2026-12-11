#!/usr/bin/env python3
"""Gözcü — demo kaydı: canli_3280.py'nin çıktısını 30–90 saniyelik mp4 olarak yazar; üstüne fps, kare başına
çıkarım sayısı, toplam çıkarım, tespit sayısı, çalışma yeri (TIDL/CPU) ve geçen süreyi basar.

*** KARTTA DENENMEDİ. ***  Dizüstünde CPU ile sahte kare üzerinde sınandı.

ÖNEMLİ — bu dosya yarışmanın istediği "demo videosu"nun KENDİSİ DEĞİLDİR. Şartname kesintisiz, kurgusuz, kartın ve
düzeneğin göründüğü TEK ÇEKİM istiyor (depo: docs/demo_senaryosu.md); o çekim telefonla yapılır. Bu betiğin
ürettiği mp4, kartın ekran çıktısının temiz bir kopyasıdır: yedek kanıt ve README için kullanılır.

VARSAYIMLAR:
  * Kartın OpenCV'si mp4 (mp4v) yazabiliyor. Yazamazsa canli_3280.Kaydedici kendisi .avi (MJPG) dener.
  * Video süresi gerçek süreyle aynıdır: işleme yavaşsa kareler çoğaltılır (hızlandırılmış görüntü olmaz).
  * Yazı ASCII'dir (cv2.putText Türkçe harf basamaz).
  * Kayıt sırasında --port ile tarayıcı yayını da açık kalabilir (telefon çekiminde ekranda bu görünür).

Kullanım:
  python3 src/demo_kaydet.py --kaynak imx219-ham --kip 2x2 \
      --sure 70 --port 8080
  # dizüstü kuru çalıştırma:
  python src/demo_kaydet.py --kaynak sahte --cihaz cpu --sure 30
Çıktı: demo_<tarih_saat>.mp4 ve aynı adla .json (süre özeti). Var olan dosyanın üzerine yazmaz, hiçbir şey silmez.
canli_3280.py'nin bütün argümanları (--esik, --kirp, --oturum, --genislik ...) burada da geçerlidir.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import canli_3280 as c  # noqa: E402


def ms(o, q):
    v = o.yuzdelik("toplam_ms", q)
    return "-" if v != v else f"{v:.0f}"  # ısınma kareleri bitmeden değer yok (nan)


def satirlar(d, mod, sure_hedef):
    o = d["olcum"]
    insan, tasit = int((d["siniflar"] == 1).sum()), int((d["siniflar"] == 0).sum())
    w, h = d["kare_boyutu"]
    gecen = int(d["gecen_sn"])
    return [
        f"GOZCU | {d['yer']} | kare {w}x{h} | {mod}: {d['sure']['cikarim']} cikarim/kare | "
        f"{time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"{o.fps():4.1f} fps | kare suresi p50 {ms(o, 50)} ms  p95 {ms(o, 95)} ms"
        f" | toplam cikarim {o.cikarim} | tespit: insan {insan}  tasit {tasit} | {gecen:02d}/{int(sure_hedef):02d} sn",
    ]


def main():
    a = c.arguman_ayristirici()
    a.description = "Gözcü demo kaydı (30–90 sn mp4) — KARTTA DENENMEDİ"
    a.add_argument("--cikti-klasoru", default=".", help="mp4 ve json'un yazılacağı klasör")
    a.add_argument("--kisa-deneme", action="store_true", help="30 sn alt sınırını kaldırır (yalnız betiği sınamak için)")
    a.set_defaults(sure=70.0)
    s = a.parse_args()
    if not s.kisa_deneme and not 30 <= s.sure <= 90:
        raise SystemExit("--sure 30 ile 90 saniye arasında olmalı (şartname). Betiği sınamak için --kisa-deneme.")
    ad = f"demo_{time.strftime('%Y%m%d_%H%M%S')}"
    klasor = Path(s.cikti_klasoru)
    if not s.kaydet:
        s.kaydet = str(klasor / f"{ad}.mp4")
    if not s.ozet:
        s.ozet = str(Path(s.kaydet).with_suffix(".json"))
    kayit = c.Kaydedici(s.kaydet, s.video_fps)
    if s.port:
        c.Yayin.baslat(s.port)
    print(f"kayıt başlıyor: {kayit.yol}  hedef süre {s.sure:.0f} sn (Ctrl+C ile erken biter, dosya yine kapanır)", flush=True)
    d, son_yazi = None, 0.0
    try:
        for d in c.akis(s):
            g = c.goruntu_hazirla(d, satirlar(d, s.mod, s.sure))
            kayit.yaz(g)
            if s.port:
                c.Yayin.gonder(g)
            if time.perf_counter() - son_yazi >= 5:
                son_yazi = time.perf_counter()
                print(f"  {d['gecen_sn']:5.1f} sn | {d['olcum'].fps():.2f} fps | tespit {len(d['kutular'])}", flush=True)
    except KeyboardInterrupt:
        print("durduruldu (Ctrl+C)")
    finally:
        c.Yayin.dur = True
        kayit.kapat()
    ek = {"video": str(kayit.yol), "video_kare": kayit.n, "video_sn": round(kayit.n / kayit.fps, 1)}
    c.ozet_yaz(d, s, ek)
    if d is not None and not s.kisa_deneme and not 30 <= ek["video_sn"] <= 90:
        print(f"UYARI: video {ek['video_sn']} sn; şartname 30–90 sn istiyor.")
    if d is not None and d["yer"] == "CPU":
        print("UYARI: kayıt CPU'da alındı (videoda 'CPU' yazıyor). Kartta hızlandırıcıyla yeniden al; gizleme.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
