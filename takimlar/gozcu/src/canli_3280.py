#!/usr/bin/env python3
"""Gözcü — kartta canlı tespit: kameradan (ya da videodan) kare alır, tam kare + 2x2 hücre = 5 çıkarım yapar
(varsayılan; --kip tam: 1 çıkarım, --kip z14: tam kare + sahne seçicinin seçtiği hücreler, --kip 2x2+z3: 2x2 + boy
haritasıyla insan puanı düzeltme, ek çıkarım yok), kutuları birleştirir (NMS),
çizer; fps ve p50/p95 süreleri yazar. Kart günü adımları: docs/kart_gunu.md.

*** BU BETİĞİN CSI KAMERA YOLU KARTTA DENENMEDİ. ***  Kart ölçümünden önce yazıldı; dizüstünde yalnız CPU ile, sahte
kare / dosya / "boru" kaynağıyla sınandı. T3'ün uzaktan erişim kartlarına kamera takılamadığı için kamera ve GStreamer
yolları kartta çalıştırılmadı. Modelin kendisi kartta C7x'te çalıştırıldı ve ölçüldü (17 Aralık 2026), ama src/tespit.py +
degerlendir.sh yoluyla: orada 2x2 = küçültmesiz 4 pencere, iki C7x oturumu (README -> Öne çıkanlar). Bu betik kendi
çıkarım yolunu kullanır (tam kare + 4 hücre = 5 çıkarım; --oturum 2 kartta denenmedi).
Aşağıdaki 1280x720 / 1280x736 ve 0,7025 ölçeği eski 1280 girişli modele göredir; betik giriş boyunu modelden okur,
teslimdeki 1024x576 modelde tam kare x0,312, hücre x0,562 olur.

Kırpma / ölçek mantığı depodaki `src/tespit.py` ile AYNI (oradan kopyalandı; kopya olduğu yerler işaretli):
  tam kare  : 3280x1845 -> harf kutusu, INTER_AREA ile 1280x720 (+8 px gri dolgu üst/alt) -> 1280x736
  2x2 hücre : örtüşme 0,2 -> hücre = kare/1,8 = 1822x1025, x0 = {0, 1458}, y0 = {0, 820};
              her hücre INTER_AREA ile 1280x720'ye iner (ölçek 0,7025)
  birleştirme: hücre kenarına değen (kesilmiş) kutular atılır, sınıf bazında NMS (IoU 0,5)
Not: görev tanımında "%10 örtüşme civarı" yazıyordu; ölçümlerde ve depoda kullanılan değer 0,2'dir
Buradaki varsayılan 0,2; değiştirirsen ölçümlerle uyum bozulur.

VARSAYIMLAR (hepsi kartta doğrulanmalı):
  V1. Kamera 3280x2464 (4:3) tam alan verir. Model 16:9 beklediği için kare ortadan 3280x1845'e kırpılır
      (--kirp oto). Kamera 1920x1080 veriyorsa o mod büyük olasılıkla sensörün ORTA KIRPIMIDIR ve hücreler
      1,2 kat BÜYÜTÜLÜR (yeni bilgi gelmez) -> önce kamera_dogrula.py.
  V2. Kartta onnxruntime'da TIDLExecutionProvider var ve --artifacts klasörü bu ONNX için derlenmiş.
      Yoksa CPU'ya düşer ve ekrana "CPU" yazar (gizlemez).
  V3. Model "ham6" biçiminde (6 ham çıktı: kutu8,sinif8,kutu16,sinif16,kutu32,sinif32), yığın = 1.
      Giriş float32 NCHW, uint8 NHWC ya da uint8 NCHW olabilir; kendisi tanır.
  V4. IMX219 ham Bayer verir; renkli kare için ya donanım ISP'si (tiovxisp) ya da yazılım (cv2) gerekir.
      Hazır kaynak kısayolları aşağıda; ikisi de KARTTA DENENMEDİ.

--kaynak değerleri:
  sahte | sahte:3280x2464      üretilmiş kare (kuru çalıştırma)
  resim.jpg                    aynı kare tekrar tekrar
  video.mp4                    video dosyası
  0, 1, ...                    cv2.VideoCapture(numara)  (USB kamera)
  gst:<boru hattı ... ! appsink>   cv2.VideoCapture(..., CAP_GSTREAMER)  (kartın OpenCV'si GStreamer'lı derlenmişse)
  boru:<komut>                 komutun stdout'undan ham kare okur; --genislik --yukseklik --bicim ile
  imx219-ham                   boru + gst-launch: ham Bayer, renk cv2 ile (ISP yok; beyaz dengesi kaba)
  imx219-isp                   boru + gst-launch + tiovxisp (TI donanım ISP'si, NV12)

Örnekler:
  # dizüstü, kuru çalıştırma
  python src/canli_3280.py --kaynak sahte --kip 2x2 --kare 5 --cihaz cpu
  # kart (root, Edge AI ortamı yüklü) - AYRI satırlar:  sudo -i   (sonra)   source /opt/t3-edgeai-env
  python3 src/canli_3280.py --kaynak imx219-ham --kip 2x2 --port 8080
  # sahne seçici (sabit kamera): python3 src/canli_3280.py --kaynak imx219-ham --kip z14 --port 8080
  # boy haritası (sabit kamera): python3 src/canli_3280.py --kaynak imx219-ham --kip 2x2+z3 --port 8080
--model ve --artifacts verilmezse depodaki model/model.onnx ve model/yapitlar kullanılır.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sahne_secici import SahneSecici  # noqa: E402  (Z14, yalnız numpy)
from boy_haritasi import BoyHaritasi  # noqa: E402  (Z3, yalnız numpy)

KOK = Path(__file__).resolve().parent.parent  # takım klasörü
Z3_CIKIS_ESIGI = 0.25 ** 0.7  # --kip 2x2+z3 varsayılan insan çıkış eşiği (≈ 0,379, EK v9.23a, AP ölçümünü etkilemez)

DOLGU = 114
RENK = {0: (0, 200, 255), 1: (80, 255, 80)}  # taşıt: turuncu, insan: yeşil (BGR)
AD = {0: "tasit", 1: "insan"}  # cv2.putText Türkçe harf basamaz; ekranda ASCII


# ------------------------------------------------------------------------------------------------------
# src/tespit.py'den KOPYA (harf_kutusu, coz, bastir, pencereler). Depodaki dosya değişirse burası da güncellenmeli.
# Kuru çalıştırmada (CPU, 3 gerçek 3280x1845 kare) depodaki Tespitci(parca=2) ile bit bit aynı kutuları verdiği denetlendi.
# ------------------------------------------------------------------------------------------------------
def harf_kutusu(bgr, yuk, gen):
    """En-boy oranını koruyarak (yuk, gen)'e sığdırır; küçültmede INTER_AREA. Döndürür: tuval, oran, sol, ust."""
    h, w = bgr.shape[:2]
    oran = min(yuk / h, gen / w)
    yw, yh = int(round(w * oran)), int(round(h * oran))
    yontem = cv2.INTER_AREA if oran < 1 else cv2.INTER_LINEAR
    kucuk = cv2.resize(bgr, (yw, yh), interpolation=yontem) if (yw, yh) != (w, h) else bgr
    sol = int(round((gen - yw) / 2 - 0.1))
    ust = int(round((yuk - yh) / 2 - 0.1))
    tuval = np.full((yuk, gen, 3), DOLGU, np.uint8)
    tuval[ust:ust + yh, sol:sol + yw] = kucuk
    return tuval, oran, sol, ust


def coz(ciktilar, adimlar, esik):
    """Altı ham tensörden eşik üstü adayları çözer -> kutular (N,4) ağ girişi pikseli, puanlar, sınıflar."""
    alt_sinir = math.log(esik / (1.0 - esik))
    kutular, puanlar, siniflar = [], [], []
    for i, adim in enumerate(adimlar):
        kutu = np.asarray(ciktilar[2 * i], dtype=np.float32)[0]
        sinif = np.asarray(ciktilar[2 * i + 1], dtype=np.float32)[0]
        c, y, x = np.nonzero(sinif >= alt_sinir)
        if c.size == 0:
            continue
        mx, my = x + 0.5, y + 0.5
        d = kutu[:, y, x]
        kutular.append(np.stack([(mx - d[0]) * adim, (my - d[1]) * adim,
                                 (mx + d[2]) * adim, (my + d[3]) * adim], axis=1))
        puanlar.append(1.0 / (1.0 + np.exp(-sinif[c, y, x])))
        siniflar.append(c)
    if not kutular:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)
    return (np.concatenate(kutular).astype(np.float32), np.concatenate(puanlar).astype(np.float32),
            np.concatenate(siniflar).astype(np.int64))


def bastir(kutular, puanlar, siniflar, iou_esigi=0.7, en_cok=300):
    """Sınıf bazında NMS (OpenCV'nin C++ bastırması)."""
    if len(kutular) == 0:
        return np.zeros((0,), np.int64)
    k = kutular + siniflar[:, None].astype(np.float32) * 8192.0
    xywh = np.concatenate([k[:, :2], k[:, 2:] - k[:, :2]], axis=1).astype(np.float64)
    kalan = cv2.dnn.NMSBoxes(xywh.tolist(), puanlar.astype(np.float64).tolist(), 0.0, float(iou_esigi))
    return np.asarray(kalan, np.int64).reshape(-1)[:en_cok]


def pencereler(w, h, n=2, o=0.2):
    """n x n örtüşen hücre: (x0, y0, x1, y1). 3280x1845, n=2, o=0.2 -> 1822x1025 hücre."""
    pw, ph = w / (n - (n - 1) * o), h / (n - (n - 1) * o)
    cikti = []
    for i in range(n):
        for j in range(n):
            x0, y0 = int(round(j * pw * (1 - o))), int(round(i * ph * (1 - o)))
            cikti.append((x0, y0, min(w, int(round(x0 + pw))), min(h, int(round(y0 + ph)))))
    return cikti


# ------------------------------------------------------------------------------------------------------
# Çıkarım
# ------------------------------------------------------------------------------------------------------
def yapit_uyumu(model, artifacts):
    """src/tespit.py yapit_uyumu'nun kopyası (bu betik tek dosya çalışır). None: uyumlu; metin: neden kullanılamaz."""
    ozet_yolu = Path(artifacts) / "model_ozeti.json"
    if not ozet_yolu.is_file():
        return ("yapıt klasöründe model_ozeti.json yok; yapıtın bu model için derlendiği denetlenemedi "
                "(training/derle_tidl.py bu dosyayı yazar)")
    try:
        ozet = json.loads(ozet_yolu.read_text(encoding="utf-8"))
    except (OSError, ValueError) as hata:
        return f"model_ozeti.json okunamadı: {hata}"
    kabul = {ozet.get("onnx_sha256"), ozet.get("onnx_sha256_derleme_oncesi")} - {None, ""}
    h = hashlib.sha256()
    with open(model, "rb") as f:
        for parca in iter(lambda: f.read(1 << 20), b""):
            h.update(parca)
    if h.hexdigest() not in kabul:
        return (f"model-yapıt uyuşmazlığı: {Path(model).name} SHA256 {h.hexdigest()[:16]}..., yapıtlar "
                f"{ozet.get('onnx_ad', '?')} için derlenmiş")
    return None


def duman_testi(oturum):
    """src/tespit.py duman_testi'nin kopyası (bu betik tek dosya çalışır). TIDL oturumunda sabit girişle ilk çıkarım.
    None: sağlam; metin: neden (istisna, çıktı sayısı/şekil uyuşmazlığı, NaN/sonsuz, tümü sıfır)."""
    try:
        giris = oturum.get_inputs()[0]
        yuk, gen = int(giris.shape[2]), int(giris.shape[3])
        x = np.full((1, 3, yuk, gen), 114 / 255.0, np.float32)
        x += np.random.default_rng(0).random(x.shape, dtype=np.float32) * 0.1
        if giris.type == "tensor(uint8)":
            x = np.round(x * 255).astype(np.uint8)
        tanim = oturum.get_outputs()
        cikti = oturum.run([c.name for c in tanim], {giris.name: x})
    except Exception as hata:  # noqa: BLE001
        return f"ilk çıkarım hata verdi: {type(hata).__name__}: {hata}"
    if len(cikti) != len(tanim):
        return f"ilk çıkarımda çıktı sayısı {len(cikti)}, model {len(tanim)} bekliyor"
    hepsi_sifir = True
    for c, t in zip(cikti, tanim):
        c = np.asarray(c)
        bek = list(t.shape)
        if c.ndim != len(bek) or any(isinstance(b, int) and b != s for b, s in zip(bek, c.shape)):
            return f"ilk çıkarımda {t.name} şekli {tuple(c.shape)}, model {tuple(bek)} bekliyor"
        if not np.isfinite(c).all():
            return f"ilk çıkarımda {t.name} içinde NaN ya da sonsuz değer var"
        hepsi_sifir &= not np.any(c)
    if hepsi_sifir:
        return "ilk çıkarımda tüm çıktılar sıfır"
    return None


class Tespit:
    """ONNX Runtime oturumu. TIDLExecutionProvider + derlenmiş ve modelle uyumlu yapıt varsa hızlandırıcı, yoksa CPU.
    cihaz "oto"da TIDL oturumu açılamazsa ya da ilk çıkarım (duman testi) bozuk çıkarsa nedeni stderr'e yazılır ve
    CPU'ya düşülür; "tidl"de hata verir."""

    def __init__(self, model, artifacts=None, cihaz="oto", oturum=1, ortusme=0.2):
        import onnxruntime as ort

        self.ortusme = float(ortusme)
        mevcut = ort.get_available_providers()
        yapit_var = bool(artifacts) and Path(artifacts).is_dir()
        self.oturumlar = []
        neden = None
        if cihaz in ("oto", "tidl"):
            if "TIDLExecutionProvider" not in mevcut:
                neden = f"onnxruntime'da TIDLExecutionProvider yok (sağlayıcılar: {mevcut})"
            elif not yapit_var:
                neden = "derlenmiş yapıt klasörü yok (--artifacts)"
            else:
                neden = yapit_uyumu(model, artifacts)
            if neden is None:
                try:
                    for i in range(max(1, int(oturum))):
                        sec = ort.SessionOptions()
                        sec.log_severity_level = 3
                        # Seçenek adları src/tespit.py ile aynı.
                        # "core_number" (1'den başlar): edgeai-tidl-tools 11_00_06_00 osrt_python README'sinde var;
                        # iki oturumun aynı yapıtı paylaşması DOĞRULANMADI.
                        tidl_sec = {"tidl_tools_path": os.environ.get("TIDL_TOOLS_PATH", ""),
                                    "artifacts_folder": str(artifacts), "debug_level": 0}
                        if oturum > 1:
                            tidl_sec["core_number"] = i + 1
                        o = ort.InferenceSession(str(model), sess_options=sec,
                                                 providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                                                 provider_options=[tidl_sec, {}])
                        if "TIDLExecutionProvider" not in o.get_providers():
                            raise RuntimeError(f"oturum açıldı ama TIDLExecutionProvider etkin değil ({o.get_providers()})")
                        dt = duman_testi(o)  # ilk çıkarım: istisna / NaN / şekil / tümü sıfır -> CPU
                        if dt is not None:
                            raise RuntimeError(f"TIDL duman testi geçmedi (oturum {i + 1}): {dt}")
                        self.oturumlar.append(o)
                except Exception as hata:  # noqa: BLE001  (kütüphane/yapıt hatası CPU'ya düşüşle karşılanır)
                    neden = f"TIDL oturumu açılamadı: {type(hata).__name__}: {hata}"
                    self.oturumlar = []
            if neden is not None:
                if cihaz == "tidl":
                    raise SystemExit(f"TIDL istendi ama kullanılamıyor: {neden}")
                print(f"UYARI: TIDL kullanılamıyor, CPU'ya düşülüyor. Neden: {neden}", file=sys.stderr, flush=True)
        if not self.oturumlar:
            for i in range(max(1, int(oturum))):
                sec = ort.SessionOptions()
                sec.log_severity_level = 3
                if oturum > 1:
                    sec.intra_op_num_threads = max(1, (os.cpu_count() or 2) // oturum)
                self.oturumlar.append(ort.InferenceSession(str(model), sess_options=sec,
                                                           providers=["CPUExecutionProvider"]))
        o = self.oturumlar[0]
        self.saglayicilar = o.get_providers()
        self.hizlandirici = "TIDLExecutionProvider" in self.saglayicilar
        giris = o.get_inputs()[0]
        self.giris_adi = giris.name
        sekil = [int(x) for x in giris.shape]
        if sekil[0] != 1:
            raise SystemExit(f"Bu betik yalnız yığın=1 model çalıştırır (giriş {sekil}). "
                             "Yığınlı modeller desteklenmez.")
        self.u8 = giris.type == "tensor(uint8)"
        self.nhwc = self.u8 and sekil[3] == 3
        self.yuk, self.gen = (sekil[1], sekil[2]) if self.nhwc else (sekil[2], sekil[3])
        ust = o.get_modelmeta().custom_metadata_map
        self.adimlar = json.loads(ust.get("adimlar", "[8, 16, 32]"))
        self.uc = json.loads(ust.get("uc", '"ham6"'))
        self.bire_cok = self.uc == "ham6m"
        self.kaynak_agirlik = ust.get("kaynak", "?")
        self.cikis_adlari = [c.name for c in o.get_outputs()]
        if len(self.cikis_adlari) != 6:
            raise SystemExit(f"Model 6 ham çıktı vermiyor (çıktılar: {self.cikis_adlari}). Bu betik 'ham6' biçimini "
                             "bekler; ONNX'i training/disa_aktar.py --uc ham6 ile üret.")
        self._havuz = ThreadPoolExecutor(len(self.oturumlar)) if len(self.oturumlar) > 1 else None
        self.giris_bicimi = "uint8 NHWC BGR" if self.nhwc else "uint8 NCHW RGB" if self.u8 else "float32 NCHW RGB"
        self.secici = SahneSecici(giris_gen=self.gen)  # yalnız --kip z14'te kullanılır
        self.boy_haritasi = BoyHaritasi()  # yalnız --kip 2x2+z3'te kullanılır

    def _hazirla(self, tuval):
        if not self.u8:
            rgb = tuval[:, :, ::-1].transpose(2, 0, 1)
            return np.ascontiguousarray(rgb, dtype=np.float32)[None] / 255.0
        if self.nhwc:
            return tuval[None]  # kopya yok
        return np.ascontiguousarray(tuval[:, :, ::-1].transpose(2, 0, 1))[None]

    def _calistir(self, girisler):
        if self._havuz is not None:
            n = len(self.oturumlar)
            isler = [self._havuz.submit(self.oturumlar[i % n].run, self.cikis_adlari, {self.giris_adi: t})
                     for i, t in enumerate(girisler)]
            return [f.result() for f in isler]
        return [self.oturumlar[0].run(self.cikis_adlari, {self.giris_adi: t}) for t in girisler]

    def _pencere_coz(self, i, pencere, hazir, cikti, w, h, esik, kenar):
        """Bir pencerenin ham çıktısını özgün piksele çevirir; hücre kenarına değen (kesilmiş) kutuları atar."""
        x0, y0, x1, y1 = pencere
        _, oran, sol, ust = hazir
        k, p, s = coz(cikti, self.adimlar, esik)
        if len(k):
            k[:, [0, 2]] = (k[:, [0, 2]] - sol) / oran
            k[:, [1, 3]] = (k[:, [1, 3]] - ust) / oran
        if i > 0 and len(k):
            k[:, [0, 2]] += x0
            k[:, [1, 3]] += y0
            ic = (((k[:, 0] > x0 + kenar) | (x0 == 0)) & ((k[:, 2] < x1 - kenar) | (x1 == w)) &
                  ((k[:, 1] > y0 + kenar) | (y0 == 0)) & ((k[:, 3] < y1 - kenar) | (y1 == h)))
            k, p, s = k[ic], p[ic], s[ic]
        return k, p, s

    def _tespit_z14(self, bgr, esik, en_cok, kenar):
        """Z14: tam kare her zaman; 2x2 hücrelerinden yalnız sahne seçicinin seçtikleri (src/sahne_secici.py)."""
        t0 = time.perf_counter()
        h, w = bgr.shape[:2]
        if self.secici.W != w or self.secici.H != h:
            self.secici.sifirla(w, h)
        pen = [(0, 0, w, h)] + pencereler(w, h, 2, self.ortusme)
        tam_hazir = harf_kutusu(bgr, self.yuk, self.gen)
        t1 = time.perf_counter()
        tam_ham = self._calistir([self._hazirla(tam_hazir[0])])[0]
        t2 = time.perf_counter()
        tam = self._pencere_coz(0, pen[0], tam_hazir, tam_ham, w, h, esik, kenar)
        sec = self.secici.secim(*tam, pen)
        t3 = time.perf_counter()
        hazir = [harf_kutusu(bgr[pen[i][1]:pen[i][3], pen[i][0]:pen[i][2]], self.yuk, self.gen) for i in sec]
        t4 = time.perf_counter()
        ham = self._calistir([self._hazirla(x[0]) for x in hazir]) if sec else []
        t5 = time.perf_counter()
        parcalar = [tam] + [self._pencere_coz(i, pen[i], hz, c, w, h, esik, kenar) for i, hz, c in zip(sec, hazir, ham)]
        kutular = np.concatenate([k for k, _, _ in parcalar])
        puanlar = np.concatenate([p for _, p, _ in parcalar])
        siniflar = np.concatenate([s for _, _, s in parcalar])
        if len(puanlar) > 3000:
            ilk = np.argpartition(-puanlar, 3000)[:3000]
            kutular, puanlar, siniflar = kutular[ilk], puanlar[ilk], siniflar[ilk]
        sc = bastir(kutular, puanlar, siniflar, 0.5, en_cok)
        kutular, puanlar, siniflar = kutular[sc], puanlar[sc], siniflar[sc]
        if len(kutular):
            kutular[:, [0, 2]] = np.clip(kutular[:, [0, 2]], 0, w)
            kutular[:, [1, 3]] = np.clip(kutular[:, [1, 3]], 0, h)
        self.secici.ekle(parcalar)  # nedensel: harita karar verildikten sonra güncellenir
        t6 = time.perf_counter()
        sure = {"on_isleme_ms": (t1 - t0 + t4 - t3) * 1e3, "model_ms": (t2 - t1 + t5 - t4) * 1e3,
                "son_isleme_ms": (t3 - t2 + t6 - t5) * 1e3, "toplam_ms": (t6 - t0) * 1e3, "cikarim": 1 + len(sec)}
        return kutular, puanlar, siniflar, sure, tam_hazir

    def tespit(self, bgr, mod="2x2", esik=0.25, en_cok=300, kenar=2.0):
        """Döndürür: kutular (özgün piksel), puanlar, sınıflar, süreler, (tam kare tuvali, oran, sol, ust)."""
        if mod == "z14":
            return self._tespit_z14(bgr, esik, en_cok, kenar)
        if mod == "2x2+z3":  # depodaki Tespitci._z3_tespit kuralı (src/boy_haritasi.py)
            h, w = bgr.shape[:2]
            ic_esik = esik if esik <= 0.001 else esik ** (1 / 0.7)
            kutular, puanlar, siniflar, sure, tam_hazir = self.tespit(bgr, "2x2", ic_esik, en_cok, kenar)
            t0 = time.perf_counter()
            puanlar = self.boy_haritasi.kare(kutular, puanlar, siniflar, w, h)
            if esik > ic_esik:
                m = (puanlar >= esik) | (np.asarray(siniflar) != 1)  # Z3 yalnız insanı yeniden puanlar; taşıt ic_esik'te (0,379^(1/0,7) = 0,25) kalır
                kutular, puanlar, siniflar = kutular[m], puanlar[m], siniflar[m]
            t = (time.perf_counter() - t0) * 1e3
            sure["son_isleme_ms"] += t
            sure["toplam_ms"] += t
            return kutular, puanlar, siniflar, sure, tam_hazir
        t0 = time.perf_counter()
        h, w = bgr.shape[:2]
        pen = [(0, 0, w, h)] + (pencereler(w, h, 2, self.ortusme) if mod == "2x2" else [])
        hazir = []
        for i, (x0, y0, x1, y1) in enumerate(pen):
            tuval, oran, sol, ust = harf_kutusu(bgr if i == 0 else bgr[y0:y1, x0:x1], self.yuk, self.gen)
            hazir.append((tuval, oran, sol, ust))
        girisler = [self._hazirla(x[0]) for x in hazir]
        t1 = time.perf_counter()
        ham = self._calistir(girisler)
        t2 = time.perf_counter()
        parcalar = []
        for i, ((x0, y0, x1, y1), (_, oran, sol, ust), cikti) in enumerate(zip(pen, hazir, ham)):
            k, p, s = coz(cikti, self.adimlar, esik)
            if len(k):
                k[:, [0, 2]] = (k[:, [0, 2]] - sol) / oran
                k[:, [1, 3]] = (k[:, [1, 3]] - ust) / oran
            if i > 0 and len(k):
                k[:, [0, 2]] += x0
                k[:, [1, 3]] += y0
                ic = (((k[:, 0] > x0 + kenar) | (x0 == 0)) & ((k[:, 2] < x1 - kenar) | (x1 == w)) &
                      ((k[:, 1] > y0 + kenar) | (y0 == 0)) & ((k[:, 3] < y1 - kenar) | (y1 == h)))
                k, p, s = k[ic], p[ic], s[ic]
            parcalar.append((k, p, s))
        kutular = np.concatenate([k for k, _, _ in parcalar])
        puanlar = np.concatenate([p for _, p, _ in parcalar])
        siniflar = np.concatenate([s for _, _, s in parcalar])
        if mod == "2x2":  # depodaki Tespitci._parcali_tespit kuralı
            if len(puanlar) > 3000:
                ilk = np.argpartition(-puanlar, 3000)[:3000]
                kutular, puanlar, siniflar = kutular[ilk], puanlar[ilk], siniflar[ilk]
            sec = bastir(kutular, puanlar, siniflar, 0.5, en_cok)
        elif self.bire_cok:  # depodaki Tespitci.tespit kuralı (bire-çok baş: NMS 0,7)
            if len(puanlar) > 2000:
                ilk = np.argpartition(-puanlar, 2000)[:2000]
                kutular, puanlar, siniflar = kutular[ilk], puanlar[ilk], siniflar[ilk]
            sec = bastir(kutular, puanlar, siniflar, 0.7, en_cok)
        else:  # bire-bir baş (ham6): NMS gerekmez
            sec = np.argsort(-puanlar, kind="stable")[:en_cok]
        kutular, puanlar, siniflar = kutular[sec], puanlar[sec], siniflar[sec]
        if len(kutular):
            kutular[:, [0, 2]] = np.clip(kutular[:, [0, 2]], 0, w)
            kutular[:, [1, 3]] = np.clip(kutular[:, [1, 3]], 0, h)
        t3 = time.perf_counter()
        sure = {"on_isleme_ms": (t1 - t0) * 1e3, "model_ms": (t2 - t1) * 1e3, "son_isleme_ms": (t3 - t2) * 1e3,
                "toplam_ms": (t3 - t0) * 1e3, "cikarim": len(pen)}
        return kutular, puanlar, siniflar, sure, hazir[0]


# ------------------------------------------------------------------------------------------------------
# Kare kaynakları
# ------------------------------------------------------------------------------------------------------
class SahteKaynak:
    canli = False

    def __init__(self, w=3280, h=2464):
        r = np.random.default_rng(0)
        kucuk = r.integers(60, 180, (h // 8, w // 8, 3), dtype=np.uint8)
        self.taban = cv2.resize(kucuk, (w, h), interpolation=cv2.INTER_LINEAR)
        self.n = 0

    def oku(self):
        k = self.taban.copy()
        h, w = k.shape[:2]
        x = (self.n * 40) % max(1, w - 200)
        cv2.rectangle(k, (x, h // 2), (x + 60, h // 2 + 140), (255, 255, 255), -1)  # hareketli dikdörtgen
        self.n += 1
        return True, k

    def kapat(self):
        pass


class ResimKaynak:
    canli = False

    def __init__(self, yol):
        self.kare = cv2.imread(str(yol))
        if self.kare is None:
            raise SystemExit(f"resim okunamadı: {yol}")

    def oku(self):
        return True, self.kare.copy()

    def kapat(self):
        pass


class CvKaynak:
    def __init__(self, hedef, canli, api=None, genislik=0, yukseklik=0):
        self.canli = canli
        self.k = cv2.VideoCapture(hedef, api) if api is not None else cv2.VideoCapture(hedef)
        if canli and genislik and api is None:
            self.k.set(cv2.CAP_PROP_FRAME_WIDTH, genislik)
            self.k.set(cv2.CAP_PROP_FRAME_HEIGHT, yukseklik)
        if not self.k.isOpened():
            raise SystemExit(f"kaynak açılamadı: {hedef}  (gst: ise kartın OpenCV'si GStreamer'sız olabilir; "
                             "`python3 -c \"import cv2;print(cv2.getBuildInformation())\" | grep -i gstreamer` ile bak, "
                             "olmuyorsa --kaynak boru:... ya da imx219-ham kullan)")

    def oku(self):
        return self.k.read()

    def kapat(self):
        self.k.release()


class BoruKaynak:
    """Bir komutun stdout'undan sabit boyutlu ham kare okur (cv2'nin GStreamer desteğine gerek kalmaz).

    bicim: bgr (w*h*3) | nv12 (w*h*1.5) | rggb8 (w*h, 8 bit Bayer) | rggb16 (w*h*2, 10 bit Bayer 16 bit LE içinde)
    KARTTA DENENMEDİ. tiovxisp'in NV12 çıktısında satır/yükseklik dolgusu varsa görüntü kayar -> --bicim/--yukseklik ayarla.
    """
    canli = True

    def __init__(self, komut, w, h, bicim, wb=True):
        self.w, self.h, self.bicim, self.wb = w, h, bicim, wb
        self.boyut = {"bgr": w * h * 3, "nv12": w * h * 3 // 2, "rggb8": w * h, "rggb16": w * h * 2}[bicim]
        self.tampon = bytearray(self.boyut)
        self.lut = None
        self.sayac = 0
        print("boru komutu:", komut, flush=True)
        self.p = subprocess.Popen(shlex.split(komut), stdout=subprocess.PIPE, bufsize=0)

    def _renk(self, bgr):
        """ISP yokken kaba düzeltme: gri-dünya beyaz dengesi + gama 2,2. Tek LUT geçişi. Her 30 karede güncellenir."""
        if not self.wb:
            return bgr
        if self.lut is None or self.sayac % 30 == 0:
            ort = bgr[::16, ::16].reshape(-1, 3).mean(axis=0) + 1e-6
            kazanc = ort.mean() / ort
            x = np.arange(256, dtype=np.float32) / 255.0
            self.lut = np.stack([np.clip(255.0 * np.power(np.clip(x * g, 0, 1), 1 / 2.2), 0, 255) for g in kazanc],
                                axis=1).astype(np.uint8).reshape(256, 1, 3)
        return cv2.LUT(bgr, self.lut)

    def oku(self):
        gorus = memoryview(self.tampon)
        n = 0
        while n < self.boyut:
            m = self.p.stdout.readinto(gorus[n:])
            if not m:
                return False, None
            n += m
        self.sayac += 1
        a = np.frombuffer(self.tampon, np.uint8)
        if self.bicim == "bgr":
            return True, a.reshape(self.h, self.w, 3).copy()
        if self.bicim == "nv12":
            return True, cv2.cvtColor(a.reshape(self.h * 3 // 2, self.w), cv2.COLOR_YUV2BGR_NV12)
        if self.bicim == "rggb16":
            ham = (np.frombuffer(self.tampon, "<u2").reshape(self.h, self.w) >> 2).astype(np.uint8)
        else:
            ham = a.reshape(self.h, self.w)
        # OpenCV adlandırması: sensör deseni RGGB = cv2 "BayerBG" (yeni sürümlerde BayerRGGB takma adı var).
        # Renkler ters (mavi/kırmızı) görünürse desen farklıdır; kamera_dogrula.py çıktısındaki koda bak.
        kod = getattr(cv2, "COLOR_BayerRGGB2BGR", cv2.COLOR_BayerBG2BGR)
        return True, self._renk(cv2.cvtColor(ham, kod))

    def kapat(self):
        try:
            self.p.terminate()
        except Exception:
            pass


class SonKare:
    """Canlı kaynağı ayrı iş parçacığında okur, yalnız EN SON kareyi tutar (eski kare birikmesin, gecikme şişmesin)."""

    def __init__(self, kaynak):
        self.kaynak, self.kilit = kaynak, threading.Condition()
        self.kare, self.t, self.no, self.bitti, self.son_no = None, 0.0, 0, False, 0
        self.t_ilk = None
        threading.Thread(target=self._dongu, daemon=True).start()

    def _dongu(self):
        while True:
            tamam, k = self.kaynak.oku()
            t = time.perf_counter()
            with self.kilit:
                if not tamam:
                    self.bitti = True
                    self.kilit.notify_all()
                    return
                self.kare, self.t, self.no = k, t, self.no + 1
                if self.t_ilk is None:
                    self.t_ilk = t
                self.kilit.notify_all()

    def oku(self, zaman_asimi=10.0):
        with self.kilit:
            self.kilit.wait_for(lambda: self.no > self.son_no or self.bitti, timeout=zaman_asimi)
            if self.no <= self.son_no:
                return False, None, 0.0, 0
            atlanan = self.no - self.son_no - 1
            self.son_no = self.no
            return True, self.kare, self.t, atlanan

    def kaynak_fps(self):
        with self.kilit:
            if self.no < 2 or self.t_ilk is None:
                return 0.0
            return (self.no - 1) / max(self.t - self.t_ilk, 1e-6)


def imx219_komutu(tur, aygit, altaygit, w, h):
    """Hazır gst-launch boru hatları. HEPSİ KARTTA DENENMEDİ; ilk iş olarak elle `gst-launch-1.0` ile dene.

    Kaynaklar:
      * aygıt adları ve `video/x-bayer, width=..., height=..., format=rggb` kalıbı: T3 Gemstone kamera belgesi
        (docs.t3gemstone.org/tr/boards/o1/peripherals/camera) — orada 1920x1080 ve 640x480 örneği var,
        3280x2464 örneği YOK -> 3280x2464'ün bu yoldan geldiği DOĞRULANMADI.
      * tiovxisp satırı: TI AM67A Edge AI belgesi "edgeai_dataflows" (sensor-name, dcc-isp-file, format-msb,
        sink_0::dcc-2a-file, sink_0::device) — yalnız 1920x1080 için verilmiş. T3 imajında tiovxisp ve
        /opt/imaging/imx219 dosyalarının bulunduğu DOĞRULANMADI; 3280x2464 için DCC uyumu DOĞRULANMADI.
      * `fdsink fd=1` ile stdout'a ham kare ve `-q`: GStreamer'ın genel özelliği; kartta DENENMEDİ.
    """
    bas = f"gst-launch-1.0 -q v4l2src device={aygit} ! video/x-bayer,width={w},height={h},format=rggb ! "
    if tur == "imx219-ham":
        return bas + "queue leaky=downstream max-size-buffers=1 ! fdsink fd=1", "rggb8"
    return (bas + "tiovxisp sensor-name=SENSOR_SONY_IMX219_RPI dcc-isp-file=/opt/imaging/imx219/linear/dcc_viss.bin "
            f"format-msb=7 sink_0::dcc-2a-file=/opt/imaging/imx219/linear/dcc_2a.bin sink_0::device={altaygit} ! "
            "video/x-raw,format=NV12 ! queue leaky=downstream max-size-buffers=1 ! fdsink fd=1"), "nv12"


def sensor_modunu_kur(s, w, h):
    """Sensör + CSI köprüsü + ticsi2rx biçimini w x h (varsayılan 3280x2464) yapar ve GERİ OKUR (kamera_dogrula.py
    sensor_modu_kur; kaynak: TI edgeai-gst-apps scripts/setup_cameras.sh + T3 kamera belgesi). KARTTA DENENMEDİ.
    Kurulamazsa program DURUR; 1920x1080 ya da başka moda sessizce düşülmez. 3280x1845 sensör modu değildir:
    16:9 kırpım bu betikte yazılımla yapılır (kirp_169)."""
    if s.sensor_modu == "yok":
        print(f"[sensör modu] --sensor-modu yok: media-ctl atlandı; kameranın ŞU AN {w}x{h} olduğu VARSAYILIYOR "
              "(elle kurduysan doğru). Değilse akış başlamaz.", flush=True)
        return
    try:
        from kamera_dogrula import sensor_modu_kur
        sensor_modu_kur(w, h, 8, s.media)
    except RuntimeError as h_:
        raise SystemExit(f"HATA: kamera {w}x{h} moduna AYARLANAMADI; akış başlatılmadı (1920x1080'e düşülmedi).\n"
                         f"{h_}\nElle kurduktan sonra --sensor-modu yok ile yeniden çalıştır.")


def kaynak_ac(s):
    k = s.kaynak
    if k.startswith("sahte"):
        w, h = (int(x) for x in k.split(":")[1].lower().split("x")) if ":" in k else (3280, 2464)
        return SahteKaynak(w, h)
    if k in ("imx219-ham", "imx219-isp"):
        sensor_modunu_kur(s, s.genislik or 3280, s.yukseklik or 2464)  # 4-B2: akıştan ÖNCE, sessiz düşüş yok
        komut, bicim = imx219_komutu(k, s.aygit, s.altaygit, s.genislik or 3280, s.yukseklik or 2464)
        return BoruKaynak(komut, s.genislik or 3280, s.yukseklik or 2464, bicim, wb=not s.wb_yok)
    if k.startswith("boru:"):
        if not (s.genislik and s.yukseklik):
            raise SystemExit("boru: kaynağında --genislik ve --yukseklik zorunlu")
        return BoruKaynak(k[5:], s.genislik, s.yukseklik, s.bicim, wb=not s.wb_yok)
    if k.startswith("gst:"):
        return CvKaynak(k[4:], True, cv2.CAP_GSTREAMER)
    if k.isdigit():
        return CvKaynak(int(k), True, None, s.genislik, s.yukseklik)
    if Path(k).suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
        return ResimKaynak(k)
    if Path(k).is_file():
        return CvKaynak(k, False)
    if k.startswith("/dev/"):
        print("UYARI: /dev/... doğrudan cv2 ile açılıyor. IMX219 ham Bayer verir; renkli kare gelmeyebilir. "
              "Olmazsa --kaynak imx219-ham kullan.", flush=True)
        return CvKaynak(k, True, None, s.genislik, s.yukseklik)
    raise SystemExit(f"kaynak anlaşılamadı ya da dosya yok: {k}")


def kirp_169(kare, kip="oto", kaydir=0.5):
    """4:3 kareyi (3280x2464) genişliği koruyup 16:9'a (3280x1845) kırpar. kaydir: 0 üst, 0.5 orta, 1 alt."""
    h, w = kare.shape[:2]
    if kip == "yok":
        return kare
    hedef = int(round(w * 9 / 16))
    if hedef >= h or (kip == "oto" and h / w < 0.6):
        return kare
    y0 = int(round((h - hedef) * kaydir))
    return kare[y0:y0 + hedef]


# ------------------------------------------------------------------------------------------------------
# Çizim, kayıt, yayın, ölçüm
# ------------------------------------------------------------------------------------------------------
def ciz(goruntu, kutular, puanlar, siniflar, oran, satirlar):
    """goruntu: gösterim karesi (tam karenin 1280x720'ye inmiş hali); kutular özgün pikselde, oran ile küçültülür."""
    for (x1, y1, x2, y2), p, c in zip((kutular * oran).astype(int), puanlar, siniflar):
        renk = RENK.get(int(c), (255, 255, 255))
        cv2.rectangle(goruntu, (x1, y1), (x2, y2), renk, 2)
        cv2.putText(goruntu, f"{AD.get(int(c), int(c))} {p:.2f}", (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, renk, 1, cv2.LINE_AA)
    yuk = 22 * len(satirlar) + 6
    cv2.rectangle(goruntu, (0, 0), (goruntu.shape[1], yuk), (0, 0, 0), -1)
    for i, yazi in enumerate(satirlar):
        cv2.putText(goruntu, yazi, (6, 18 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return goruntu


class Kaydedici:
    """mp4 yazar. Video süresi GERÇEK süreyle aynı olsun diye kareler duvar saatine göre çoğaltılır
    (işleme 3 fps ise her kare ~5 kez yazılır). mp4 açılamazsa .avi (MJPG) dener. Var olan dosyanın üzerine yazmaz."""

    def __init__(self, yol, fps=15.0):
        yol = Path(yol)
        if yol.exists():
            yol = yol.with_name(f"{yol.stem}_{time.strftime('%Y%m%d_%H%M%S')}{yol.suffix}")
        self.yol, self.fps, self.yazici, self.t0, self.n = yol, float(fps), None, None, 0

    def yaz(self, goruntu):
        if self.yazici is None:
            h, w = goruntu.shape[:2]
            self.boyut = (w - w % 2, h - h % 2)
            self.yol.parent.mkdir(parents=True, exist_ok=True)
            self.yazici = cv2.VideoWriter(str(self.yol), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self.boyut)
            if not self.yazici.isOpened():
                self.yol = self.yol.with_suffix(".avi")
                print("mp4 yazıcı açılamadı; MJPG .avi deneniyor:", self.yol, flush=True)
                self.yazici = cv2.VideoWriter(str(self.yol), cv2.VideoWriter_fourcc(*"MJPG"), self.fps, self.boyut)
            if not self.yazici.isOpened():
                raise SystemExit("video yazıcı açılamadı (kartın OpenCV'sinde kodlayıcı yok olabilir)")
            self.t0 = time.perf_counter()
        g = goruntu[:self.boyut[1], :self.boyut[0]]
        hedef = int((time.perf_counter() - self.t0) * self.fps) + 1
        while self.n < hedef:
            self.yazici.write(g)
            self.n += 1

    def kapat(self):
        if self.yazici is not None:
            self.yazici.release()
            print(f"kayıt: {self.yol}  {self.n} kare, {self.n / self.fps:.1f} sn", flush=True)


class Yayin:
    """Kart ekransız olduğu için MJPEG yayını: aynı ağdaki bilgisayarda http://<kart-adresi>:<port>/"""
    jpeg = b""
    kilit = threading.Lock()
    dur = False

    class Isleyici(BaseHTTPRequestHandler):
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
                while not Yayin.dur:
                    with Yayin.kilit:
                        veri = Yayin.jpeg
                    if veri:
                        self.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(veri)).encode() + b"\r\n\r\n" + veri + b"\r\n")
                    time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    @classmethod
    def baslat(cls, port):
        sunucu = ThreadingHTTPServer(("0.0.0.0", port), cls.Isleyici)
        threading.Thread(target=sunucu.serve_forever, daemon=True).start()
        print(f"yayın: http://<kart-adresi>:{port}/", flush=True)
        return sunucu

    @classmethod
    def gonder(cls, goruntu):
        tamam, tampon = cv2.imencode(".jpg", goruntu, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if tamam:
            with cls.kilit:
                cls.jpeg = tampon.tobytes()


class Olcum:
    """Süre istatistikleri. İlk `isinma` kare sayılmaz (ilk çıkarımlar yavaş olur)."""
    ALANLAR = ("toplam_ms", "on_isleme_ms", "model_ms", "son_isleme_ms", "gecikme_ms", "kare_arasi_ms")

    def __init__(self, isinma=3):
        self.isinma, self.n = isinma, 0
        self.veri = {a: [] for a in self.ALANLAR}
        self.cikarim = self.tespit = self.atlanan = 0
        self.t_ilk = self.t_son = None

    def ekle(self, sure, gecikme_ms, n_tespit, atlanan):
        simdi = time.perf_counter()
        self.n += 1
        self.cikarim += sure["cikarim"]
        if self.n <= self.isinma:
            self.t_son = simdi
            return
        if self.t_ilk is None:
            self.t_ilk = self.t_son if self.t_son is not None else simdi
        for a in ("toplam_ms", "on_isleme_ms", "model_ms", "son_isleme_ms"):
            self.veri[a].append(sure[a])
        self.veri["gecikme_ms"].append(gecikme_ms)
        if self.t_son is not None:
            self.veri["kare_arasi_ms"].append((simdi - self.t_son) * 1e3)
        self.t_son = simdi
        self.tespit += n_tespit
        self.atlanan += atlanan

    def yuzdelik(self, alan, q):
        v = self.veri[alan]
        return float(np.percentile(v, q)) if v else float("nan")

    def fps(self):
        v = self.veri["kare_arasi_ms"]
        return 1000.0 / float(np.mean(v)) if v else 0.0

    def ozet(self):
        o = {"olculen_kare": len(self.veri["toplam_ms"]), "isinma_kare": self.isinma, "fps": round(self.fps(), 2),
             "toplam_cikarim": self.cikarim, "atlanan_kamera_karesi": self.atlanan,
             "kare_basina_tespit": round(self.tespit / max(1, len(self.veri["toplam_ms"])), 2)}
        for a in self.ALANLAR:
            o[a] = {"p50": round(self.yuzdelik(a, 50), 1), "p95": round(self.yuzdelik(a, 95), 1),
                    "ort": round(float(np.mean(self.veri[a])), 1) if self.veri[a] else float("nan")}
        return o


def akis(s):
    """Üreteç: her işlenen kare için bir sözlük verir. demo_kaydet.py de bunu kullanır."""
    if s.esik is None:  # Z3 açıkken önsele uyan kutunun kararı 2x2 @0,25 ile aynı kalsın: p >= 0,25 <=> p^0,7 >= 0,25^0,7
        s.esik = Z3_CIKIS_ESIGI if s.mod == "2x2+z3" else 0.25
    print(f"çıkış eşiği: {s.esik:.3f}", flush=True)
    tes = Tespit(s.model, s.artifacts, s.cihaz, s.oturum, s.ortusme)
    yer = "HIZLANDIRICI (TIDL)" if tes.hizlandirici else "CPU"
    print(f"model: {s.model}\n  ağırlık: {tes.kaynak_agirlik}  uç: {tes.uc}  giriş: {tes.gen}x{tes.yuk} {tes.giris_bicimi}"
          f"\n  sağlayıcılar: {tes.saglayicilar}\n  ÇALIŞMA YERİ: {yer}", flush=True)
    if not tes.hizlandirici:
        print("  UYARI: hızlandırıcı YOK, CPU'da çalışıyor. Kartta bu satırı görüyorsan --artifacts yolunu, "
              "`source /opt/t3-edgeai-env` ve root yetkisini denetle.", flush=True)
    kaynak = kaynak_ac(s)
    son = SonKare(kaynak) if kaynak.canli else None
    olc = Olcum(s.isinma)
    bas = time.perf_counter()
    ilk = True
    try:
        while True:
            if son is not None:
                tamam, kare, t_yak, atlanan = son.oku()
            else:
                tamam, kare = kaynak.oku()
                t_yak, atlanan = time.perf_counter(), 0
            if not tamam or kare is None:
                print("kaynak bitti ya da kare gelmedi", flush=True)
                if olc.n == 0 and s.kaynak.startswith("imx219"):
                    print("  HİÇ KARE GELMEDİ: kamera modu ile boru biçimi uyuşmuyor olabilir. Denetle: "
                          "sudo python3 kamera_dogrula.py --mod-kur 3280x2464 ; betiğin yazdığı boru komutunu elle "
                          "gst-launch-1.0 ile çalıştır.", flush=True)
                break
            ham_boyut = kare.shape[1], kare.shape[0]
            kare = kirp_169(kare, s.kirp, s.kirp_kaydir)
            h, w = kare.shape[:2]
            if ilk:
                ilk = False
                hucre = pencereler(w, h, 2, s.ortusme)[0]
                hw, hh = hucre[2] - hucre[0], hucre[3] - hucre[1]
                o_tam, o_huc = min(tes.yuk / h, tes.gen / w), min(tes.yuk / hh, tes.gen / hw)
                print(f"kaynak karesi: {ham_boyut[0]}x{ham_boyut[1]} -> işlenen: {w}x{h} | tam kare ölçeği {o_tam:.3f} | "
                      f"2x2 hücre {hw}x{hh}, ölçek {o_huc:.3f}", flush=True)
                if s.mod in ("2x2", "z14", "2x2+z3") and o_huc > 1.0:
                    print(f"  UYARI: hücre BÜYÜTÜLÜYOR (ölçek {o_huc:.2f} > 1). Kare 3280 değil; 2x2 yeni piksel bilgisi "
                          "getirmez, ölçümlerdeki kazanç beklenmemeli.", flush=True)
                if w < 3000:
                    print("  UYARI: kare genişliği 3280 değil. Kamera modunu kamera_dogrula.py ile denetle.", flush=True)
            kutular, puanlar, siniflar, sure, (tuval, oran, sol, ust) = tes.tespit(kare, s.mod, s.esik)
            t_bitti = time.perf_counter()
            olc.ekle(sure, (t_bitti - t_yak) * 1e3, len(kutular), atlanan)
            yh, yw = int(round(h * oran)), int(round(w * oran))
            yield {"tuval": tuval, "kirpim": (ust, ust + yh, sol, sol + yw), "oran": oran, "kutular": kutular,
                   "puanlar": puanlar, "siniflar": siniflar, "sure": sure, "olcum": olc, "yer": yer,
                   "kaynak_fps": son.kaynak_fps() if son is not None else 0.0, "gecen_sn": t_bitti - bas,
                   "kare_boyutu": (w, h)}
            if (s.kare and olc.n >= s.kare) or (s.sure and time.perf_counter() - bas >= s.sure):
                break
    finally:
        kaynak.kapat()


def goruntu_hazirla(d, satirlar):
    y0, y1, x0, x1 = d["kirpim"]
    g = d["tuval"][y0:y1, x0:x1].copy()
    return ciz(g, d["kutular"], d["puanlar"], d["siniflar"], d["oran"], satirlar)


def bilgi_satiri(d, mod):
    o = d["olcum"]
    insan, tasit = int((d["siniflar"] == 1).sum()), int((d["siniflar"] == 0).sum())
    return (f"{d['yer']} | {mod} {d['sure']['cikarim']} cikarim | {o.fps():4.1f} fps | "
            f"model {d['sure']['model_ms']:.0f} ms | insan {insan} tasit {tasit} | {time.strftime('%H:%M:%S')}")


def arguman_ayristirici():
    a = argparse.ArgumentParser(description="Gözcü canlı tespit: tam kare + 2x2 hücre (KARTTA DENENMEDİ)")
    a.add_argument("--model", default=str(KOK / "model" / "model.onnx"), help="ham6 ONNX (float ya da uint8 girişli, yığın 1)")
    a.add_argument("--artifacts", "--yapitlar", default=str(KOK / "model" / "yapitlar"),
                   help="TIDL yapıt klasörü (bu ONNX için derlenmiş). Yoksa CPU.")
    a.add_argument("--kaynak", default="imx219-ham", help="sahte | resim | video | N | gst:... | boru:... | imx219-ham | imx219-isp")
    a.add_argument("--kip", "--mod", dest="mod", choices=("tam", "2x2", "z14", "2x2+z3"), default="2x2",
                   help="tam: 1 çıkarım; 2x2: tam kare + 4 hücre = 5 çıkarım (varsayılan); "
                        "z14: tam kare + sahne seçicinin gerekli gördüğü hücreler (sabit kamera; kamera oynarsa yeniden başlat; "
                        "denendi, tutmadı; önerilmez); "
                        "2x2+z3: 2x2 + boy haritası, 5 çıkarım (sabit kamera; kamera oynarsa yeniden başlat)")
    a.add_argument("--kaydet", default=None, help="çizilmiş görüntüyü mp4 olarak yaz (var olanın üzerine yazmaz)")
    a.add_argument("--cihaz", choices=("oto", "tidl", "cpu"), default="oto")
    a.add_argument("--esik", type=float, default=None,
                   help="çıkış (gösterim) eşiği; verilmezse 0,250, --kip 2x2+z3 için insanda 0,25^0,7 ≈ 0,379 (docs/z3_kucultme.md, EK v9.23a, varsayılan değer, öneri değildir)")
    a.add_argument("--ortusme", type=float, default=0.2, help="2x2 hücre örtüşmesi (ölçümlerde 0,2 kullanıldı)")
    a.add_argument("--oturum", type=int, default=1, help="2: iki oturum, core_number 1 ve 2 (DOĞRULANMADI)")
    a.add_argument("--genislik", type=int, default=0, help="kamera/boru kare genişliği (imx219-*: varsayılan 3280)")
    a.add_argument("--yukseklik", type=int, default=0, help="kamera/boru kare yüksekliği (imx219-*: varsayılan 2464)")
    a.add_argument("--bicim", choices=("bgr", "nv12", "rggb8", "rggb16"), default="bgr", help="boru: kaynağının ham biçimi")
    a.add_argument("--aygit", default="/dev/video-imx219-cam0", help="imx219-* için video aygıtı (T3 belgesindeki ad)")
    a.add_argument("--altaygit", default="/dev/v4l-imx219-subdev0", help="imx219-isp için sensör alt aygıtı")
    a.add_argument("--sensor-modu", choices=("kur", "yok"), default="kur", help="imx219-*: akıştan önce media-ctl ile "
                   "sensör+CSI zincirini --genislik x --yukseklik (3280x2464) moduna kur ve denetle; yok: atla")
    a.add_argument("--media", default=None, help="imx219-*: media aygıtı (varsayılan: /dev/media* içinde imx219 ara)")
    a.add_argument("--wb-yok", action="store_true", help="ham Bayer'de beyaz dengesi + gama düzeltmesini kapat")
    a.add_argument("--kirp", choices=("oto", "169", "yok"), default="oto", help="4:3 kareyi 16:9'a kırp (3280x2464 -> 3280x1845)")
    a.add_argument("--kirp-kaydir", type=float, default=0.5, help="16:9 kırpımın dikey yeri: 0 üst, 0.5 orta, 1 alt")
    a.add_argument("--kare", type=int, default=0, help="en çok kaç kare (0: sınırsız)")
    a.add_argument("--sure", type=float, default=0, help="en çok kaç saniye (0: sınırsız)")
    a.add_argument("--isinma", type=int, default=3, help="istatistiğe katılmayan ilk kare sayısı")
    a.add_argument("--port", type=int, default=0, help="MJPEG yayın kapısı (0: kapalı; kartta 8080 öner)")
    a.add_argument("--video-fps", type=float, default=15.0, help="--kaydet dosyasının kare hızı")
    a.add_argument("--ozet", default=None, help="süre özetini bu JSON dosyasına da yaz")
    a.add_argument("--yaz-her", type=float, default=2.0, help="kaç saniyede bir durum satırı yazılsın")
    return a


def ozet_yaz(d, s, ek=None):
    if d is None:
        print("hiç kare işlenmedi")
        return None
    o = d["olcum"].ozet()
    o.update({"KARTTA_DENENMEDI_NOTU": "Bu sayılar hangi makinede alındıysa oraya aittir; 'calisma_yeri' alanına bak.",
              "calisma_yeri": d["yer"], "mod": s.mod, "kare_boyutu": list(d["kare_boyutu"]), "model": str(s.model),
              "artifacts": s.artifacts, "kaynak": s.kaynak, "esik": s.esik, "kaynak_fps": round(d["kaynak_fps"], 2),
              "gecikme_tanimi": "gecikme_ms = karenin Python'a ulaştığı andan tespit sonucuna kadar. Sensör pozlaması, "
                                "ISP, boru ve ekrana çizim süresi DAHİL DEĞİL (uçtan uca gecikme değildir)."})
    o.update(ek or {})
    print("\n=== ÖZET ===\n" + json.dumps(o, indent=1, ensure_ascii=False), flush=True)
    if s.ozet:
        yol = Path(s.ozet)
        if yol.exists():
            yol = yol.with_name(f"{yol.stem}_{time.strftime('%Y%m%d_%H%M%S')}{yol.suffix}")
        yol.write_text(json.dumps(o, indent=1, ensure_ascii=False), encoding="utf-8")
        print("özet dosyası:", yol)
    return o


def main():
    s = arguman_ayristirici().parse_args()
    kayit = Kaydedici(s.kaydet, s.video_fps) if s.kaydet else None
    if s.port:
        Yayin.baslat(s.port)
    son_yazi, d = 0.0, None
    try:
        for d in akis(s):
            if kayit or s.port:
                g = goruntu_hazirla(d, [bilgi_satiri(d, s.mod)])
                if kayit:
                    kayit.yaz(g)
                if s.port:
                    Yayin.gonder(g)
            if time.perf_counter() - son_yazi >= s.yaz_her:
                son_yazi = time.perf_counter()
                o = d["olcum"]
                print(f"kare {o.n:5d} | {o.fps():5.2f} fps | toplam p50 {o.yuzdelik('toplam_ms', 50):7.1f} p95 "
                      f"{o.yuzdelik('toplam_ms', 95):7.1f} ms | model {d['sure']['model_ms']:7.1f} ms | gecikme p95 "
                      f"{o.yuzdelik('gecikme_ms', 95):7.1f} ms | tespit {len(d['kutular']):3d} | kaynak "
                      f"{d['kaynak_fps']:.1f} fps", flush=True)
    except KeyboardInterrupt:
        print("durduruldu (Ctrl+C)")
    finally:
        Yayin.dur = True
        if kayit:
            kayit.kapat()
    ozet_yaz(d, s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
