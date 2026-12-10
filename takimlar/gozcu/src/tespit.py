"""İHA görüntüsünde insan ve taşıt tespiti: ön işleme, çıkarım ve kutu çözme.

Bağımlılık: numpy, onnxruntime, opencv (cv2). Ultralytics ya da PyTorch gerekmez.

Model, başın yalnız evrişim çıktılarını verir (altı tensör): her ölçek (adım 8, 16, 32) için
  kutu  (1, 4, Y, G): ızgara hücresinin merkezinden sol, üst, sağ, alt kenara uzaklık (ızgara birimi)
  sinif (1, nc, Y, G): sigmoid öncesi sınıf puanı
Kutu çözme, sigmoid ve seçim burada, CPU'da numpy ile yapılır; böylece hızlandırıcıya verilen
grafikte TopK, GatherElements gibi hızlandırıcının desteklemediği işleçler bulunmaz.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

try:
    import cv2
except ImportError:  # kartta opencv yoksa requirements.txt ile kurulur
    cv2 = None

DOLGU = 114


def harf_kutusu(bgr: np.ndarray, yuk: int, gen: int):
    """En-boy oranını koruyarak (yuk, gen) boyutuna sığdırır, kalan yeri gri doldurur."""
    h, w = bgr.shape[:2]
    oran = min(yuk / h, gen / w)
    yw, yh = int(round(w * oran)), int(round(h * oran))
    # Küçültmede INTER_AREA: büyük kareden (4K/3280) inerken ince ayrıntıyı (uzak insan) korur.
    # Okutama TEST 578 karede insan AP 0.696 -> 0.753 (10 videonun 10'unda artış).
    yontem = cv2.INTER_AREA if oran < 1 else cv2.INTER_LINEAR
    kucuk = cv2.resize(bgr, (yw, yh), interpolation=yontem) if (yw, yh) != (w, h) else bgr
    sol = int(round((gen - yw) / 2 - 0.1))
    ust = int(round((yuk - yh) / 2 - 0.1))
    tuval = np.full((yuk, gen, 3), DOLGU, np.uint8)
    tuval[ust:ust + yh, sol:sol + yw] = kucuk
    return tuval, oran, sol, ust


def tensore(tuval_bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 (Y, G, 3) -> RGB float32 (1, 3, Y, G), 0-1 aralığı."""
    rgb = tuval_bgr[:, :, ::-1].transpose(2, 0, 1)
    return np.ascontiguousarray(rgb, dtype=np.float32)[None] / 255.0


def coz(ciktilar, adimlar, esik: float):
    """Altı ham tensörden eşik üstündeki adayları çözer.

    Döndürür: kutular (N, 4) x1, y1, x2, y2 (ağ girişi pikseli), puanlar (N,), siniflar (N,)
    """
    alt_sinir = math.log(esik / (1.0 - esik))  # sigmoid(x) >= esik  <=>  x >= logit(esik)
    kutular, puanlar, siniflar = [], [], []
    for i, adim in enumerate(adimlar):
        kutu = np.asarray(ciktilar[2 * i], dtype=np.float32)[0]       # (4, Y, G)
        sinif = np.asarray(ciktilar[2 * i + 1], dtype=np.float32)[0]  # (nc, Y, G)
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


def bastir(kutular, puanlar, siniflar, iou_esigi: float = 0.7, en_cok: int = 300):
    """Sınıf bazında örtüşen kutuları bastırır (NMS). Yalnız bire-çok başlı model için gerekir."""
    if len(kutular) == 0:
        return np.zeros((0,), np.int64)
    kaydirma = siniflar[:, None].astype(np.float32) * 8192.0  # sınıfları ayrı tutmak için öteleme
    k = kutular + kaydirma
    if cv2 is not None and hasattr(cv2, "dnn") and hasattr(cv2.dnn, "NMSBoxes"):
        # OpenCV'nin C++ bastırması; aşağıdaki numpy döngüsüyle aynı kuralı uygular, CPU'da çok daha hızlıdır
        xywh = np.concatenate([k[:, :2], k[:, 2:] - k[:, :2]], axis=1).astype(np.float64)
        kalan = cv2.dnn.NMSBoxes(xywh.tolist(), puanlar.astype(np.float64).tolist(), 0.0, float(iou_esigi))
        return np.asarray(kalan, np.int64).reshape(-1)[:en_cok]
    alan = (k[:, 2] - k[:, 0]) * (k[:, 3] - k[:, 1])
    sira = np.argsort(-puanlar, kind="stable")
    kalan = []
    while sira.size and len(kalan) < en_cok:
        i = sira[0]
        kalan.append(i)
        if sira.size == 1:
            break
        diger = sira[1:]
        gx1 = np.maximum(k[i, 0], k[diger, 0])
        gy1 = np.maximum(k[i, 1], k[diger, 1])
        gx2 = np.minimum(k[i, 2], k[diger, 2])
        gy2 = np.minimum(k[i, 3], k[diger, 3])
        kesisim = np.clip(gx2 - gx1, 0, None) * np.clip(gy2 - gy1, 0, None)
        iou = kesisim / (alan[i] + alan[diger] - kesisim + 1e-9)
        sira = diger[iou <= iou_esigi]
    return np.asarray(kalan, np.int64)


class Tespitci:
    """ONNX Runtime oturumu. Kartta TIDL hızlandırıcısını, bilgisayarda CPU'yu kullanır."""

    def __init__(self, model_yolu: str, yapit_dizini: str | None = None, cihaz: str = "oto", parca: int = 0,
                 ortusme: float = 0.2):
        """parca: 0 ya da 1 yalnız tam kare; n >= 2 tam kareye ek olarak n x n örtüşen parça (uzak, küçük insanlar için)."""
        import onnxruntime as ort

        self.parca, self.ortusme = int(parca), float(ortusme)

        mevcut = ort.get_available_providers()
        secenek = ort.SessionOptions()
        secenek.log_severity_level = 3
        tidl = cihaz in ("oto", "tidl") and "TIDLExecutionProvider" in mevcut and bool(yapit_dizini)
        if cihaz == "tidl" and not tidl:
            raise RuntimeError("TIDL istendi ama TIDLExecutionProvider ya da derlenmiş yapıt klasörü yok")
        if tidl:
            # [KART GELİNCE] seçenek adları edgeai-tidl-tools 11.0 örneğiyle karşılaştırılacak
            tidl_secenek = {
                "tidl_tools_path": os.environ.get("TIDL_TOOLS_PATH", ""),
                "artifacts_folder": yapit_dizini,
                "debug_level": 0,
            }
            self.oturum = ort.InferenceSession(
                model_yolu, sess_options=secenek,
                providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                provider_options=[tidl_secenek, {}])
        else:
            self.oturum = ort.InferenceSession(model_yolu, sess_options=secenek,
                                               providers=["CPUExecutionProvider"])
        self.saglayicilar = self.oturum.get_providers()
        self.hizlandirici = "TIDLExecutionProvider" in self.saglayicilar
        giris = self.oturum.get_inputs()[0]
        self.giris_adi = giris.name
        self.yuk, self.gen = int(giris.shape[2]), int(giris.shape[3])
        ust = self.oturum.get_modelmeta().custom_metadata_map
        self.adimlar = json.loads(ust.get("adimlar", "[8, 16, 32]"))
        self.siniflar = {int(k): v for k, v in json.loads(ust.get("siniflar", '{"0": "tasit", "1": "insan"}')).items()}
        self.bire_cok = json.loads(ust.get("uc", '"ham6"')) == "ham6m"  # bire-çok baş: NMS gerekir
        self.cikis_adlari = [c.name for c in self.oturum.get_outputs()]

    def calistir(self, tensor: np.ndarray):
        return self.oturum.run(self.cikis_adlari, {self.giris_adi: tensor})

    def _parca_pencereleri(self, w: int, h: int):
        """n x n örtüşen parça: (x0, y0, x1, y1). Komşu parçalar 'ortusme' oranında üst üste biner."""
        n, o = self.parca, self.ortusme
        pw, ph = w / (n - (n - 1) * o), h / (n - (n - 1) * o)
        for i in range(n):
            for j in range(n):
                x0, y0 = int(round(j * pw * (1 - o))), int(round(i * ph * (1 - o)))
                yield x0, y0, min(w, int(round(x0 + pw))), min(h, int(round(y0 + ph)))

    def _tek_pencere(self, bgr: np.ndarray, esik: float):
        tuval, oran, sol, ust = harf_kutusu(bgr, self.yuk, self.gen)
        kutular, puanlar, siniflar = coz(self.calistir(tensore(tuval)), self.adimlar, esik)
        if len(kutular):
            kutular[:, [0, 2]] = (kutular[:, [0, 2]] - sol) / oran
            kutular[:, [1, 3]] = (kutular[:, [1, 3]] - ust) / oran
        return kutular, puanlar, siniflar

    def _parcali_tespit(self, bgr, esik, en_cok, on_sinir, iou_esigi=0.5, kenar=2.0):
        """Tam kare + n x n parça; parça kenarına değen (kesilmiş) kutular atılır, kalanlar NMS ile birleşir."""
        t0 = time.perf_counter()
        h, w = bgr.shape[:2]
        parcalar = [self._tek_pencere(bgr, esik)]
        for x0, y0, x1, y1 in self._parca_pencereleri(w, h):
            k, p, s = self._tek_pencere(bgr[y0:y1, x0:x1], esik)
            if len(k):
                k[:, [0, 2]] += x0
                k[:, [1, 3]] += y0
                ic = (((k[:, 0] > x0 + kenar) | (x0 == 0)) & ((k[:, 2] < x1 - kenar) | (x1 == w)) &
                      ((k[:, 1] > y0 + kenar) | (y0 == 0)) & ((k[:, 3] < y1 - kenar) | (y1 == h)))
                k, p, s = k[ic], p[ic], s[ic]
            parcalar.append((k, p, s))
        kutular = np.concatenate([k for k, _, _ in parcalar])
        puanlar = np.concatenate([p for _, p, _ in parcalar])
        siniflar = np.concatenate([s for _, _, s in parcalar])
        if len(puanlar) > on_sinir:
            ilk = np.argpartition(-puanlar, on_sinir)[:on_sinir]
            kutular, puanlar, siniflar = kutular[ilk], puanlar[ilk], siniflar[ilk]
        sec = bastir(kutular, puanlar, siniflar, iou_esigi, en_cok)
        kutular, puanlar, siniflar = kutular[sec], puanlar[sec], siniflar[sec]
        if len(kutular):
            kutular[:, [0, 2]] = np.clip(kutular[:, [0, 2]], 0, w)
            kutular[:, [1, 3]] = np.clip(kutular[:, [1, 3]], 0, h)
        t = (time.perf_counter() - t0) * 1e3
        # parçalı modda ön/son işleme model çağrılarıyla iç içe; tamamı toplam süreye yazılır
        return kutular, puanlar, siniflar, {"on_isleme_ms": 0.0, "model_ms": t, "son_isleme_ms": 0.0, "toplam_ms": t}

    def tespit(self, bgr: np.ndarray, esik: float = 0.25, en_cok: int = 300, iou_esigi: float = 0.7,
               on_sinir: int = 2000):
        """Bir kare için tespit. Döndürür: (kutular Nx4 özgün piksel, puanlar, siniflar, süreler sözlüğü)."""
        if self.parca >= 2:
            return self._parcali_tespit(bgr, esik, en_cok, max(on_sinir, 3000))
        t0 = time.perf_counter()
        tuval, oran, sol, ust = harf_kutusu(bgr, self.yuk, self.gen)
        tensor = tensore(tuval)
        t1 = time.perf_counter()
        ciktilar = self.calistir(tensor)
        t2 = time.perf_counter()
        kutular, puanlar, siniflar = coz(ciktilar, self.adimlar, esik)
        if self.bire_cok:
            if len(puanlar) > on_sinir:  # bastırmadan önce en yüksek puanlı adaylarla sınırla (CPU süresi için)
                ilk = np.argpartition(-puanlar, on_sinir)[:on_sinir]
                kutular, puanlar, siniflar = kutular[ilk], puanlar[ilk], siniflar[ilk]
            sec = bastir(kutular, puanlar, siniflar, iou_esigi, en_cok)
        else:
            sec = np.argsort(-puanlar, kind="stable")[:en_cok]
        kutular, puanlar, siniflar = kutular[sec], puanlar[sec], siniflar[sec]
        if len(kutular):
            h, w = bgr.shape[:2]
            kutular[:, [0, 2]] = np.clip((kutular[:, [0, 2]] - sol) / oran, 0, w)
            kutular[:, [1, 3]] = np.clip((kutular[:, [1, 3]] - ust) / oran, 0, h)
        t3 = time.perf_counter()
        sure = {"on_isleme_ms": (t1 - t0) * 1e3, "model_ms": (t2 - t1) * 1e3, "son_isleme_ms": (t3 - t2) * 1e3,
                "toplam_ms": (t3 - t0) * 1e3}
        return kutular, puanlar, siniflar, sure
