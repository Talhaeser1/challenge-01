"""İHA görüntüsünde insan ve taşıt tespiti: ön işleme, çıkarım ve kutu çözme.

Bağımlılık: numpy, onnxruntime ve görüntü okuma/küçültme için opencv (cv2) ya da yedek olarak Pillow. Ultralytics ya da
PyTorch gerekmez. cv2 yoksa (ya da GOZCU_CV2=0 ise) Pillow yolu kullanılır: okuma Image.open, küçültme BOX (alan
ortalaması), büyütme BILINEAR, NMS numpy; çıktı farkı README'de (Model → OpenCV olmadan) ölçülerek yazılıdır.

TIDL: cihaz "oto" iken TIDL oturumu açılamazsa (onnxruntime'da TIDLExecutionProvider yok, yapıt klasörü yok,
yapıt klasöründeki model_ozeti.json model dosyasının SHA256'sıyla tutmuyor ya da oturum hata veriyor) stderr'e nedeni
yazılır ve CPU oturumu açılır. Oturum açılınca sabit bir girişle ilk çıkarım (duman testi) yapılır; istisna, şekil
uyuşmazlığı, NaN/sonsuz ya da tümü sıfır çıktı olursa da aynı şekilde CPU'ya düşülür. cihaz "tidl" iken aynı durumlar
hata verir.

Model, başın yalnız evrişim çıktılarını verir (altı tensör): her ölçek (adım 8, 16, 32) için
  kutu  (1, 4, Y, G): ızgara hücresinin merkezinden sol, üst, sağ, alt kenara uzaklık (ızgara birimi)
  sinif (1, nc, Y, G): sigmoid öncesi sınıf puanı
Kutu çözme, sigmoid ve seçim burada, CPU'da numpy ile yapılır; böylece hızlandırıcıya verilen
grafikte TopK, GatherElements gibi hızlandırıcının desteklemediği işleçler bulunmaz.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import threading
import time

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

cv2 = None
if os.environ.get("GOZCU_CV2", "1") != "0":  # GOZCU_CV2=0: cv2 kurulu olsa da Pillow yedek yolunu sına
    try:
        import cv2
    except ImportError:  # kart imajında opencv yoksa Pillow yolu kullanılır
        cv2 = None
try:
    from PIL import Image
except ImportError:
    Image = None

from sahne_secici import SahneSecici  # noqa: E402  (aynı klasör)
from boy_haritasi import BoyHaritasi  # noqa: E402  (aynı klasör)

DOLGU = 114
KIPLER = ("tam", "2x2", "z14", "2x2+z3")
OZET_ADI = "model_ozeti.json"  # yapıt klasöründe; training/derle_tidl.py yazar


def goruntu_kutuphanesi() -> str:
    """Görüntü okuma/küçültmede kullanılan kütüphane: "cv2" ya da "pillow"."""
    if cv2 is not None:
        return "cv2"
    if Image is not None:
        return "pillow"
    raise ImportError("Görüntü okumak için opencv (cv2) ya da Pillow gerekir; ikisi de kurulu değil "
                      "(requirements.txt'teki açıklamaya bakın)")


def goruntu_oku(yol) -> np.ndarray | None:
    """Görüntüyü BGR uint8 (Y, G, 3) olarak okur; okunamazsa None (cv2.imread gibi)."""
    if goruntu_kutuphanesi() == "cv2":
        return cv2.imread(str(yol))
    try:
        with Image.open(str(yol)) as resim:
            rgb = np.asarray(resim.convert("RGB"))
    except OSError:
        return None
    return np.ascontiguousarray(rgb[:, :, ::-1])


def _boyutlandir(bgr: np.ndarray, yw: int, yh: int, kucult: bool) -> np.ndarray:
    """Küçültmede INTER_AREA (Pillow: BOX), büyütmede INTER_LINEAR (Pillow: BILINEAR)."""
    if goruntu_kutuphanesi() == "cv2":
        return cv2.resize(bgr, (yw, yh), interpolation=cv2.INTER_AREA if kucult else cv2.INTER_LINEAR)
    ornekleme = getattr(Image, "Resampling", Image)
    yontem = ornekleme.BOX if kucult else ornekleme.BILINEAR
    return np.asarray(Image.fromarray(np.ascontiguousarray(bgr)).resize((yw, yh), yontem))


def dosya_sha256(yol) -> str:
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for parca in iter(lambda: f.read(1 << 20), b""):
            h.update(parca)
    return h.hexdigest()


def yapit_uyumu(model_yolu, yapit_dizini) -> str | None:
    """Yapıt klasöründeki model_ozeti.json'u model dosyasıyla karşılaştırır. None: uyumlu; metin: neden kullanılamaz."""
    ozet_yolu = Path(yapit_dizini) / OZET_ADI
    if not ozet_yolu.is_file():
        return (f"yapıt klasöründe {OZET_ADI} yok; yapıtın bu model için derlendiği denetlenemedi "
                "(training/derle_tidl.py bu dosyayı yazar)")
    try:
        ozet = json.loads(ozet_yolu.read_text(encoding="utf-8"))
    except (OSError, ValueError) as hata:
        return f"{OZET_ADI} okunamadı: {hata}"
    kabul = {ozet.get("onnx_sha256"), ozet.get("onnx_sha256_derleme_oncesi")} - {None, ""}
    sha = dosya_sha256(model_yolu)
    if sha not in kabul:
        return (f"model-yapıt uyuşmazlığı: {Path(model_yolu).name} SHA256 {sha[:16]}..., yapıtlar "
                f"{ozet.get('onnx_ad', '?')} için derlenmiş ({', '.join(sorted(k[:16] for k in kabul)) or 'özet yok'}...)")
    return None


def _duman_girisi(oturum) -> np.ndarray:
    """Duman testinin sabit girişi: gri dolgu + tohum 0 gürültü; 8 bit girişli derlemede uint8."""
    giris = oturum.get_inputs()[0]
    yuk, gen = int(giris.shape[2]), int(giris.shape[3])
    x = np.full((1, 3, yuk, gen), DOLGU / 255.0, np.float32)
    x += np.random.default_rng(0).random(x.shape, dtype=np.float32) * 0.1
    if giris.type == "tensor(uint8)":  # 8 bit girişli derleme
        x = np.round(x * 255).astype(np.uint8)
    return x


def oturum_farki(birinci, ikinci) -> str | None:
    """İki oturumu duman testi girişiyle çalıştırır. None: çıktılar bit bit aynı; metin: neden aynı sayılmadı.
    İkinci C7x çekirdeğinin oturumu ancak birinciyle aynı çıktıyı veriyorsa kullanılır (pencerelerin hangi çekirdekte
    çalıştığı sonucu değiştirmemeli)."""
    try:
        giris = birinci.get_inputs()[0]
        adlar = [c.name for c in birinci.get_outputs()]
        x = _duman_girisi(birinci)
        a, b = birinci.run(adlar, {giris.name: x}), ikinci.run(adlar, {giris.name: x})
    except Exception as hata:  # noqa: BLE001
        return f"karşılaştırma çıkarımı hata verdi: {type(hata).__name__}: {hata}"
    for ad, ca, cb in zip(adlar, a, b):
        if not np.array_equal(np.asarray(ca), np.asarray(cb)):
            return f"iki oturumun {ad} çıktısı aynı girişte farklı"
    return None


def _tidl_oturumu_ac(ort, model_yolu, secenek, tidl_secenek):
    """TIDL oturumu açar ve duman testinden geçirir. Döndürür: (oturum, None) ya da (None, neden)."""
    try:
        oturum = ort.InferenceSession(
            model_yolu, sess_options=secenek,
            providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
            provider_options=[tidl_secenek, {}])
        if "TIDLExecutionProvider" not in oturum.get_providers():
            return None, f"oturum açıldı ama TIDLExecutionProvider etkin değil ({oturum.get_providers()})"
        neden = duman_testi(oturum)  # ilk çıkarım: istisna / NaN / şekil / tümü sıfır
        if neden is not None:
            return None, f"TIDL duman testi geçmedi: {neden}"
        return oturum, None
    except Exception as hata:  # noqa: BLE001  (kütüphane/yapıt hatası düşüşle karşılanır)
        return None, f"TIDL oturumu açılamadı: {type(hata).__name__}: {hata}"


def _birlesik_sure(araliklar) -> float:
    """(başlangıç, bitiş) aralıklarının birleşiminin uzunluğu (sn): en az bir aralığın açık olduğu duvar saati süresi."""
    toplam, son = 0.0, None
    for bas, bit in sorted(araliklar):
        if son is None or bas > son:
            toplam += bit - bas
            son = bit
        elif bit > son:
            toplam += bit - son
            son = bit
    return toplam


def duman_testi(oturum) -> str | None:
    """TIDL oturumu açıldıktan hemen sonra ilk çıkarım: sabit bir girişle (gri dolgu + tohum 0 gürültü) bir kez çalıştırır.
    None: çıktı sağlam; metin: neden kullanılamaz. Denetlenen: istisna, çıktı sayısı, modelde sabit yazılı boyutlarla
    şekil uyuşmazlığı, NaN/sonsuz değer, tüm çıktıların sıfır olması. CPU çıktısıyla sayısal fark denetlenmez (8 bit
    kayıp için eşik kartta ölçülmedi). TIDL'nin süreci çökertmesi (ör. bölütleme hatası) Python'da yakalanamaz."""
    try:
        giris = oturum.get_inputs()[0]
        x = _duman_girisi(oturum)
        tanim = oturum.get_outputs()
        cikti = oturum.run([c.name for c in tanim], {giris.name: x})
    except Exception as hata:  # noqa: BLE001  (TIDL çalışma hatası CPU'ya düşüşle karşılanır)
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


def harf_kutusu(bgr: np.ndarray, yuk: int, gen: int):
    """En-boy oranını koruyarak (yuk, gen) boyutuna sığdırır, kalan yeri gri doldurur."""
    h, w = bgr.shape[:2]
    oran = min(yuk / h, gen / w)
    yw, yh = int(round(w * oran)), int(round(h * oran))
    # Küçültmede INTER_AREA: büyük kareden (4K/3280) inerken ince ayrıntıyı (uzak insan) korur.
    # Okutama TEST 578 karede insan AP 0.696 -> 0.753 (10 videonun 10'unda artış).
    kucuk = _boyutlandir(bgr, yw, yh, oran < 1) if (yw, yh) != (w, h) else bgr
    sol = int(round((gen - yw) / 2 - 0.1))
    ust = int(round((yuk - yh) / 2 - 0.1))
    tuval = np.full((yuk, gen, 3), DOLGU, np.uint8)
    tuval[ust:ust + yh, sol:sol + yw] = kucuk
    return tuval, oran, sol, ust


def tensore(tuval_bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 (Y, G, 3) -> RGB float32 (1, 3, Y, G), 0-1 aralığı."""
    if cv2 is not None:
        # Kanal ayırma + yerinde bölme: çıktı alttaki yolla bit bit aynı; kartta 30,8 -> 16,8 ms (17 Aralık 2026, o1-08)
        tensor = np.empty((1, 3) + tuval_bgr.shape[:2], np.float32)
        mavi, yesil, kirmizi = cv2.split(tuval_bgr)
        tensor[0, 0], tensor[0, 1], tensor[0, 2] = kirmizi, yesil, mavi
        tensor /= 255.0
        return tensor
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

    def __init__(self, model_yolu: str, yapit_dizini: str | None = None, cihaz: str = "oto", parca: int | None = None,
                 ortusme: float = 0.2, kip: str | None = None):
        """kip: "tam" (1 çıkarım), "2x2" (2x2 örtüşen parça = 4 çıkarım; GOZCU_TAM_KARE=1 ile tam kare de
        çalışır = 5 çıkarım; VARSAYILAN kip) ya da
        "z14" (tam kare + sahne seçicinin gerekli gördüğü parçalar; sabit kamera ve ardışık kareler için) ya da
        "2x2+z3" (2x2 + Z3 boy haritasıyla insan puanı düzeltme; ek çıkarım yok; sabit kamera ve ardışık kareler için).
        parca: eski arayüz; kip verilmezse 0/1 -> "tam", n >= 2 -> tam kare + n x n parça."""
        import onnxruntime as ort

        if kip is None:
            kip = "2x2" if parca is None else ("tam" if int(parca) < 2 else "2x2")
        if kip not in KIPLER:
            raise ValueError(f"kip {KIPLER} içinden biri olmalı: {kip}")
        self.kip = kip
        self.parca = 0 if kip == "tam" else (int(parca) if kip == "2x2" and parca is not None and int(parca) >= 2 else 2)
        self.ortusme = float(ortusme)
        self._pencere_sure = [0.0, 0.0, 0.0]  # parçalı kiplerde pencere başına ön işleme / model / çözme (sn)
        # 2x2 kipinin üç hız anahtarı (17 Aralık 2026); her biri ortam değişkeniyle geri alınır. Yalnız 2x2 kipini
        # (ve onun kademeli yolunu, parca_ekle) etkiler; z14 ve 2x2+z3 kipleri eski davranışta kalır (_hizli_yol).
        # GOZCU_YERLI=0 GOZCU_BORU=0 GOZCU_TAM_KARE=1 -> 17 Aralık öncesi 2x2 (tam kare + 0,2 örtüşmeli 4 parça).
        # yerli_pencere (GOZCU_YERLI, varsayılan 1): kare ağ girişinin ~2 katıysa (1920x1080 -> 1024x576) pencereler
        #   KÜÇÜLTMEDEN, ağ girişi boyunda kırpılır (bkz. _parca_pencereleri).
        # boru (GOZCU_BORU, varsayılan 1): pencerelerin ön işlemesi ayrı iş parçacığında, model çağrısı sürerken
        #   yapılır; kutular sıralı yolla bit bit aynıdır, yalnız süre değişir.
        # tam_kare (GOZCU_TAM_KARE, varsayılan 0): 0 iken tam kare çağrısı yapılmaz (4 çıkarım). Bilinen risk:
        #   pencere örtüşmesinden (1920x1080'de 128 x 72 px) büyük olup dikişe gelen nesne iki pencerede de kesilir
        #   ve atılır; tam kare onu yakalardı. GOZCU_TAM_KARE=1 tam kareyi geri getirir (5 çıkarım).
        self.yerli_pencere = os.environ.get("GOZCU_YERLI", "1") != "0"
        self.boru = os.environ.get("GOZCU_BORU", "1") != "0"
        self.tam_kare = os.environ.get("GOZCU_TAM_KARE", "0") != "0"
        self._havuz = None
        self._model_havuzu = None  # iki oturum varken: iki kalıcı işçi iş parçacığı (bkz. _parcali_tespit)
        self._bos_oturum = None    # işçilerin aldığı boş oturum kuyruğu: bir oturuma aynı anda tek iş parçacığı girer
        # İki C7x çekirdeği (17 Aralık 2026): TIDL kullanılırken 2x2 kipinin boru hattı için İKİ oturum açılır
        # (TIDL seçeneği core_number 1 ve 2, aynı yapıt klasörü); pencerelerin model çağrıları ikisine dağıtılır.
        # Kartta ölçülen (AM67A, 1024x576 model): tek oturum 90,0 ms/çağrı, iki oturum birlikte çağrı başına etkili
        # 52,0 ms; iki oturumun açılması 2,7 sn; iki oturum aynı girişte bit bit aynı çıktı.
        # GOZCU_CEKIRDEK=1 tek oturuma döndürür (core_number verilmez; 17 Aralık öncesi davranış). İkinci oturum
        # açılamaz, duman testinden geçemez ya da birinciyle aynı çıktıyı vermezse stderr'e nedeni yazılır ve tek
        # oturumla devam edilir (cekirdek_neden); kare ortasında iki oturumlu yol istisna verirse de o kareden
        # başlayarak tek oturuma düşülür (_parcali_tespit). Tam kare, z14 ve 2x2+z3 kiplerinde ve GOZCU_BORU=0 iken ikinci oturum
        # hiç açılmaz. CPU'da da açılmaz; GOZCU_CEKIRDEK_CPU=2 yalnız iki oturumlu yolu kartsız sınamak içindir.
        iki_oturum = kip == "2x2" and self.boru and os.environ.get("GOZCU_CEKIRDEK", "2").strip() != "1"
        self.oturumlar = []
        self.cekirdek_neden = None  # ikinci oturum istenip kullanılamadıysa nedeni
        self.secici = SahneSecici() if kip == "z14" else None
        self.boy_haritasi = BoyHaritasi() if kip == "2x2+z3" else None
        self.ham_sakla = False  # True: tam kip, son karenin bastırma öncesi adaylarını son_ham'a yazar (parca_ekle için)
        self.son_ham = None

        if cihaz not in ("oto", "tidl", "cpu"):
            raise ValueError(f"cihaz oto, tidl ya da cpu olmalı: {cihaz}")
        mevcut = ort.get_available_providers()
        secenek = ort.SessionOptions()
        secenek.log_severity_level = 3
        self.oturum = None
        self.tidl_neden = None  # TIDL istenip kullanılamadıysa nedeni
        if cihaz in ("oto", "tidl"):
            if "TIDLExecutionProvider" not in mevcut:
                neden = f"onnxruntime'da TIDLExecutionProvider yok (sağlayıcılar: {mevcut})"
            elif not yapit_dizini or not Path(yapit_dizini).is_dir():
                neden = "derlenmiş yapıt klasörü yok (model/yapitlar)"
            else:
                neden = yapit_uyumu(model_yolu, yapit_dizini)
            if neden is None:
                # [KART GELİNCE] seçenek adları edgeai-tidl-tools 11.0 örneğiyle karşılaştırılacak
                tidl_secenek = {
                    "tidl_tools_path": os.environ.get("TIDL_TOOLS_PATH", ""),
                    "artifacts_folder": str(yapit_dizini),
                    "debug_level": 0,
                }
                if iki_oturum:
                    self.oturum, neden = _tidl_oturumu_ac(ort, model_yolu, secenek, dict(tidl_secenek, core_number=1))
                    if self.oturum is None:
                        # core_number seçeneği sorun çıkardıysa değerlendirme CPU'ya düşmesin: seçeneksiz yeniden dene
                        self.cekirdek_neden = f"core_number=1 ile birinci oturum kullanılamadı: {neden}"
                        iki_oturum = False
                if self.oturum is None:
                    self.oturum, neden = _tidl_oturumu_ac(ort, model_yolu, secenek, tidl_secenek)
                if self.oturum is not None:
                    self.oturumlar = [self.oturum]
                    if iki_oturum:
                        ikinci, neden2 = _tidl_oturumu_ac(ort, model_yolu, secenek, dict(tidl_secenek, core_number=2))
                        if ikinci is not None:
                            neden2 = oturum_farki(self.oturum, ikinci)
                        if neden2 is None:
                            self.oturumlar.append(ikinci)
                        else:
                            self.cekirdek_neden = f"ikinci oturum (core_number=2): {neden2}"
                    if self.cekirdek_neden is not None:
                        print(f"UYARI: ikinci C7x çekirdeği kullanılamıyor, tek TIDL oturumuyla devam ediliyor. "
                              f"Neden: {self.cekirdek_neden}", file=sys.stderr, flush=True)
            if neden is not None:
                if cihaz == "tidl":
                    raise RuntimeError(f"TIDL istendi ama kullanılamıyor: {neden}")
                print(f"UYARI: TIDL kullanılamıyor, CPU'ya düşülüyor. Neden: {neden}", file=sys.stderr, flush=True)
                self.tidl_neden = neden
        if self.oturum is None:
            self.cekirdek_neden = None
            self.oturum = ort.InferenceSession(model_yolu, sess_options=secenek,
                                               providers=["CPUExecutionProvider"])
            self.oturumlar = [self.oturum]
            if kip == "2x2" and self.boru and os.environ.get("GOZCU_CEKIRDEK_CPU", "1").strip() == "2":
                # Gizli sınama anahtarı: iki oturumlu yolu CPU'da çalıştırır (hız kazancı beklenmez; bellek 2 kat)
                try:
                    self.oturumlar.append(ort.InferenceSession(model_yolu, sess_options=secenek,
                                                               providers=["CPUExecutionProvider"]))
                except Exception as hata:  # noqa: BLE001
                    self.cekirdek_neden = f"ikinci CPU oturumu açılamadı: {type(hata).__name__}: {hata}"
                    print(f"UYARI: ikinci oturum kullanılamıyor, tek oturumla devam ediliyor. Neden: "
                          f"{self.cekirdek_neden}", file=sys.stderr, flush=True)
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

    @property
    def cekirdek_sayisi(self) -> int:
        """Geçerli kipte model çağrılarının dağıtıldığı oturum sayısı (TIDL'de C7x çekirdeği): 2 yalnız iki oturum
        açıksa ve boru hatlı parçalı yol kullanılıyorsa; tam kare, z14, 2x2+z3 ve CPU'da 1."""
        return len(self.oturumlar) if (self.parca >= 2 and self.boru and self._hizli_yol()) else 1

    def kapat(self):
        """İş parçacığı havuzlarını kapatır (boştaki işçiler çıkar). Çağrılmasa da havuzlar nesne çöpe gidince ve
        yorumlayıcı kapanırken kendiliğinden kapanır; işçiler iş beklerken süreci asılı tutmaz."""
        for ad in ("_havuz", "_model_havuzu"):
            havuz = getattr(self, ad, None)
            if havuz is not None:
                setattr(self, ad, None)
                havuz.shutdown(wait=False)

    def __del__(self):
        try:
            self.kapat()
        except Exception:  # noqa: BLE001  (yorumlayıcı kapanırken modüller boşalmış olabilir)
            pass

    def kipi_degistir(self, kip: str):
        """Çalışırken kip değiştirir (ör. CPU'da süre sınırı aşılacaksa 2x2 -> tam). Harita/seçici sıfırdan başlar."""
        if kip not in KIPLER:
            raise ValueError(f"kip {KIPLER} içinden biri olmalı: {kip}")
        self.kip = kip
        self.parca = 0 if kip == "tam" else 2
        self.secici = SahneSecici() if kip == "z14" else None
        self.boy_haritasi = BoyHaritasi() if kip == "2x2+z3" else None

    def calistir(self, tensor: np.ndarray):
        return self.oturum.run(self.cikis_adlari, {self.giris_adi: tensor})

    def _hizli_yol(self) -> bool:
        """Hız anahtarları (yerli pencere, boru hattı, tam karesiz) yalnız 2x2 kipinde ve onun kademeli yolunda
        (kip "tam" iken parca_ekle) geçerlidir; z14 ve 2x2+z3 kipleri eski davranışı korur."""
        return self.kip not in ("z14", "2x2+z3")

    def _parca_pencereleri(self, w: int, h: int):
        """n x n örtüşen parça: (x0, y0, x1, y1). Komşu parçalar 'ortusme' oranında üst üste biner."""
        n, o = self.parca, self.ortusme
        if (n == 2 and self.yerli_pencere and self._hizli_yol() and
                1.70 * self.gen <= w <= 1.95 * self.gen and 1.70 * self.yuk <= h <= 1.95 * self.yuk):
            # Küçültmesiz pencere: boyut = ağ girişi, kare kenarlarına yaslı. 1920x1080'de 1024x576, örtüşme 128 x 72 px
            # (0,2 örtüşmede 1067x600 pencere 0,96 oranında küçültülüyordu). harf_kutusu bu boyutta boyutlandırma yapmaz.
            # Koşul: komşu pencereler pencerenin %5-%30'u kadar örtüşsün (kare, ağ girişinin 1,70-1,95 katı). Bu
            # aralıkta eski yolun ölçeği 0,92-1,06'dır, yani yerli pencere yalnız küçük bir yeniden örneklemeyi atlar.
            # Aralığın dışında (1280x720, 3280x1845, 4:3, ağ girişinden küçük kare, başka giriş boylu model) eski
            # örtüşmeli pencereler aynen kullanılır; orada yerli kırpım ölçeği değiştirirdi (ör. 1280x720'de 1,44 kat
            # büyütme yerine 1,0 ve %75 örtüşme) ve ölçülmedi.
            for y0 in (0, h - self.yuk):
                for x0 in (0, w - self.gen):
                    yield x0, y0, x0 + self.gen, y0 + self.yuk
            return
        pw, ph = w / (n - (n - 1) * o), h / (n - (n - 1) * o)
        for i in range(n):
            for j in range(n):
                x0, y0 = int(round(j * pw * (1 - o))), int(round(i * ph * (1 - o)))
                yield x0, y0, min(w, int(round(x0 + pw))), min(h, int(round(y0 + ph)))

    def _tek_pencere(self, bgr: np.ndarray, esik: float):
        t0 = time.perf_counter()
        tuval, oran, sol, ust = harf_kutusu(bgr, self.yuk, self.gen)
        tensor = tensore(tuval)
        t1 = time.perf_counter()
        ciktilar = self.calistir(tensor)
        t2 = time.perf_counter()
        kutular, puanlar, siniflar = coz(ciktilar, self.adimlar, esik)
        if len(kutular):
            kutular[:, [0, 2]] = (kutular[:, [0, 2]] - sol) / oran
            kutular[:, [1, 3]] = (kutular[:, [1, 3]] - ust) / oran
        t3 = time.perf_counter()
        s = self._pencere_sure
        s[0] += t1 - t0; s[1] += t2 - t1; s[2] += t3 - t2
        return kutular, puanlar, siniflar

    def _sure_sozlugu(self, t0: float, cikarim: int) -> dict:
        """Parçalı kiplerin süreleri (ms). model_ms tek oturumda model çağrılarının toplamıdır; iki oturumlu yolda
        (cekirdek_sayisi 2) çağrılar üst üste bindiği için model AŞAMASININ DUVAR SAATİ süresidir (en az bir model
        çağrısının sürdüğü süre), çağrı sürelerinin toplamı DEĞİLDİR. Ön işleme pencerelerin küçültmesi, son işleme
        kutu çözme + parça süzme + birleştirme (NMS) ve kalan her şeydir. cikarim = model çağrısı sayısı."""
        t = (time.perf_counter() - t0) * 1e3
        on, model = self._pencere_sure[0] * 1e3, self._pencere_sure[1] * 1e3
        return {"on_isleme_ms": on, "model_ms": model, "son_isleme_ms": max(t - on - model, 0.0), "toplam_ms": t,
                "cikarim": cikarim}

    def _parca_tespit(self, bgr, x0, y0, x1, y1, esik, kenar=2.0):
        """Bir parçanın tespitleri (özgün piksel); parça kenarına değen (kesilmiş) kutular atılır."""
        h, w = bgr.shape[:2]
        k, p, s = self._tek_pencere(bgr[y0:y1, x0:x1], esik)
        if len(k):
            k[:, [0, 2]] += x0
            k[:, [1, 3]] += y0
            ic = (((k[:, 0] > x0 + kenar) | (x0 == 0)) & ((k[:, 2] < x1 - kenar) | (x1 == w)) &
                  ((k[:, 1] > y0 + kenar) | (y0 == 0)) & ((k[:, 3] < y1 - kenar) | (y1 == h)))
            k, p, s = k[ic], p[ic], s[ic]
        return k, p, s

    @staticmethod
    def _birlestir(parcalar, w, h, en_cok, on_sinir, iou_esigi=0.5):
        """Pencerelerin tespitlerini birleştirir: ön sınır + sınıf bazında NMS + kare sınırına kırpma."""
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
        return kutular, puanlar, siniflar

    def _parcali_tespit(self, bgr, esik, en_cok, on_sinir, iou_esigi=0.5, kenar=2.0, tam=None):
        """Tam kare + n x n parça; parça kenarına değen (kesilmiş) kutular atılır, kalanlar NMS ile birleşir.
        tam verilirse tam kare yeniden çalıştırılmaz, bu adaylar kullanılır (parca_ekle)."""
        t0 = time.perf_counter()
        self._pencere_sure = [0.0, 0.0, 0.0]
        h, w = bgr.shape[:2]
        pencereler = list(self._parca_pencereleri(w, h))
        hizli = self._hizli_yol()
        tam_kare = self.tam_kare or not hizli  # z14 / 2x2+z3: tam kare her zaman
        if not tam_kare:
            tam = None  # kademeli yol (parca_ekle): tam kare adayları kullanılmaz, sonuç 2x2 kipiyle aynı kalır
        tam_calis = tam is None and tam_kare
        cift = None
        if self.boru and hizli and len(self.oturumlar) > 1:
            try:
                cift = self._cift_oturum_boru(bgr, pencereler, tam_calis, esik, kenar)
            except Exception as hata:  # noqa: BLE001
                # İki oturumlu yol kare ortasında istisna verdi (ör. ikinci C7x çekirdeği): değerlendirme durmasın.
                # Bu kare aşağıda tek oturumla (birinci oturum) baştan işlenir, sonraki kareler de tek oturumla
                # sürer (kalıcı düşüş; cekirdek_sayisi 1 olur). Kutular tek oturumlu yolla aynıdır. Bu karenin
                # toplam_ms'i başarısız denemeyi de içerir. Hata veren birinci oturumsa aşağıdaki yol da hata verir
                # ve hata yukarı çıkar (eski davranış). Donma ve süreç çökmesi burada yakalanamaz: degerlendir.sh
                # ön denemesi onun içindir.
                self.cekirdek_neden = f"kare ortasında hata: {type(hata).__name__}: {hata}"
                print(f"UYARI: iki oturumlu yol hata verdi, bu kareden başlayarak tek oturumla devam ediliyor. Neden: "
                      f"{self.cekirdek_neden}", file=sys.stderr, flush=True)
                self.oturumlar = self.oturumlar[:1]
                self._pencere_sure = [0.0, 0.0, 0.0]
        if not (self.boru and hizli):
            parcalar = [self._tek_pencere(bgr, esik)] if tam_calis else ([tam] if tam is not None else [])
            for x0, y0, x1, y1 in pencereler:
                parcalar.append(self._parca_tespit(bgr, x0, y0, x1, y1, esik, kenar))
        elif cift is not None:
            sonuc = cift
            parcalar = ([sonuc[-1]] if tam_calis else ([tam] if tam is not None else [])) + sonuc[:len(pencereler)]
        else:
            # Boru hattı: bütün pencerelerin ön işlemesi havuza verilir, sırayla tüketilir. Model çağrısı (C7x) GIL'i
            # bıraktığı için sonraki pencere o sırada A53'te hazırlanır. Ucuz pencereler önce, tam kare (en pahalı
            # küçültme) en sonda çalışır; parcalar listesi eski sırayla (tam kare başta) kurulur, sonuç değişmez.
            if self._havuz is None:
                self._havuz = ThreadPoolExecutor(2)
            sira = pencereler + ([(0, 0, w, h)] if tam_calis else [])
            isler = [self._havuz.submit(self._hazirla, bgr[y0:y1, x0:x1]) for x0, y0, x1, y1 in sira]
            sonuc = []
            try:
                for no, ((x0, y0, x1, y1), isi) in enumerate(zip(sira, isler)):
                    tb = time.perf_counter()
                    tensor, oran, sol, ust = isi.result()  # ön işleme hata verdiyse burada yeniden yükselir
                    t1 = time.perf_counter()
                    ciktilar = self.calistir(tensor)
                    t2 = time.perf_counter()
                    sonuc.append(self._pencere_coz(ciktilar, oran, sol, ust, x0, y0, x1, y1, w, h, esik, kenar,
                                                   no < len(pencereler)))
                    # ön işleme = ana iş parçacığının tensörü BEKLEDİĞİ süre (duvar saati); modelin gölgesinde yapılan
                    # ön işleme model_ms'in içindedir. on + model + son = toplam_ms (duvar saati) eşitliği korunur.
                    ps = self._pencere_sure
                    ps[0] += t1 - tb; ps[1] += t2 - t1; ps[2] += time.perf_counter() - t2
            finally:
                # Hata (model/ön işleme istisnası, Ctrl+C) olursa bekleyen işler iptal edilir, çalışan iş beklenir:
                # tespit() döndükten sonra hiçbir iş parçacığı bgr'ye (çağıranın yeniden kullanabileceği tampon) dokunmaz.
                for isi in isler:
                    isi.cancel()
                for isi in isler:
                    if not isi.cancelled():
                        isi.exception()
            parcalar = ([sonuc[-1]] if tam_calis else ([tam] if tam is not None else [])) + sonuc[:len(pencereler)]
        kutular, puanlar, siniflar = self._birlestir(parcalar, w, h, en_cok, on_sinir, iou_esigi)
        return kutular, puanlar, siniflar, self._sure_sozlugu(t0, len(parcalar))

    def _pencere_coz(self, ciktilar, oran, sol, ust, x0, y0, x1, y1, w, h, esik, kenar, parca_mi):
        """Boru hattında bir pencerenin model çıktısını özgün piksele çözer; parçaysa (tam kare değilse) parça
        kenarına değen (kesilmiş) kutular atılır."""
        k, p, s = coz(ciktilar, self.adimlar, esik)
        if len(k):
            k[:, [0, 2]] = (k[:, [0, 2]] - sol) / oran + x0
            k[:, [1, 3]] = (k[:, [1, 3]] - ust) / oran + y0
            if parca_mi:
                ic = (((k[:, 0] > x0 + kenar) | (x0 == 0)) & ((k[:, 2] < x1 - kenar) | (x1 == w)) &
                      ((k[:, 1] > y0 + kenar) | (y0 == 0)) & ((k[:, 3] < y1 - kenar) | (y1 == h)))
                k, p, s = k[ic], p[ic], s[ic]
        return k, p, s

    def _model_isi(self, isi, dur):
        """İşçi iş parçacığında çalışır: pencerenin tensörünü bekler, kuyruktan boş oturumu alır, modeli çalıştırır
        ve oturumu geri bırakır. İşçi sayısı = oturum sayısı olduğundan kuyruk hiç boş kalmaz ve bir oturuma aynı anda
        iki iş parçacığı girmez. Döndürür: (çıktılar, oran, sol, üst, çağrı başlangıcı, çağrı bitişi)."""
        tensor, oran, sol, ust = isi.result()  # ön işleme hata verdiyse burada yeniden yükselir
        if dur.is_set():  # kare bırakıldı (başka pencere hata verdi): boşuna model çağrısı yapma
            raise RuntimeError("kare bırakıldı")
        oturum = self._bos_oturum.get()
        try:
            t1 = time.perf_counter()
            ciktilar = oturum.run(self.cikis_adlari, {self.giris_adi: tensor})
            t2 = time.perf_counter()
        finally:
            self._bos_oturum.put(oturum)
        return ciktilar, oran, sol, ust, t1, t2

    def _cift_oturum_boru(self, bgr, pencereler, tam_calis, esik, kenar):
        """Boru hattının iki oturumlu (iki C7x çekirdeği) biçimi. Ön işleme tek oturumlu yoldaki gibi _havuz'da
        yapılır; model çağrıları iki kalıcı işçiye (_model_havuzu) pencere sırasıyla verilir, her işçi tensörü hazır
        olan sıradaki pencereyi boştaki oturumda çalıştırır. Çıktılar ana iş parçacığında PENCERE SIRASIYLA çözülür:
        döndürülen liste tek oturumlu yolun 'sonuc' listesiyle aynı sıradadır (pencereler, varsa en sonda tam kare),
        birleştirme/NMS girdisi ve dolayısıyla kutular bit bit aynıdır; yalnız süre değişir.
        Süre: model = en az bir model çağrısının sürdüğü DUVAR SAATİ süresi (üst üste binen çağrılar bir kez sayılır;
        çağrı sürelerinin toplamı değil); ön işleme = ilk çağrıdan önceki ve çağrılar arasındaki modelsiz bekleme.
        on + model + son = toplam_ms (duvar saati) eşitliği korunur."""
        h, w = bgr.shape[:2]
        if self._havuz is None:
            self._havuz = ThreadPoolExecutor(2)
        if self._model_havuzu is None:
            self._bos_oturum = queue.SimpleQueue()
            for oturum in self.oturumlar:
                self._bos_oturum.put(oturum)
            self._model_havuzu = ThreadPoolExecutor(len(self.oturumlar))
        sira = pencereler + ([(0, 0, w, h)] if tam_calis else [])
        dur = threading.Event()
        tb = time.perf_counter()
        isler = [self._havuz.submit(self._hazirla, bgr[y0:y1, x0:x1]) for x0, y0, x1, y1 in sira]
        model_isleri = [self._model_havuzu.submit(self._model_isi, isi, dur) for isi in isler]
        sonuc, araliklar = [], []
        try:
            for no, ((x0, y0, x1, y1), isi) in enumerate(zip(sira, model_isleri)):
                ciktilar, oran, sol, ust, t1, t2 = isi.result()  # işçideki hata burada yeniden yükselir
                araliklar.append((t1, t2))
                sonuc.append(self._pencere_coz(ciktilar, oran, sol, ust, x0, y0, x1, y1, w, h, esik, kenar,
                                               no < len(pencereler)))
        finally:
            # Hata (model/ön işleme istisnası, Ctrl+C) olursa bekleyen işler iptal edilir, çalışanlar beklenir:
            # tespit() döndükten sonra hiçbir iş parçacığı bgr'ye ya da oturumlara dokunmaz, oturumlar kuyruğa dönmüştür.
            dur.set()
            for isi in model_isleri + isler:
                isi.cancel()
            for isi in model_isleri + isler:
                if not isi.cancelled():
                    isi.exception()
        model = _birlesik_sure(araliklar)
        self._pencere_sure[0] += max(max(t2 for _, t2 in araliklar) - tb - model, 0.0)
        self._pencere_sure[1] += model
        return sonuc

    def _hazirla(self, bgr):
        """Bir pencerenin ön işlemesi (iş parçacığında çalışır): harf kutusu + tensör."""
        tuval, oran, sol, ust = harf_kutusu(bgr, self.yuk, self.gen)
        return tensore(tuval), oran, sol, ust

    def parca_ekle(self, bgr, tam_ham, esik: float, en_cok: int = 300, n: int = 2, on_sinir: int = 3000):
        """Tam kipte ham_sakla=True ile alınmış adaylara (son_ham) n x n parçayı ekler: n*n çıkarım. Sonuç, aynı
        karede 2x2 kipinin tespit() çıktısıyla aynıdır (degerlendir.py'nin kademeli süre koruması bunu kullanır).
        Tam kare kapalıyken (GOZCU_TAM_KARE=0, varsayılan) 2x2 kipi tam kare adaylarını kullanmadığı için burada da
        tam_ham kullanılmaz; sonuç yalnız n x n parçadan gelir."""
        onceki = self.parca
        self.parca = n
        try:
            kutular, puanlar, siniflar, sure = self._parcali_tespit(bgr, esik, en_cok, max(on_sinir, 3000), tam=tam_ham)
            if not self.tam_kare and self._hizli_yol():
                sure["cikarim"] += 1  # tam kare adayları kullanılmadı ama o çıkarım ilk geçişte yapıldı: kare başına n*n + 1
            return kutular, puanlar, siniflar, sure
        finally:
            self.parca = onceki

    def sahne_sifirla(self):
        """Z14 / 2x2+z3 kipinde boy haritasını siler (kamera oynadıysa ya da sahne değiştiyse çağrılır)."""
        if self.secici is not None:
            self.secici.W = None
        if self.boy_haritasi is not None:
            self.boy_haritasi.W = None

    def _z3_tespit(self, bgr, esik, en_cok, on_sinir):
        """2x2 + Z3 boy haritası (src/boy_haritasi.py). Ham tespit, Z3'ün yükseltebileceği puanları da kapsayan
        eşikle (esik ** (1/0,7)) alınır; düzeltmeden sonra esik uygulanır. esik <= 0,001 ise süzme yapılmaz."""
        h, w = bgr.shape[:2]
        ic_esik = esik if esik <= 0.001 else esik ** (1 / 0.7)
        kutular, puanlar, siniflar, sure = self._parcali_tespit(bgr, ic_esik, en_cok, on_sinir)
        t0 = time.perf_counter()
        puanlar = self.boy_haritasi.kare(kutular, puanlar, siniflar, w, h)
        if esik > ic_esik:
            m = (puanlar >= esik) | (np.asarray(siniflar) != 1)  # Z3 yalnız insanı yeniden puanlar; taşıt ic_esik'te (0,379^(1/0,7) = 0,25) kalır
            kutular, puanlar, siniflar = kutular[m], puanlar[m], siniflar[m]
        t = (time.perf_counter() - t0) * 1e3
        sure["son_isleme_ms"] += t
        sure["toplam_ms"] += t
        return kutular, puanlar, siniflar, sure

    def _z14_tespit(self, bgr, esik, en_cok, on_sinir, iou_esigi=0.5, kenar=2.0):
        """Tam kare her zaman; 2x2 parçalarından yalnız sahne seçicinin seçtikleri (src/sahne_secici.py)."""
        t0 = time.perf_counter()
        self._pencere_sure = [0.0, 0.0, 0.0]
        h, w = bgr.shape[:2]
        if self.secici.W != w or self.secici.H != h:
            self.secici.sifirla(w, h)
        pencere = [(0, 0, w, h)] + list(self._parca_pencereleri(w, h))
        tam = self._tek_pencere(bgr, esik)
        sec = self.secici.secim(*tam, pencere)
        parcalar = [tam] + [self._parca_tespit(bgr, *pencere[i], esik, kenar) for i in sec]
        kutular, puanlar, siniflar = self._birlestir(parcalar, w, h, en_cok, on_sinir, iou_esigi)
        self.secici.ekle(parcalar)  # nedensel: harita karar verildikten sonra güncellenir
        sure = self._sure_sozlugu(t0, len(parcalar))
        sure["parcalar"] = sec
        return kutular, puanlar, siniflar, sure

    def tespit(self, bgr: np.ndarray, esik: float = 0.25, en_cok: int = 300, iou_esigi: float = 0.7,
               on_sinir: int = 2000):
        """Bir kare için tespit. Döndürür: (kutular Nx4 özgün piksel, puanlar, siniflar, süreler sözlüğü)."""
        if self.kip == "z14":
            return self._z14_tespit(bgr, esik, en_cok, max(on_sinir, 3000))
        if self.kip == "2x2+z3":
            return self._z3_tespit(bgr, esik, en_cok, max(on_sinir, 3000))
        if self.parca >= 2:
            return self._parcali_tespit(bgr, esik, en_cok, max(on_sinir, 3000))
        t0 = time.perf_counter()
        tuval, oran, sol, ust = harf_kutusu(bgr, self.yuk, self.gen)
        tensor = tensore(tuval)
        t1 = time.perf_counter()
        ciktilar = self.calistir(tensor)
        t2 = time.perf_counter()
        kutular, puanlar, siniflar = coz(ciktilar, self.adimlar, esik)
        if self.ham_sakla:  # _tek_pencere ile aynı işlem: özgün piksele çevrilmiş, kırpılmamış adaylar
            hk = kutular.copy()
            if len(hk):
                hk[:, [0, 2]] = (hk[:, [0, 2]] - sol) / oran
                hk[:, [1, 3]] = (hk[:, [1, 3]] - ust) / oran
            self.son_ham = (hk, puanlar.copy(), siniflar.copy())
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
                "toplam_ms": (t3 - t0) * 1e3, "cikarim": 1}
        return kutular, puanlar, siniflar, sure


def main() -> int:
    """Hızlı deneme: verilen görüntülerde tespit yapar, kutu sayısını ve süreyi yazar.

    python3 src/tespit.py --model model/model.onnx --cihaz cpu test-seti/goruntuler/actor001_a30_f0001.jpg
    """
    import argparse

    a = argparse.ArgumentParser(description="Görüntülerde insan/taşıt tespiti (deneme)")
    a.add_argument("goruntuler", nargs="+", help="görüntü dosyaları (z14 ve 2x2+z3 için aynı sabit kameranın ardışık kareleri)")
    a.add_argument("--model", default=str(Path(__file__).resolve().parent.parent / "model" / "model.onnx"))
    a.add_argument("--yapitlar", default=str(Path(__file__).resolve().parent.parent / "model" / "yapitlar"))
    a.add_argument("--cihaz", choices=("oto", "tidl", "cpu"), default="oto")
    a.add_argument("--kip", choices=KIPLER, default="2x2", help="tam: 1 çıkarım; 2x2: 4 çıkarım, GOZCU_TAM_KARE=1 ile 5 (varsayılan); z14: sahne seçici (denendi, tutmadı; önerilmez); "
                   "2x2+z3: 2x2 + boy haritası (ardışık kareler)")
    a.add_argument("--esik", type=float, default=None,
                   help="çıkış eşiği; verilmezse 0,250, --kip 2x2+z3 için insanda 0,25^0,7 ≈ 0,379 (docs/z3_kucultme.md, EK v9.23a, varsayılan değer, öneri değildir)")
    s = a.parse_args()
    if s.esik is None:  # Z3 açıkken önsele uyan kutunun kararı 2x2 @0,25 ile aynı: p >= 0,25 <=> p^0,7 >= 0,25^0,7
        s.esik = 0.25 ** 0.7 if s.kip == "2x2+z3" else 0.25
    yapit = s.yapitlar if s.yapitlar and Path(s.yapitlar).is_dir() else None
    t = Tespitci(s.model, yapit, s.cihaz, kip=s.kip)
    print(f"model: {Path(s.model).name}  kip: {t.kip}  giriş: {t.gen}x{t.yuk}  sağlayıcılar: {t.saglayicilar}  "
          f"çekirdek: {t.cekirdek_sayisi}  görüntü: {goruntu_kutuphanesi()}")
    for yol in s.goruntuler:
        bgr = goruntu_oku(yol)
        if bgr is None:
            print(f"okunamadı: {yol}")
            return 1
        k, p, c, sure = t.tespit(bgr, esik=s.esik)
        print(f"{Path(yol).name}: {bgr.shape[1]}x{bgr.shape[0]}  insan {int((c == 1).sum())}  taşıt {int((c == 0).sum())}"
              f"  çıkarım {sure['cikarim']}  süre {sure['toplam_ms']:.0f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
