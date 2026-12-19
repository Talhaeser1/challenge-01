"""test-seti/ üzerinde modeli çalıştırır, mAP@0.5 ve hız ölçer, sonuc.json yazar.

Test seti biçimi (yarışmanın "nesne tespiti" biçimi):
  test-seti/siniflar.txt          her satırda bir sınıf adı (0'dan başlar)
  test-seti/goruntuler/ad.jpg     görüntüler (.jpg ya da .png)
  test-seti/etiketler/ad.txt      YOLO biçimi: sinif x_merkez y_merkez genislik yukseklik (0-1)

Ölçüt: mAP@0.5 = sınıfların AP@0.5 ortalaması. AP, COCO'daki gibi 101 noktalı kesinlik-duyarlılık
eğrisinden hesaplanır. Görüntü başına en çok 300 tespit alınır (İHA karelerinde nesne sayısı
100'ü aşabildiği için COCO'nun 100 sınırı yerine 300).

sonuc.json ek_metrikler notları:
  - Test setinde etiketi olmayan sınıfın AP'si tanımsızdır; ap50_<sınıf> alanı YAZILMAZ (etiket_sayisi_<sınıf> = 0
    yazılır). olcum/calistir.py ek_metrikler'de yalnız sonlu sayı kabul ettiği için null/NaN yazılmaz.
  - model_ms_ort tek oturumda model çağrılarının kare başına toplamıdır (2x2'de 4 çağrı; GOZCU_TAM_KARE=1 ile 5).
    Kare başına toplam süre toplam_ms_ort, kare başına çıkarım sayısı cikarim_sayisi_ort alanındadır.
  - cekirdek_sayisi: model çağrılarının dağıtıldığı oturum sayısı (TIDL'de C7x çekirdeği; 1 ya da 2). 2 iken çağrılar
    üst üste biner: model_ms_ort çağrı sürelerinin toplamı DEĞİL, model aşamasının duvar saati süresidir (en az bir
    çağrının sürdüğü süre); cikarim_sayisi_ort yine çağrı sayısıdır. İki oturumlu yol koşu ortasında istisna verirse
    o kareden başlayarak tek oturuma düşülür (stderr'de UYARI): cekirdek_sayisi 1 yazılır, önceki kareler iki oturumla
    ölçülmüş olur (ortalama süre karışıktır).
  - Kip sayı olarak yazılır: kip_no 0 = tam, 1 = 2x2, 2 = z14, 3 = 2x2+z3 (metin alan sonucu geçersiz kılar).
  - Süre koruması (yalnız hızlandırıcı kullanılmıyorsa ve kip tam değilse): ilk --tahmin-kare karenin süresinden
    toplam süre (başlangıçtan beri geçen + kalan kare x kare başına süre) tahmin edilir; --sure-esigi'ni (varsayılan
    1440 sn = olcum/calistir.py'nin 1800 sn sınırının %80'i) aşacaksa değerlendirme baştan, KADEMELİ yapılır (2x2 için):
    önce tüm karelerde tam kare, sonra kalan bütçeyle dosya sırasıyla karelere 2x2 parçaları eklenir (kademeli_tespit).
    z14 istenmişse eskisi gibi tüm kareler tam kareyle ölçülür. Yazılan alanlar: kip_no (kullanılan kip; kademelide 0),
    istenen_kip_no, kip_gecisi (1/0), parca_eklenen_kare (yalnız kademelide: 2x2 parçaları eklenen kare sayısı),
    tahmini_sure_sn (denetim yapıldıysa, istenen kip için), sure_esigi_sn (0 = koruma kapalı),
    goruntu_kutuphanesi_no (0 = cv2, 1 = Pillow yedek yolu).
  - test-seti/kaynak.csv varsa ve "mesafe" sütunu içeriyorsa (ör. a30/a50/a70) her grup için ap50_<sınıf>_<grup>,
    kare_sayisi_<grup> ve etiket_sayisi_<sınıf>_<grup> yazılır (README'deki irtifa kırılımı tablosu bu alanlardır).

Kullanım:
  python3 src/degerlendir.py --test-seti test-seti --model model/model.onnx --sonuc cikti/sonuc.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tespit import Tespitci, goruntu_kutuphanesi, goruntu_oku  # noqa: E402

UZANTILAR = (".jpg", ".jpeg", ".png")
KIP_NO = {"tam": 0, "2x2": 1, "z14": 2, "2x2+z3": 3}  # sonuc.json ek_metrikler.kip_no


class SureAsimiTahmini(Exception):
    """İlk karelerden tahmin edilen toplam süre eşiği aşıyor."""

    def __init__(self, tahmin: float):
        super().__init__(f"tahmini toplam süre {tahmin:.0f} sn")
        self.tahmin = tahmin


def etiket_hatasi(mesaj: str):
    print(mesaj, file=sys.stderr)
    raise SystemExit(2)


def etiket_oku(yol: Path, gen: int, yuk: int):
    """YOLO etiket dosyasını (N, 5) dizisine çevirir: sinif, x1, y1, x2, y2 (piksel)."""
    satirlar = []
    if not yol.is_file():
        # Nesnesiz karede de boş .txt bulunmalı; eksik dosya sessizce yanlış sonuç üretmesin.
        etiket_hatasi(f"HATA: etiket dosyası eksik (nesnesiz kare için boş .txt koyun): {yol}")
    for no, satir in enumerate(yol.read_text(encoding="utf-8").splitlines(), 1):
        p = satir.split()
        if len(p) != 5:
            etiket_hatasi(f"HATA: bozuk YOLO etiketi (5 alan bekleniyor): {yol}:{no}")
        try:
            sinif_deger = float(p[0])
            degerler = list(map(float, p[1:]))
        except ValueError:
            etiket_hatasi(f"HATA: sayısal olmayan YOLO etiketi: {yol}:{no}")
        if not sinif_deger.is_integer():
            etiket_hatasi(f"HATA: sınıf numarası tam sayı değil: {yol}:{no}")
        s = int(sinif_deger)
        if s < 0 or s >= etiket_oku.sinif_sayisi:
            etiket_hatasi(f"HATA: geçersiz sınıf numarası {s} (0-{etiket_oku.sinif_sayisi - 1} bekleniyor): {yol}:{no}")
        xm, ym, g, y = degerler
        if not all(np.isfinite(v) for v in degerler) or g <= 0 or y <= 0:
            etiket_hatasi(f"HATA: geçersiz kutu koordinatları: {yol}:{no}")
        satirlar.append([s, (xm - g / 2) * gen, (ym - y / 2) * yuk, (xm + g / 2) * gen, (ym + y / 2) * yuk])
    return np.asarray(satirlar, np.float32).reshape(-1, 5)


def iou_matrisi(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a (N, 4) ile b (M, 4) kutuları arasındaki IoU (N, M)."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    kesisim = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    alan_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    alan_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return kesisim / (alan_a[:, None] + alan_b[None, :] - kesisim + 1e-9)


def eslestir(tespit_kutu, tespit_puan, gercek_kutu, iou_esigi=0.5):
    """Bir görüntü ve bir sınıf için: puan sırasıyla her tespit, eşik üstündeki en yüksek IoU'lu
    henüz eşleşmemiş gerçek kutuyla eşleşir. Döndürür: doğru mu (N,) (puana göre sıralı), sıra."""
    sira = np.argsort(-tespit_puan, kind="stable")
    dogru = np.zeros(len(sira), bool)
    if len(gercek_kutu) and len(sira):
        iou = iou_matrisi(tespit_kutu[sira], gercek_kutu)
        alindi = np.zeros(len(gercek_kutu), bool)
        for i in range(len(sira)):
            aday = np.where(alindi, -1.0, iou[i])
            j = int(aday.argmax())
            if aday[j] >= iou_esigi:
                alindi[j] = True
                dogru[i] = True
    return dogru, sira


def ap_hesapla(puanlar: np.ndarray, dogrular: np.ndarray, gercek_sayisi: int) -> float:
    """COCO biçimi 101 noktalı AP."""
    if gercek_sayisi == 0:
        return float("nan")
    if len(puanlar) == 0:
        return 0.0
    sira = np.argsort(-puanlar, kind="stable")
    d = dogrular[sira]
    tp = np.cumsum(d)
    fp = np.cumsum(~d)
    duyarlilik = tp / gercek_sayisi
    kesinlik = tp / (tp + fp)
    for i in range(len(kesinlik) - 2, -1, -1):  # kesinlik zarfı: sağdan sola en büyük
        kesinlik[i] = max(kesinlik[i], kesinlik[i + 1])
    noktalar = np.linspace(0, 1, 101)
    yer = np.searchsorted(duyarlilik, noktalar, side="left")
    deger = np.where(yer < len(kesinlik), kesinlik[np.minimum(yer, len(kesinlik) - 1)], 0.0)
    return float(deger.mean())


def grup_oku(test_seti: Path) -> dict:
    """test-seti/kaynak.csv'den dosya adı -> mesafe (irtifa) grubu. Dosya ya da sütun yoksa boş sözlük."""
    yol = test_seti / "kaynak.csv"
    if not yol.is_file():
        return {}
    with yol.open(encoding="utf-8", newline="") as f:
        satirlar = list(csv.DictReader(f))
    return {s["dosya"]: s["mesafe"] for s in satirlar if s.get("dosya") and s.get("mesafe")}


def kademeli_tespit(goruntuler: list, tespitci: Tespitci, kademeli: dict, en_cok: int = 300) -> list:
    """Süre koruması devreye girince: 1. geçişte TÜM karelerde tam kare (1 çıkarım; garanti sonuç), 2. geçişte kalan
    bütçeyle dosya sırasıyla karelere 2x2 parçaları eklenir (kare başına 4 çıkarım; tam kare yeniden çalıştırılmaz).
    Parça eklenen karenin sonucu 2x2 kipiyle, eklenmeyenin sonucu tam kip ile aynıdır. Bir kareye parça eklenmeden
    önce: geçen süre + 1,2 x (ölçülen ortalama ekleme süresi; ilk kare için 5 x tam kare süresi) <= esik olmalı.
    kademeli: {"baslangic": time.time() değeri, "esik": sn}; "eklenen" anahtarına parça eklenen kare sayısı yazılır.
    Döndürür: her kare için (kutular, puanlar, siniflar, süre sözlüğü, (h, w))."""
    istenen_parca = tespitci.parca if tespitci.parca >= 2 else 2
    tespitci.kipi_degistir("tam")
    isinma = goruntu_oku(goruntuler[0])
    for _ in range(3):
        tespitci.tespit(isinma, esik=0.001, en_cok=en_cok)
    sonuc, ham, kare_sn = [], [], []
    tespitci.ham_sakla = True
    try:
        for yol in goruntuler:
            t0 = time.time()
            bgr = goruntu_oku(yol)
            if bgr is None:
                raise SystemExit(f"görüntü okunamadı: {yol}")
            k, p, c, sure = tespitci.tespit(bgr, esik=0.001, en_cok=en_cok)
            sonuc.append((k, p, c, sure, bgr.shape[:2]))
            ham.append(tespitci.son_ham)
            kare_sn.append(time.time() - t0)
    finally:
        tespitci.ham_sakla = False
        tespitci.son_ham = None
    ekleme_sn = []
    eklenen = 0
    for i, yol in enumerate(goruntuler):
        beklenen = float(np.mean(ekleme_sn)) if ekleme_sn else 5.0 * float(np.mean(kare_sn))
        if time.time() - kademeli["baslangic"] + 1.2 * beklenen > kademeli["esik"]:
            break
        t0 = time.time()
        bgr = goruntu_oku(yol)
        k, p, c, sure = tespitci.parca_ekle(bgr, ham[i], esik=0.001, en_cok=en_cok, n=istenen_parca)
        onceki = sonuc[i][3]
        for anahtar in ("on_isleme_ms", "model_ms", "son_isleme_ms", "toplam_ms"):
            sure[anahtar] += onceki[anahtar]  # kare süresi = tam kare geçişi + parça ekleme
        sonuc[i] = (k, p, c, sure, bgr.shape[:2])
        ham[i] = None
        eklenen += 1
        ekleme_sn.append(time.time() - t0)
    kademeli["eklenen"] = eklenen
    return sonuc


def degerlendir(test_seti: Path, tespitci: Tespitci, calisma_esigi: float = 0.25, en_cok: int = 300,
                tahmin_dosyasi: Path | None = None, sure_denetimi: dict | None = None,
                kademeli: dict | None = None) -> dict:
    """sure_denetimi: {"baslangic": time.time() değeri, "esik": sn, "kare": N}. Verilirse N. kareden sonra toplam süre
    tahmin edilir, "tahmin" anahtarına yazılır; eşiği aşıyorsa SureAsimiTahmini yükseltilir.
    kademeli: verilirse tespitler kademeli_tespit ile (önce tam kare, kalan bütçeyle 2x2 parçaları) alınır."""
    siniflar = [s.strip() for s in (test_seti / "siniflar.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    goruntuler = sorted(p for p in (test_seti / "goruntuler").iterdir() if p.suffix.lower() in UZANTILAR)
    if not goruntuler:
        raise SystemExit(f"{test_seti / 'goruntuler'} altında görüntü yok")
    model_siniflari = [tespitci.siniflar[i] for i in sorted(tespitci.siniflar)]
    if model_siniflari != siniflar:
        raise SystemExit(f"siniflar.txt ({siniflar}) modelin sınıf sırasıyla ({model_siniflari}) aynı değil")

    hazir = kademeli_tespit(goruntuler, tespitci, kademeli, en_cok) if kademeli is not None else None
    if hazir is None:
        isinma = goruntu_oku(goruntuler[0])
        for _ in range(3):  # ilk çağrılar bellek ayırma içerir; süre ölçümüne katılmaz
            tespitci.tespit(isinma, esik=0.001, en_cok=en_cok)
        tespitci.sahne_sifirla()  # ısınma kareleri z14 haritasına sayılmasın

    nc = len(siniflar)
    puan = [[] for _ in range(nc)]
    dogru = [[] for _ in range(nc)]
    gercek_sayisi = [0] * nc
    toplam, model_ms, on_ms, son_ms, cikarim = [], [], [], [], []
    grup = grup_oku(test_seti)  # dosya adı -> irtifa grubu (kaynak.csv yoksa boş)
    grup_kayit = {}  # grup -> sınıf -> (puan listesi, doğru listesi, etiket sayısı)
    tahminler = []
    dongu_bas = time.time()
    for sira_no, yol in enumerate(goruntuler, 1):
        if hazir is not None:
            kutular, puanlar, sinif_no, sure, (h, w) = hazir[sira_no - 1]
        else:
            bgr = goruntu_oku(yol)
            if bgr is None:
                raise SystemExit(f"görüntü okunamadı: {yol}")
            h, w = bgr.shape[:2]
            kutular, puanlar, sinif_no, sure = tespitci.tespit(bgr, esik=0.001, en_cok=en_cok)
        toplam.append(sure["toplam_ms"]); model_ms.append(sure["model_ms"])
        on_ms.append(sure["on_isleme_ms"]); son_ms.append(sure["son_isleme_ms"]); cikarim.append(sure.get("cikarim", 1))
        etiket_oku.sinif_sayisi = nc
        gercek = etiket_oku(test_seti / "etiketler" / (yol.stem + ".txt"), w, h)
        for c in range(nc):
            g = gercek[gercek[:, 0] == c, 1:]
            m = sinif_no == c
            d, sira = eslestir(kutular[m], puanlar[m], g)
            puan[c].append(puanlar[m][sira]); dogru[c].append(d)
            gercek_sayisi[c] += len(g)
            if yol.name in grup:
                gk = grup_kayit.setdefault(grup[yol.name], {}).setdefault(c, [[], [], 0])
                gk[0].append(puanlar[m][sira]); gk[1].append(d); gk[2] += len(g)
        if tahmin_dosyasi is not None:
            for k, p, s in zip(kutular, puanlar, sinif_no):
                if p >= 0.05:
                    tahminler.append({"goruntu": yol.name, "sinif": siniflar[int(s)], "puan": round(float(p), 4),
                                      "kutu": [round(float(v), 1) for v in k]})
        if sure_denetimi and sira_no == sure_denetimi["kare"] and sira_no < len(goruntuler):
            simdi = time.time()
            tahmin = (simdi - sure_denetimi["baslangic"]) + (simdi - dongu_bas) / sira_no * (len(goruntuler) - sira_no)
            sure_denetimi["tahmin"] = tahmin
            if tahmin > sure_denetimi["esik"]:
                raise SureAsimiTahmini(tahmin)

    ap = []
    ek = {}
    tp_t = fp_t = gt_t = 0
    for c in range(nc):
        p = np.concatenate(puan[c]) if puan[c] else np.zeros(0)
        d = np.concatenate(dogru[c]) if dogru[c] else np.zeros(0, bool)
        a = ap_hesapla(p, d, gercek_sayisi[c])
        if not np.isnan(a):  # etiketi olmayan sınıfın AP'si tanımsız: alan yazılmaz, ortalamaya girmez
            ek[f"ap50_{siniflar[c]}"] = float(round(a, 4))
            ap.append(a)
        ust = p >= calisma_esigi  # çalışma eşiğindeki kesinlik/duyarlılık (yaklaşık: eşleşme 0.001 eşiğinde yapıldı)
        tp_t += int(d[ust].sum()); fp_t += int((~d[ust]).sum()); gt_t += gercek_sayisi[c]
        ek[f"etiket_sayisi_{siniflar[c]}"] = int(gercek_sayisi[c])
    ek["kesinlik_esik025"] = round(tp_t / max(tp_t + fp_t, 1), 4)
    ek["duyarlilik_esik025"] = round(tp_t / max(gt_t, 1), 4)
    for g in sorted(grup_kayit):
        ek[f"kare_sayisi_{g}"] = sum(1 for ad in grup.values() if ad == g)
        for c, (gp, gd, gs) in sorted(grup_kayit[g].items()):
            ek[f"etiket_sayisi_{siniflar[c]}_{g}"] = int(gs)
            a = ap_hesapla(np.concatenate(gp), np.concatenate(gd), gs)
            if not np.isnan(a):
                ek[f"ap50_{siniflar[c]}_{g}"] = float(round(a, 4))
    ek["toplam_ms_ort"] = round(float(np.mean(toplam)), 2)
    ek["cikarim_sayisi_ort"] = round(float(np.mean(cikarim)), 2)
    ek["model_ms_ort"] = round(float(np.mean(model_ms)), 2)
    ek["on_isleme_ms_ort"] = round(float(np.mean(on_ms)), 2)
    ek["son_isleme_ms_ort"] = round(float(np.mean(son_ms)), 2)
    ek["hizlandirici_kullanildi"] = 1 if tespitci.hizlandirici else 0
    ek["cekirdek_sayisi"] = int(tespitci.cekirdek_sayisi)
    ek["giris_genislik"] = tespitci.gen
    ek["giris_yukseklik"] = tespitci.yuk
    ek["parca"] = tespitci.parca
    ek["kip_no"] = KIP_NO[tespitci.kip]  # olcum/calistir.py ek_metrikler'de yalnız sayı kabul eder; metin yazılmaz
    ek["goruntu_kutuphanesi_no"] = 0 if goruntu_kutuphanesi() == "cv2" else 1
    if tahmin_dosyasi is not None:
        tahmin_dosyasi.write_text(json.dumps(tahminler, ensure_ascii=False), encoding="utf-8")
    ort = float(np.mean(toplam))
    return {
        "metrik_adi": "mAP@0.5",
        "metrik_degeri": round(float(np.mean(ap)) if ap else 0.0, 4),
        "fps": round(1000.0 / ort, 2),
        "gecikme_ort_ms": round(ort, 2),
        "gecikme_p95_ms": round(float(np.percentile(toplam, 95)), 2),
        "ornek_sayisi": len(goruntuler),
        "ek_metrikler": ek,
    }


def main() -> int:
    a = argparse.ArgumentParser(description="test-seti/ üzerinde mAP@0.5 ve hız ölçer")
    a.add_argument("--test-seti", required=True, type=Path)
    a.add_argument("--model", required=True, type=Path, help="ONNX model dosyası")
    a.add_argument("--yapitlar", type=Path, default=None, help="TIDL ile derlenmiş yapıt klasörü (kartta)")
    a.add_argument("--cihaz", choices=("oto", "tidl", "cpu"), default="oto")
    a.add_argument("--sonuc", required=True, type=Path)
    a.add_argument("--kip", choices=("tam", "2x2", "z14"), default=None,
                   help="tam: 1 çıkarım; 2x2: 2x2 örtüşen parça, 4 çıkarım (varsayılan; GOZCU_TAM_KARE=1 ile tam kare de, 5); "
                        "z14: sahne seçici (sabit kameranın ardışık kareleri için; bağımsız test karelerinde anlamlı değil; denendi, "
                        "tutmadı; önerilmez). 2x2+z3 burada yok: ardışık kare ister (src/tespit.py, src/canli_3280.py)")
    a.add_argument("--parca", type=int, default=None,
                   help="eski seçenek (--kip verilmezse): 0 tam kare; n>=2 tam kare + n x n parça")
    a.add_argument("--sure-esigi", type=float, default=1440.0,
                   help="CPU'da (hızlandırıcı yokken) tahmini toplam süre bu sn'yi aşacaksa kademeli ölçülür (önce tüm "
                        "karelerde tam kare, kalan süreyle 2x2 parçaları; z14'te yalnız tam kare); "
                        "0 = koruma kapalı (varsayılan 1440 = 1800 sn sınırının %%80'i)")
    a.add_argument("--tahmin-kare", type=int, default=5, help="süre tahmini kaç kareden sonra yapılır (varsayılan 5)")
    s = a.parse_args()
    yapit = str(s.yapitlar) if s.yapitlar and s.yapitlar.is_dir() else None
    baslangic = time.time()
    tespitci = Tespitci(str(s.model), yapit, s.cihaz, parca=s.parca, kip=s.kip)
    if tespitci.kip == "z14":
        print("UYARI: z14 ardışık kareler için tasarlandı; test-seti/ bağımsız karelerden oluşur.", flush=True)
    print(f"model: {s.model.name}  giriş: {tespitci.gen}x{tespitci.yuk}  sağlayıcılar: {tespitci.saglayicilar}", flush=True)
    s.sonuc.parent.mkdir(parents=True, exist_ok=True)
    istenen = tespitci.kip
    denetim = None
    if s.sure_esigi > 0 and not tespitci.hizlandirici and tespitci.kip != "tam" and s.tahmin_kare > 0:
        denetim = {"baslangic": baslangic, "esik": s.sure_esigi, "kare": s.tahmin_kare}
    tahmin_dosyasi = s.sonuc.parent / "tahminler.json"
    kademeli = None
    try:
        sonuc = degerlendir(s.test_seti, tespitci, tahmin_dosyasi=tahmin_dosyasi, sure_denetimi=denetim)
    except SureAsimiTahmini as asim:
        if istenen == "2x2":
            print(f"UYARI: hızlandırıcı yok; {istenen} kipiyle tahmini toplam süre {asim.tahmin:.0f} sn > eşik "
                  f"{s.sure_esigi:.0f} sn. Kademeli kip: önce tüm karelerde tam kare, kalan süreyle karelere 2x2 "
                  f"parçaları eklenecek.", file=sys.stderr, flush=True)
            kademeli = {"baslangic": baslangic, "esik": s.sure_esigi}
            sonuc = degerlendir(s.test_seti, tespitci, tahmin_dosyasi=tahmin_dosyasi, kademeli=kademeli)
        else:
            print(f"UYARI: hızlandırıcı yok; {istenen} kipiyle tahmini toplam süre {asim.tahmin:.0f} sn > eşik "
                  f"{s.sure_esigi:.0f} sn. Tam kare kipine geçildi, değerlendirme baştan yapılıyor.", file=sys.stderr,
                  flush=True)
            tespitci.kipi_degistir("tam")
            sonuc = degerlendir(s.test_seti, tespitci, tahmin_dosyasi=tahmin_dosyasi)
    ek = sonuc["ek_metrikler"]
    if kademeli is not None:
        ek["parca_eklenen_kare"] = int(kademeli.get("eklenen", 0))
        print(f"kademeli kip: {ek['parca_eklenen_kare']}/{sonuc['ornek_sayisi']} kareye 2x2 parçaları eklendi",
              file=sys.stderr, flush=True)
    ek["istenen_kip_no"] = KIP_NO[istenen]
    ek["kip_gecisi"] = 0 if tespitci.kip == istenen else 1
    if denetim is not None and "tahmin" in denetim:
        ek["tahmini_sure_sn"] = round(float(denetim["tahmin"]), 1)
    ek["sure_esigi_sn"] = float(s.sure_esigi)
    s.sonuc.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))
    print(f"toplam süre: {time.time() - baslangic:.1f} sn")
    return 0


if __name__ == "__main__":
    sys.exit(main())
