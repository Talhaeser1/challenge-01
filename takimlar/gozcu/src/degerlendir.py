"""test-seti/ üzerinde modeli çalıştırır, mAP@0.5 ve hız ölçer, sonuc.json yazar.

Test seti biçimi (yarışmanın "nesne tespiti" biçimi):
  test-seti/siniflar.txt          her satırda bir sınıf adı (0'dan başlar)
  test-seti/goruntuler/ad.jpg     görüntüler (.jpg ya da .png)
  test-seti/etiketler/ad.txt      YOLO biçimi: sinif x_merkez y_merkez genislik yukseklik (0-1)

Ölçüt: mAP@0.5 = sınıfların AP@0.5 ortalaması. AP, COCO'daki gibi 101 noktalı kesinlik-duyarlılık
eğrisinden hesaplanır. Görüntü başına en çok 300 tespit alınır (İHA karelerinde nesne sayısı
100'ü aşabildiği için COCO'nun 100 sınırı yerine 300).

Kullanım:
  python3 src/degerlendir.py --test-seti test-seti --model model/model.onnx --sonuc cikti/sonuc.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tespit import Tespitci, cv2  # noqa: E402

UZANTILAR = (".jpg", ".jpeg", ".png")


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


def degerlendir(test_seti: Path, tespitci: Tespitci, calisma_esigi: float = 0.25, en_cok: int = 300,
                tahmin_dosyasi: Path | None = None) -> dict:
    siniflar = [s.strip() for s in (test_seti / "siniflar.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    goruntuler = sorted(p for p in (test_seti / "goruntuler").iterdir() if p.suffix.lower() in UZANTILAR)
    if not goruntuler:
        raise SystemExit(f"{test_seti / 'goruntuler'} altında görüntü yok")
    model_siniflari = [tespitci.siniflar[i] for i in sorted(tespitci.siniflar)]
    if model_siniflari != siniflar:
        raise SystemExit(f"siniflar.txt ({siniflar}) modelin sınıf sırasıyla ({model_siniflari}) aynı değil")

    isinma = cv2.imread(str(goruntuler[0]))
    for _ in range(3):  # ilk çağrılar bellek ayırma içerir; süre ölçümüne katılmaz
        tespitci.tespit(isinma, esik=0.001, en_cok=en_cok)
    tespitci.sahne_sifirla()  # ısınma kareleri z14 haritasına sayılmasın

    nc = len(siniflar)
    puan = [[] for _ in range(nc)]
    dogru = [[] for _ in range(nc)]
    gercek_sayisi = [0] * nc
    toplam, model_ms, on_ms, son_ms = [], [], [], []
    tahminler = []
    for yol in goruntuler:
        bgr = cv2.imread(str(yol))
        if bgr is None:
            raise SystemExit(f"görüntü okunamadı: {yol}")
        h, w = bgr.shape[:2]
        kutular, puanlar, sinif_no, sure = tespitci.tespit(bgr, esik=0.001, en_cok=en_cok)
        toplam.append(sure["toplam_ms"]); model_ms.append(sure["model_ms"])
        on_ms.append(sure["on_isleme_ms"]); son_ms.append(sure["son_isleme_ms"])
        etiket_oku.sinif_sayisi = nc
        gercek = etiket_oku(test_seti / "etiketler" / (yol.stem + ".txt"), w, h)
        for c in range(nc):
            g = gercek[gercek[:, 0] == c, 1:]
            m = sinif_no == c
            d, sira = eslestir(kutular[m], puanlar[m], g)
            puan[c].append(puanlar[m][sira]); dogru[c].append(d)
            gercek_sayisi[c] += len(g)
        if tahmin_dosyasi is not None:
            for k, p, s in zip(kutular, puanlar, sinif_no):
                if p >= 0.05:
                    tahminler.append({"goruntu": yol.name, "sinif": siniflar[int(s)], "puan": round(float(p), 4),
                                      "kutu": [round(float(v), 1) for v in k]})

    ap = []
    ek = {}
    tp_t = fp_t = gt_t = 0
    for c in range(nc):
        p = np.concatenate(puan[c]) if puan[c] else np.zeros(0)
        d = np.concatenate(dogru[c]) if dogru[c] else np.zeros(0, bool)
        a = ap_hesapla(p, d, gercek_sayisi[c])
        ek[f"ap50_{siniflar[c]}"] = float(round(a, 4)) if not np.isnan(a) else 0.0
        if not np.isnan(a):
            ap.append(a)
        ust = p >= calisma_esigi  # çalışma eşiğindeki kesinlik/duyarlılık (yaklaşık: eşleşme 0.001 eşiğinde yapıldı)
        tp_t += int(d[ust].sum()); fp_t += int((~d[ust]).sum()); gt_t += gercek_sayisi[c]
        ek[f"etiket_sayisi_{siniflar[c]}"] = int(gercek_sayisi[c])
    ek["kesinlik_esik025"] = round(tp_t / max(tp_t + fp_t, 1), 4)
    ek["duyarlilik_esik025"] = round(tp_t / max(gt_t, 1), 4)
    ek["model_ms_ort"] = round(float(np.mean(model_ms)), 2)
    ek["on_isleme_ms_ort"] = round(float(np.mean(on_ms)), 2)
    ek["son_isleme_ms_ort"] = round(float(np.mean(son_ms)), 2)
    ek["hizlandirici_kullanildi"] = 1 if tespitci.hizlandirici else 0
    ek["giris_genislik"] = tespitci.gen
    ek["giris_yukseklik"] = tespitci.yuk
    ek["parca"] = tespitci.parca
    ek["kip"] = tespitci.kip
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
                   help="tam: 1 çıkarım; 2x2: tam kare + 2x2 örtüşen parça, 5 çıkarım (varsayılan); "
                        "z14: sahne seçici (sabit kameranın ardışık kareleri için; bağımsız test karelerinde anlamlı değil)")
    a.add_argument("--parca", type=int, default=None,
                   help="eski seçenek (--kip verilmezse): 0 tam kare; n>=2 tam kare + n x n parça")
    s = a.parse_args()
    yapit = str(s.yapitlar) if s.yapitlar and s.yapitlar.is_dir() else None
    baslangic = time.time()
    tespitci = Tespitci(str(s.model), yapit, s.cihaz, parca=s.parca, kip=s.kip)
    if tespitci.kip == "z14":
        print("UYARI: z14 ardışık kareler için tasarlandı; test-seti/ bağımsız karelerden oluşur.", flush=True)
    print(f"model: {s.model.name}  giriş: {tespitci.gen}x{tespitci.yuk}  sağlayıcılar: {tespitci.saglayicilar}", flush=True)
    s.sonuc.parent.mkdir(parents=True, exist_ok=True)
    sonuc = degerlendir(s.test_seti, tespitci, tahmin_dosyasi=s.sonuc.parent / "tahminler.json")
    s.sonuc.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))
    print(f"toplam süre: {time.time() - baslangic:.1f} sn")
    return 0


if __name__ == "__main__":
    sys.exit(main())
