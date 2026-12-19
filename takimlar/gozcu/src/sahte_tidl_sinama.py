"""TIDL düşüş ve duman testi sınaması, sahte TIDLExecutionProvider ile (kartsız, bilgisayarda).

onnxruntime'a sahte bir TIDLExecutionProvider tanıtılır: oturum gerçekte CPU'da çalışır, ama ilk çıkarımda istenen
bozukluğu üretir (istisna, NaN, şekil uyuşmazlığı, tümü sıfır, eksik çıktı). Beklenen: cihaz "oto"da uyarı + CPU'ya
düşüş (hizlandirici False), "tidl"de hata; bozukluk yoksa TIDL oturumu korunur. src/tespit.py Tespitci ve
src/canli_3280.py Tespit ikisi de sınanır. Ayrıca 2x2 kipinin iki oturumlu yolu (core_number 1 ve 2) sınanır: ikinci oturum
açılamaz / duman testinden geçemez / birinciyle farklı çıktı verirse uyarı + tek TIDL oturumu (cekirdek_sayisi 1,
hizlandirici True), core_number seçeneği hiç kabul edilmezse seçeneksiz tek oturum; kutular her durumda aynı. İkinci oturum kare
ortasında istisna verirse o kare tek oturumla yeniden işlenir ve tek oturumda kalınır (hata yukarı çıkmaz); iki oturum
da hata verirse hata yukarı çıkar. Geçici bir yapıt klasörüne model.onnx'in SHA256'sıyla model_ozeti.json
yazılır (gerçek yapıt yoktur). Gerçek TIDL'nin süreci çökertmesi bu sınamanın kapsamı dışındadır.

Kullanım (takım klasöründe): python src/sahte_tidl_sinama.py   (çıkış 0: hepsi geçti)
"""
import io
import json
import sys
import tempfile
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np
import onnxruntime as ort

TAKIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TAKIM / "src"))
import tespit  # noqa: E402
import canli_3280  # noqa: E402

MODEL = str(TAKIM / "model" / "model.onnx")
GercekOturum = ort.InferenceSession
DURUM = {"kip": "saglam", "ikinci": "saglam"}  # ikinci: core_number=2 oturumunun bozukluğu


class SahteTidl:
    def __init__(self, gercek, cekirdek=None):
        self.g = gercek
        self.cekirdek = cekirdek  # TIDL seçeneğindeki core_number (verilmediyse None)
        self.ayni_anda = 0        # bu oturumda o an süren run() sayısı; 1'i aşarsa oturum paylaşılmış demektir
        self.en_cok = 0
        self.cagri = 0

    def get_providers(self):
        return ["TIDLExecutionProvider", "CPUExecutionProvider"]

    def __getattr__(self, ad):
        return getattr(self.g, ad)

    def run(self, adlar, girdi):
        k = DURUM["kip"]
        if k == "istisna":
            raise RuntimeError("sahte TIDL çalışma hatası")
        if self.cekirdek == 2 and DURUM["ikinci"] == "duman":
            raise RuntimeError("sahte ikinci çekirdek çalışma hatası")
        if self.cekirdek == 2 and DURUM["ikinci"] == "sonra_hata" and self.cagri >= 2:
            raise RuntimeError("sahte ikinci çekirdek kare ortasında hata")
        self.cagri += 1
        self.ayni_anda += 1
        self.en_cok = max(self.en_cok, self.ayni_anda)
        try:
            c = self.g.run(adlar, girdi)
        finally:
            self.ayni_anda -= 1
        if self.cekirdek == 2 and DURUM["ikinci"] == "farkli":
            c[0] = c[0].copy(); c[0].flat[0] += 1.0
        if k == "nan":
            c[0] = c[0].copy(); c[0].flat[0] = np.nan
        elif k == "sekil":
            c[1] = c[1][:, :, :-1]
        elif k == "sifir":
            c = [np.zeros_like(x) for x in c]
        elif k == "eksik":
            c = c[:-1]
        return c


def sahte_oturum(model, sess_options=None, providers=None, provider_options=None):
    tidl = bool(providers) and "TIDLExecutionProvider" in providers
    cekirdek = (provider_options or [{}])[0].get("core_number") if tidl else None
    if cekirdek == 2 and DURUM["ikinci"] == "acilamaz":
        raise RuntimeError("sahte: ikinci C7x çekirdeği yok")
    if cekirdek is not None and DURUM["ikinci"] == "secenek_yok":
        raise RuntimeError("sahte: core_number seçeneği tanınmıyor")
    g = GercekOturum(model, sess_options=sess_options, providers=["CPUExecutionProvider"])
    return SahteTidl(g, cekirdek) if tidl else g


ort.get_available_providers = lambda: ["TIDLExecutionProvider", "CPUExecutionProvider"]
ort.InferenceSession = sahte_oturum

yapit = Path(tempfile.mkdtemp())
(yapit / "model_ozeti.json").write_text(json.dumps({"onnx_ad": "model.onnx", "onnx_sha256": tespit.dosya_sha256(MODEL)}))

hata = 0
for kip, bek_tidl in (("saglam", True), ("istisna", False), ("nan", False), ("sekil", False), ("sifir", False),
                      ("eksik", False)):
    DURUM["kip"] = kip
    for ad, yap in (("tespit.Tespitci", lambda: tespit.Tespitci(MODEL, str(yapit), "oto", kip="tam")),
                    ("canli_3280.Tespit", lambda: canli_3280.Tespit(MODEL, str(yapit), "oto"))):
        e = io.StringIO()
        with redirect_stderr(e):
            t = yap()
        tamam = t.hizlandirici == bek_tidl
        hata += not tamam
        print(f"[{'GEÇTİ' if tamam else 'KALDI'}] {ad} oto/{kip}: hizlandirici={t.hizlandirici}; stderr: {e.getvalue().strip()[:150]}")
    if not bek_tidl:
        try:
            tespit.Tespitci(MODEL, str(yapit), "tidl", kip="tam")
            print(f"[KALDI] tespit.Tespitci tidl/{kip}: hata vermedi"); hata += 1
        except RuntimeError as h:
            print(f"[GEÇTİ] tespit.Tespitci tidl/{kip}: {str(h)[:120]}")
        try:
            canli_3280.Tespit(MODEL, str(yapit), "tidl")
            print(f"[KALDI] canli_3280.Tespit tidl/{kip}: hata vermedi"); hata += 1
        except SystemExit as h:
            print(f"[GEÇTİ] canli_3280.Tespit tidl/{kip}: {str(h)[:120]}")

# İki C7x çekirdeği: 2x2 kipinde iki oturum (core_number 1 ve 2); ikinci oturum bozuksa tek TIDL oturumuna düşüş.
import os  # noqa: E402

DURUM["kip"] = "saglam"
kare = np.random.default_rng(1).integers(0, 256, (1080, 1920, 3), dtype=np.uint8)
os.environ["GOZCU_CEKIRDEK"] = "1"
tek = tespit.Tespitci(MODEL, str(yapit), "oto", kip="2x2")
taban = tek.tespit(kare, esik=0.001)
tamam = tek.cekirdek_sayisi == 1 and tek.hizlandirici and tek.oturum.cekirdek is None
hata += not tamam
print(f"[{'GEÇTİ' if tamam else 'KALDI'}] GOZCU_CEKIRDEK=1: cekirdek_sayisi={tek.cekirdek_sayisi}, core_number verilmedi")
del os.environ["GOZCU_CEKIRDEK"]
for ikinci, bek_cekirdek, bek_uyari in (("saglam", 2, False), ("acilamaz", 1, True), ("duman", 1, True),
                                        ("farkli", 1, True), ("secenek_yok", 1, True)):
    DURUM["ikinci"] = ikinci
    for cihaz in ("oto", "tidl"):  # ikinci çekirdeğin yokluğu cihaz "tidl"de de hata değildir (TIDL kullanılıyor)
        e = io.StringIO()
        with redirect_stderr(e):
            t = tespit.Tespitci(MODEL, str(yapit), cihaz, kip="2x2")
        k, p, c, sure = t.tespit(kare, esik=0.001)
        ayni = all(np.array_equal(a, b) for a, b in zip((k, p, c), taban[:3]))
        tek_giris = all(o.en_cok <= 1 for o in t.oturumlar)
        tamam = (t.hizlandirici and t.cekirdek_sayisi == bek_cekirdek and ayni and tek_giris and sure["cikarim"] == 4
                 and bool(e.getvalue().strip()) == bek_uyari and (t.cekirdek_neden is not None) == bek_uyari)
        hata += not tamam
        print(f"[{'GEÇTİ' if tamam else 'KALDI'}] 2x2 {cihaz}/ikinci={ikinci}: cekirdek_sayisi={t.cekirdek_sayisi} "
              f"hizlandirici={t.hizlandirici} kutular_ayni={ayni} oturum_basina_en_cok_es_zamanli="
              f"{[o.en_cok for o in t.oturumlar]} çağrı={[o.cagri for o in t.oturumlar]} çıkarım={sure['cikarim']}; "
              f"stderr: {e.getvalue().strip()[:170]}")
# Kare ortasında ikinci oturum hata verirse: hata yukarı ÇIKMAZ; o kare tek oturumla (birinci) yeniden işlenir, sonraki
# kareler de tek oturumla sürer (kalıcı düşüş). Kutular tek oturumla aynı, iş parçacıkları asılı kalmaz.
DURUM["ikinci"] = "saglam"
t = tespit.Tespitci(MODEL, str(yapit), "oto", kip="2x2")
iki_basta = t.cekirdek_sayisi
ikinci = t.oturumlar[-1]  # core_number=2 oturumu
DURUM["ikinci"] = "sonra_hata"  # ikinci oturum: karşılaştırmadaki 2 çağrıdan sonraki her çağrı hata verir
e = io.StringIO()
try:
    with redirect_stderr(e):
        k, p, c, sure = t.tespit(kare, esik=0.001)
    ayni = all(np.array_equal(a, b) for a, b in zip((k, p, c), taban[:3]))
    bos = t._bos_oturum.qsize()  # iki oturum da kuyruğa dönmüş olmalı (asılı işçi yok)
    sure_tutar = abs(sure["on_isleme_ms"] + sure["model_ms"] + sure["son_isleme_ms"] - sure["toplam_ms"]) < 1e-6
    ikinci_cagri = ikinci.cagri  # açılıştaki 2 çağrı; hata veren çağrı sayılmaz, düşüşten sonra da artmamalı
    DURUM["ikinci"] = "saglam"  # ikinci çekirdek düzelse bile geri dönülmez: düşüş kalıcıdır
    e2 = io.StringIO()
    with redirect_stderr(e2):
        k2, p2, c2, sure2 = t.tespit(kare, esik=0.001)  # aynı nesne sonraki karede tek oturumla çalışır
    ayni2 = all(np.array_equal(a, b) for a, b in zip((k2, p2, c2), taban[:3]))
    tamam = (iki_basta == 2 and ayni and ayni2 and bos == 2 and sure_tutar and sure["cikarim"] == 4
             and t.cekirdek_sayisi == 1 and len(t.oturumlar) == 1 and t.oturumlar[0].cekirdek == 1 and t.hizlandirici
             and "kare ortasında hata" in (t.cekirdek_neden or "") and "UYARI" in e.getvalue()
             and not e2.getvalue().strip() and ikinci.cekirdek == 2 and ikinci_cagri == 2 and ikinci.cagri == 2 and t.oturumlar[0].en_cok <= 1)
    hata += not tamam
    print(f"[{'GEÇTİ' if tamam else 'KALDI'}] kare ortasında ikinci oturum hatası: hata yukarı çıkmadı; "
          f"cekirdek_sayisi {iki_basta}->{t.cekirdek_sayisi} hata_karesi_kutular_ayni={ayni} sonraki_kare_ayni={ayni2} "
          f"kuyruktaki_oturum={bos} on+model+son=toplam:{sure_tutar} çıkarım={sure['cikarim']} "
          f"ikinci_oturum_çağrı={ikinci_cagri} sonraki_karede_uyarı_yok={not e2.getvalue().strip()}; "
          f"stderr: {e.getvalue().strip()[:200]}")
except Exception as h:  # noqa: BLE001
    hata += 1
    print(f"[KALDI] kare ortasında ikinci oturum hatası: hata yukarı çıktı: {type(h).__name__}: {h}")
t.kapat()
# Hata veren BİRİNCİ oturumsa tek oturumlu yol da hata verir: hata yukarı çıkar (yutulmaz), süreç asılı kalmaz.
DURUM["ikinci"] = "saglam"
t = tespit.Tespitci(MODEL, str(yapit), "oto", kip="2x2")
DURUM["kip"] = "istisna"
e = io.StringIO()
try:
    with redirect_stderr(e):
        t.tespit(kare, esik=0.001)
    print("[KALDI] kare ortasında iki oturum da hata verirse: hata yukarı çıkmadı"); hata += 1
except RuntimeError as h:
    print(f"[GEÇTİ] kare ortasında iki oturum da hata verirse: '{h}' yukarı çıktı (cekirdek_sayisi={t.cekirdek_sayisi})")
DURUM["kip"] = "saglam"
t.kapat()
print("SONUÇ:", "hepsi geçti" if hata == 0 else f"{hata} kaldı")
sys.exit(1 if hata else 0)
