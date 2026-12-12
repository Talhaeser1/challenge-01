"""TIDL düşüş ve duman testi sınaması, sahte TIDLExecutionProvider ile (kartsız, bilgisayarda).

onnxruntime'a sahte bir TIDLExecutionProvider tanıtılır: oturum gerçekte CPU'da çalışır, ama ilk çıkarımda istenen
bozukluğu üretir (istisna, NaN, şekil uyuşmazlığı, tümü sıfır, eksik çıktı). Beklenen: cihaz "oto"da uyarı + CPU'ya
düşüş (hizlandirici False), "tidl"de hata; bozukluk yoksa TIDL oturumu korunur. src/tespit.py Tespitci ve
src/canli_3280.py Tespit ikisi de sınanır. Geçici bir yapıt klasörüne model.onnx'in SHA256'sıyla model_ozeti.json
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
DURUM = {"kip": "saglam"}


class SahteTidl:
    def __init__(self, gercek):
        self.g = gercek

    def get_providers(self):
        return ["TIDLExecutionProvider", "CPUExecutionProvider"]

    def __getattr__(self, ad):
        return getattr(self.g, ad)

    def run(self, adlar, girdi):
        k = DURUM["kip"]
        if k == "istisna":
            raise RuntimeError("sahte TIDL çalışma hatası")
        c = self.g.run(adlar, girdi)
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
    g = GercekOturum(model, sess_options=sess_options, providers=["CPUExecutionProvider"])
    return SahteTidl(g) if providers and "TIDLExecutionProvider" in providers else g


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
print("SONUÇ:", "hepsi geçti" if hata == 0 else f"{hata} kaldı")
sys.exit(1 if hata else 0)
