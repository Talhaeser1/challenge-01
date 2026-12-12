"""YOLO26n eğitim aşamaları (Ultralytics 8.4). Teslim modeli (model/model.onnx) 4. aşamanın (karma5) sonucudur.

Ayarlar, eğitilmiş ağırlık dosyalarının içine Ultralytics'in yazdığı train_args kaydından alındı (12 Aralık 2026'da okundu):
1. aşama: COCO ile önceden eğitilmiş YOLO26n -> VisDrone-DET gündüz kareleri (2190), 40 tur, AdamW lr0 0,001,
          warmup 3, sabır 100 (bu aşamada erken durdurma fiilen yok: 40 tur sabit), yığın 4.
2. aşama: 1. aşama ağırlığı -> VisDrone + Okutama-Action (4607 kare), AdamW lr0 0,0005, yığın 8,
          en çok 100 tur, erken durdurma sabır 8. Sonuç: eski teslim modeli (model/eski/).
3. aşama: 2. aşama ağırlığı -> + NOMAD (test setindeki 25 kişi hariç), AdamW lr0 0,0003, yığın 4, en çok 40 tur, sabır 8.
4. aşama (karma5, TESLİM): 3. aşama ağırlığı -> karma5 listesi (48.834 satır; kaynak tablosu model/README.md),
          AdamW lr0 0,0003, warmup 1, yığın 6, en çok 300 tur, erken durdurma sabır 20, ölçek artırımı 0,3, workers 4.
          Teslim ağırlığı doğrulama kümesinde en iyi turdur (best.pt; doğrulama mAP50 0,686, mAP50-95 0,376).

Ortak: giriş 1280, seed 0, Ultralytics varsayılan veri çoğaltma (mozaik, yatay çevirme, HSV), ölçek 0,5 (4. aşamada 0,3).
Veri YAML dosyaları YOLO metin biçimindeki listeleri gösterir (sınıflar: 0 tasit, 1 insan); veri depoda yoktur.

Kullanım:
    python training/egit_yolo26n.py --asama 1 --veri veri/gunduz_egitim.yaml --baslangic yolo26n.pt
    python training/egit_yolo26n.py --asama 2 --veri veri/gunduz_okutama.yaml --baslangic runs/asama1/weights/best.pt
    python training/egit_yolo26n.py --asama 3 --veri veri/nomadft.yaml --baslangic runs/asama2/weights/best.pt
    python training/egit_yolo26n.py --asama 4 --veri veri/karma5.yaml --baslangic runs/asama3/weights/best.pt
"""
import argparse

from ultralytics import YOLO

AYAR = {
    1: dict(epochs=40, lr0=0.001, warmup_epochs=3, patience=100),
    2: dict(epochs=100, lr0=0.0005, warmup_epochs=1, patience=8, batch=8, workers=4),
    3: dict(epochs=40, lr0=0.0003, warmup_epochs=1, patience=8),
    4: dict(epochs=300, lr0=0.0003, warmup_epochs=1, patience=20, batch=6, workers=4, scale=0.3),  # karma5 (teslim)
}

if __name__ == "__main__":
    a = argparse.ArgumentParser(description="Gözcü YOLO26n eğitimi")
    a.add_argument("--asama", type=int, choices=AYAR, required=True)
    a.add_argument("--veri", required=True, help="Ultralytics veri YAML dosyası")
    a.add_argument("--baslangic", required=True, help="başlangıç ağırlığı (.pt)")
    a.add_argument("--yigin", type=int, default=4)
    a.add_argument("--proje", default="runs")
    g = a.parse_args()
    model = YOLO(g.baslangic)
    ayar = dict(AYAR[g.asama]); yigin = ayar.pop("batch", g.yigin); isci = ayar.pop("workers", 0)
    model.train(data=g.veri, imgsz=1280, batch=yigin, workers=isci, seed=0, optimizer="AdamW",
                project=g.proje, name=f"asama{g.asama}", exist_ok=True, plots=False, **ayar)
