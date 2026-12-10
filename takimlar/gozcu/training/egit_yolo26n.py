"""YOLO26n eğitim adımları (Ultralytics 8.4). Teslim edilen model 1. ve 2. aşamanın sonucudur.

1. aşama: COCO ile önceden eğitilmiş YOLO26n -> VisDrone-DET gündüz kareleri (2190), 40 tur, AdamW lr0 0,001.
2. aşama: 1. aşama ağırlığı -> VisDrone + Okutama-Action (4607 kare), AdamW lr0 0,0005, yığın 8,
          erken durdurma sabır 8 (37 turda durdu).
3. aşama (deneme): 2. aşama ağırlığı -> + NOMAD (test setindeki 25 kişi hariç), erken durdurma sabır 8.

Her aşamada: giriş 1280, seed 0, yığın 4 (2. aşamada 8), Ultralytics varsayılan veri çoğaltma (mozaik, ölçek 0,5, yatay çevirme).
Veri YAML dosyaları YOLO metin biçimindeki listeleri gösterir (sınıflar: 0 tasit, 1 insan); veri depoda yoktur.

Kullanım:
    python training/egit_yolo26n.py --asama 1 --veri veri/gunduz_egitim.yaml --baslangic yolo26n.pt
    python training/egit_yolo26n.py --asama 2 --veri veri/gunduz_okutama.yaml --baslangic runs/asama1/weights/best.pt
    python training/egit_yolo26n.py --asama 3 --veri veri/nomadft.yaml --baslangic runs/asama2/weights/best.pt
"""
import argparse

from ultralytics import YOLO

AYAR = {
    1: dict(epochs=40, lr0=0.001, warmup_epochs=3, patience=100),
    2: dict(epochs=100, lr0=0.0005, warmup_epochs=1, patience=8, batch=8),
    3: dict(epochs=40, lr0=0.0003, warmup_epochs=1, patience=8),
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
    ayar = dict(AYAR[g.asama]); yigin = ayar.pop("batch", g.yigin)
    model.train(data=g.veri, imgsz=1280, batch=yigin, workers=0, seed=0, optimizer="AdamW",
                project=g.proje, name=f"asama{g.asama}", exist_ok=True, plots=False, **ayar)
