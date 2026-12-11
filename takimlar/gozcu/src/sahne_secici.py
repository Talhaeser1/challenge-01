"""Z14 sahne seçici: sabit kamerada 2x2 parçalarından yalnız gerekli olanları çalıştırır.

Bağımlılık: yalnız numpy. Model ya da eğitim gerektirmez; kartta CPU'da çalışır (kare başına < 1 ms beklenir,
kartta ölçülmedi).

Fikir: sabit kamerada bir insanın görüntüdeki boyu, ayağının bulunduğu satıra (y) bağlıdır: uzak (üstte) küçük,
yakın (altta) büyük. Çalışma sırasında görülen güvenilir insan tespitlerinden "boy = a * y_alt + b" doğrusu
kestirilir (boy haritası). Bir 2x2 parçasında beklenen en küçük insan boyu, tam kare model girişinde T_PX
pikselin altındaysa o parça çalıştırılır; değilse tam kare yeterli sayılır ve parça atlanır.

Kurallar (ölçümde kullanılan aday dosyasıyla aynı parametreler; değiştirilirse ölçümle uyum bozulur):
- T_PX = 24: tam kare model girişinde (x 1280/W) beklenen insan boyu bunun altındaysa parça çalışır.
  Gerekçe: YOLO26n'in en ince çıkış adımı 8 px; 24 px = 3 ızgara hücresi. Eşik ölçüm verisine bakılmadan seçildi.
- Boy haritası: çalışan pencerelerdeki puanı >= P_GUC (0,5) insan tespitlerinden boy = max(yükseklik, genişlik),
  y_alt = kutunun alt kenarı. En az 8 nokta ve y_alt yayılımı >= 0,1*H gerekir. İki tur kırpmalı en küçük kareler:
  |ln(boy / tahmin)| < ln 1,5 olan noktalar tutulur.
- Harita yoksa: tam karedeki güçlü insanların model girişindeki boy medyanı < T_PX ise ya da hiç insan yoksa
  dört parçanın hepsi çalışır (küçük kişiyi kaçırmamak için temkinli seçim).
- Keşif: sahnenin ilk KESIF_BAS (10) karesi ve sonra her KESIF_ARALIK (50) karede bir tam 2x2 (5 çıkarım)
  çalışır; harita küçük kişilerle de beslenir.
- Nedensellik: şimdiki karenin tespitleri haritaya karar VERİLDİKTEN SONRA eklenir. Atlanan parça için tespit yoktur.
- Kamera yer değiştirirse harita geçersizdir: sifirla() çağrılmalı (kare boyutu değişince Tespitci kendisi sıfırlar).

Benzer fikirler yayında var (ör. AdaScale, ClusDet: ölçek/bölge seçimiyle çıkarımı azaltma). Buradaki tasarım,
sabit kamerada çalışma anında öğrenilen konum -> insan boyu haritasıyla parça seçimi ve eğitim gerektirmemesidir;
literatürle ayrıntılı karşılaştırma tamamlanmadı.
"""
from __future__ import annotations

import numpy as np

INSAN = 1


class SahneSecici:
    def __init__(self, t_px: float = 24.0, kesif_bas: int = 10, kesif_aralik: int = 50, p_guc: float = 0.5,
                 giris_gen: int = 1280):
        self.t_px, self.kesif_bas, self.kesif_aralik, self.p_guc = float(t_px), int(kesif_bas), int(kesif_aralik), float(p_guc)
        self.giris_gen = float(giris_gen)
        self.W = self.H = None
        self.boy: list[tuple[float, float]] = []
        self.t = 0

    def sifirla(self, W: int, H: int):
        """Yeni sahne (ya da kamera oynadı): harita ve sayaç sıfırlanır."""
        self.W, self.H = int(W), int(H)
        self.boy = []
        self.t = 0

    def harita(self):
        """(a, b) ya da None. boy ~ a * y_alt + b (özgün piksel)."""
        if len(self.boy) < 8:
            return None
        v = np.asarray(self.boy, np.float64)
        x, y = v[:, 0], v[:, 1]
        if np.ptp(x) < 0.1 * self.H:
            return None
        tut = np.ones(len(v), bool)
        for _ in range(2):
            a, b = np.polyfit(x[tut], y[tut], 1)
            r = y / np.maximum(a * x + b, 4)
            yeni = np.abs(np.log(r)) < np.log(1.5)
            if yeni.sum() >= 8 and np.ptp(x[yeni]) >= 0.1 * self.H:
                tut = yeni
        return np.polyfit(x[tut], y[tut], 1)

    def secim(self, tam_kutular, tam_puanlar, tam_siniflar, pencere_kutulari):
        """Çalışacak parça indeksleri (1..4). pencere_kutulari: [tam kare, parça1..4] (x0, y0, x1, y1).
        tam_*: tam karenin bu karedeki ham tespitleri (özgün piksel)."""
        n = len(pencere_kutulari) - 1
        hepsi = list(range(1, n + 1))
        if self.t < self.kesif_bas or self.t % self.kesif_aralik == 0:
            return hepsi
        olc = self.giris_gen / self.W
        h = self.harita()
        if h is None:
            ins = (np.asarray(tam_siniflar) == INSAN) & (np.asarray(tam_puanlar) >= self.p_guc)
            if not ins.any():
                return hepsi
            k = np.asarray(tam_kutular)[ins]
            hm = np.median(np.maximum(k[:, 3] - k[:, 1], k[:, 2] - k[:, 0])) * olc
            return hepsi if hm < self.t_px else []
        a, c = h
        sec = []
        for i in hepsi:
            _, y0, _, y1 = pencere_kutulari[i]
            bek = min(a * y0 + c, a * y1 + c)  # doğrusal harita: parçadaki en küçük beklenen boy uçlardadır
            if bek * olc < self.t_px:
                sec.append(i)
        return sec

    def ekle(self, calisan_tespitler):
        """Karar sonrası: GERÇEKTEN çalışan pencerelerin (k, p, s) ham tespitleri haritaya eklenir; sayaç ilerler."""
        for k, p, s in calisan_tespitler:
            m = (np.asarray(s) == INSAN) & (np.asarray(p) >= self.p_guc)
            for q in np.asarray(k)[m]:
                self.boy.append((float(q[3]), float(max(q[3] - q[1], q[2] - q[0]))))
        self.t += 1


if __name__ == "__main__":
    # Birim denetimi: uzak (üst) kişiler küçük, yakın (alt) kişiler büyük -> yalnız üst parçalar (1, 2) seçilmeli.
    W, H = 3280, 1845
    pk = [(0, 0, W, H), (0, 0, 1822, 1025), (1458, 0, 3280, 1025), (0, 820, 1822, 1845), (1458, 820, 3280, 1845)]
    s = SahneSecici()
    s.sifirla(W, H)
    s.t = 20
    for yb in np.linspace(300, 1800, 20):
        s.boy.append((float(yb), 30 + (yb - 300) / 1500 * 170))
    bos = np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)
    print("secim (beklenen [1, 2]):", s.secim(*bos, pk))
