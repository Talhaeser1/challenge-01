"""Z3 boy haritası: sabit kamerada sahneden insan boyunu öğrenip tespit puanını düzeltir.

Bağımlılık: yalnız numpy. Model ya da eğitim gerektirmez; ek çıkarım yapmaz (2x2 çıktısının üstünde çalışır).

Fikir: sabit kamerada bir insanın görüntüdeki boyu, ayağının bulunduğu satıra (y_alt) bağlıdır: uzak (üstte) küçük,
yakın (altta) büyük. Aynı sahnede daha önce görülen güvenilir insan tespitlerinden "boy = a * y_alt + b" doğrusu
kestirilir. Yeni bir insan tespitinin boyu bu beklentiye uyuyorsa puanı artırılır, çok uyumsuzsa düşürülür.

Kurallar (ön kayıtlı parametreler; kilitli testte ölçülen sürümle AYNI, değiştirilirse ölçümle uyum bozulur):
- Harita noktaları: önceki karelerin puanı >= 0,5 insan tespitleri; boy = max(yükseklik, genişlik) (yatan kişi
  cezalanmasın), y_alt = kutunun alt kenarı.
- Harita en az 8 nokta ve y_alt yayılımı >= 0,1*H ister; yoksa puanlar değişmez.
- İki tur kırpmalı en küçük kareler: |ln(boy / tahmin)| < ln 1,5 olan noktalar tutulur (kalan >= 8 ve yayılım
  >= 0,1*H ise).
- r = boy / beklenen (beklenen en az 4 px): 0,67 <= r <= 1,5 -> p ** 0,7; r < 0,4 ya da r > 2,5 -> p * 0,5.
- Yalnız insan sınıfının puanı değişir; taşıt kutuları ve kutu koordinatları olduğu gibi kalır.
- Nedensellik: şimdiki karenin tespitleri haritaya puan düzeltildikten SONRA eklenir (ham puanlarla).
- Kamera yer değiştirirse ya da sahne değişirse harita geçersizdir: sifirla() çağrılmalı.
- Üst sınır (en_cok_nokta = 2000): harita yalnız son 2000 noktayı tutar; saatlerce süren canlı akışta bellek ve
  polyfit süresi sınırsız büyümez. Ölçüm videolarında bir durakta biriken en çok nokta 797 idi (ayar bölümü), yani
  sınır ölçülen sonuçları değiştirmez (ayar 1007 + test 624 karede ölçüm koduyla puanlar birebir aynı çıktı).

Sınır: ardışık kareler ister. Birbirinden bağımsız tek karelerden oluşan bir test setinde (her kare ayrı sahne)
harita kurulamaz ya da yanlış sahneden öğrenir; bu yüzden jüri test setinde kullanılmaz (varsayılan kip 2x2).
"""
from __future__ import annotations

import numpy as np

INSAN = 1


class BoyHaritasi:
    def __init__(self, p_guc: float = 0.5, en_az: int = 8, yayilim: float = 0.1, kirp: float = 1.5,
                 uyum: tuple = (0.67, 1.5), uyum_us: float = 0.7, ayk: tuple = (0.4, 2.5), ayk_carpan: float = 0.5,
                 en_cok_nokta: int = 2000):
        self.p_guc, self.en_az, self.yayilim, self.kirp = float(p_guc), int(en_az), float(yayilim), float(kirp)
        self.uyum, self.uyum_us, self.ayk, self.ayk_carpan = uyum, float(uyum_us), ayk, float(ayk_carpan)
        self.en_cok_nokta = int(en_cok_nokta)
        self.W = self.H = None
        self.boy: list[tuple[float, float]] = []

    def sifirla(self, W: int, H: int):
        """Yeni sahne (ya da kamera oynadı): harita silinir."""
        self.W, self.H = int(W), int(H)
        self.boy = []

    def harita(self):
        """(a, b) ya da None. boy ~ a * y_alt + b (özgün piksel)."""
        if len(self.boy) < self.en_az:
            return None
        v = np.array(self.boy)
        x, y = v[:, 0], v[:, 1]
        if np.ptp(x) < self.yayilim * self.H:  # y_alt yayılımı yoksa eğim tanımsız
            return None
        tut = np.ones(len(v), bool)
        for _ in range(2):
            a, b = np.polyfit(x[tut], y[tut], 1)
            r = y / np.maximum(a * x + b, 4)
            yeni = np.abs(np.log(r)) < np.log(self.kirp)
            if yeni.sum() >= self.en_az and np.ptp(x[yeni]) >= self.yayilim * self.H:
                tut = yeni
        return np.polyfit(x[tut], y[tut], 1)

    def uygula(self, kutular, puanlar, siniflar):
        """Düzeltilmiş puanlar (yeni dizi). Harita yoksa puanlar aynen döner. Haritayı DEĞİŞTİRMEZ."""
        puanlar = np.array(puanlar, copy=True)
        ins = np.asarray(siniflar) == INSAN
        if not ins.any():
            return puanlar
        h = self.harita()
        if h is None:
            return puanlar
        a, b = h
        K = np.asarray(kutular, np.float32)[ins]
        P = puanlar[ins].astype(np.float32)
        bek = np.maximum(a * K[:, 3] + b, 4)
        r = np.maximum(K[:, 3] - K[:, 1], K[:, 2] - K[:, 0]) / bek
        iy = (r >= self.uyum[0]) & (r <= self.uyum[1])
        kt = (r < self.ayk[0]) | (r > self.ayk[1])
        P[iy] = P[iy] ** self.uyum_us
        P[kt] = P[kt] * self.ayk_carpan
        puanlar[ins] = P
        return puanlar

    def ekle(self, kutular, puanlar, siniflar):
        """Karar sonrası: bu karenin HAM (düzeltilmemiş) güçlü insan tespitleri haritaya eklenir."""
        m = (np.asarray(siniflar) == INSAN) & (np.asarray(puanlar) >= self.p_guc)
        for k in np.asarray(kutular, np.float32)[m]:
            self.boy.append((float(k[3]), float(max(k[3] - k[1], k[2] - k[0]))))
        if len(self.boy) > self.en_cok_nokta:  # yalnız en yeni noktalar tutulur (uzun canlı akışta bellek/süre sınırı)
            del self.boy[:len(self.boy) - self.en_cok_nokta]

    def kare(self, kutular, puanlar, siniflar, W: int, H: int):
        """Bir kare: (gerekirse sıfırla) -> uygula -> ekle. Döndürür: düzeltilmiş puanlar."""
        if self.W != W or self.H != H:
            self.sifirla(W, H)
        yeni = self.uygula(kutular, puanlar, siniflar)
        self.ekle(kutular, puanlar, siniflar)
        return yeni


if __name__ == "__main__":
    # Birim denetimi: uzak (üst) küçük, yakın (alt) büyük kişilerle harita kurulur; uyumlu kutunun puanı artar,
    # beklenenden çok küçük kutunun puanı yarıya iner.
    W, H = 3280, 1845
    bh = BoyHaritasi()
    bh.sifirla(W, H)
    for yb in np.linspace(300, 1800, 20):
        boy = 30 + (yb - 300) / 1500 * 170
        bh.ekle(np.array([[100, yb - boy, 100 + boy / 3, yb]], np.float32), np.array([0.9]), np.array([INSAN]))
    k = np.array([[500, 1000, 540, 1100], [500, 1790, 510, 1800]], np.float32)
    print("puanlar (beklenen ~0.38 -> 0.51, 0.40 -> 0.20):", bh.uygula(k, np.array([0.38, 0.40], np.float32),
                                                                      np.array([INSAN, INSAN])))
