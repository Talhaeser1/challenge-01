#!/usr/bin/env python3
"""Gözcü — kamera doğrulama (IMX219, CSI): hangi modlar var, her mod sensörün TAMAMINI mı görüyor yoksa ORTASINI mı
kırpıyor, saniyede kaç kare geliyor?

*** KARTTA DENENMEDİ. ***  T3'ün uzaktan erişim kartlarına kamera takılamadığı için bu betik kartta çalıştırılmadı
(kameranın karta takıldığı düzen için hazır duruyor). Dizüstünde yalnız `--karsilastir` (iki görüntüden görüş
alanı hesabı) ve çıktı ayrıştırıcıları örnek metinlerle sınandı. v4l2-ctl / media-ctl çağrıları kartta ilk kez çalışacak.

NEDEN: TI Edge AI ve T3 kurulum betiğinin varsayılanı 1920x1080'dir (`format = [fmt:SRGGB8_1X8/1920x1080]`).
Linux imx219 sürücüsünde bu mod "1080P 30fps cropped" = sensörün ortasından kırpımdır (3280x2464'ün yalnız
%58,5 x %43,8'i). Bizim ölçümlerimiz 3280 tam alan varsayımıyla yapıldı.
Sürücüdeki modlar (ana hat çekirdek; kartın çekirdeği farklı olabilir -> DOĞRULANMADI):
  3280x2464  tam alan, 15 fps (2 şerit)      1920x1080  ORTA KIRPIM, 30 fps
  1640x1232  2x2 birleştirme, tam alan, 60 fps (çözünürlük yarı)      640x480  kırpım + birleştirme

ÜÇ AŞAMA:
  1) python3 kamera_dogrula.py
       Yalnız OKUR, hiçbir ayarı değiştirmez. Aygıtları, modları, o anki biçimi ve sensörün KIRPMA DİKDÖRTGENİNİ
       listeler; kırpma dikdörtgeninden "tam alan / kırpım" hükmü verir.
  2) sudo python3 kamera_dogrula.py --kare-al
       Her modu sırayla kurar (sensör biçimini DEĞİŞTİRİR, sonunda eskiye döndürür), birer kare alıp PNG yazar,
       fps ölçer, kareleri en büyük modla karşılaştırıp görüş alanı oranını hesaplar.
       O sırada kamerayı kullanan başka süreç (canli_3280.py, gst-launch) OLMAMALI (EBUSY verir).
     Mod kurma artık sensör + CSI köprüsü + ticsi2rx'in ÜÇÜNE birden yapılır (TI edgeai-gst-apps
     scripts/setup_cameras.sh yolu) ve geri okunup denetlenir. `--birak 3280x2464`: sonda eskiye dönmez.
  2b) sudo python3 kamera_dogrula.py --mod-kur 3280x2464
       Yalnız modu kurar + geri okur. canli_3280.py bunu kendisi de yapar (--sensor-modu kur, varsayılan).
  3) python kamera_dogrula.py --karsilastir tam.png diger.png
       Yalnız hesap; iki kareden "diger, tam'ın yüzde kaçını görüyor" (dizüstünde de çalışır).

GÖZLE DENETİM (en güvenilir yol, 2 dakika): kamerayı sabitle. 3280x2464 karesinin SOL ve SAĞ kenarına yakın iki belirgin
nesne koy (ör. iki şişe). Aynı sahnede 1920x1080 karesi al. Şişeler görünmüyorsa o mod ORTA KIRPIMDIR.
1640x1232 karesinde ikisi de kenarda duruyorsa o mod tam alandır (ama çözünürlük yarıdır).

Kullanılan komutların kaynağı:
  * `media-ctl -V '"imx219 5-0010":0[fmt:SRGGB8_1X8/640x480 field:none]'`, `v4l2-ctl -d /dev/video-imx219-cam0
    --list-formats`, aygıt adları /dev/video-imx219-cam0 ve /dev/v4l-imx219-subdev0, `sudo /usr/local/bin/gem-camera-setup`:
    T3 Gemstone kamera belgesi (docs.t3gemstone.org/tr/boards/o1/peripherals/camera). Varlık adındaki "5-0010"
    karta göre değişebilir; betik adı `media-ctl -p` çıktısından okur.
  * v4l2-ctl'in --list-devices, --list-formats-ext, --list-subdev-mbus-codes, --list-subdev-framesizes,
    --get-subdev-fmt, --get-subdev-selection, --set-fmt-video, --stream-mmap, --stream-count, --stream-skip,
    --stream-to seçenekleri v4l-utils'in standart seçenekleridir; karttaki v4l-utils sürümünde hepsinin bulunduğu
    ve çıktı biçimi DOĞRULANMADI. Bir komut hata verirse betik durmaz, hatayı yazar ve sürer.
  * Yalnız sensör ayağının biçimini değiştirmenin yettiği (aradaki CSI köprüsünün kendiliğinden uyduğu): T3
    belgesindeki 640x480 örneğinden çıkarım -> 3280x2464 için DOĞRULANMADI. "Broken pipe / EPIPE" hatası gelirse
    `media-ctl -p` çıktısındaki ara varlıkların (cdns csi2rx, ti csi2rx) ayaklarına da aynı biçim verilmelidir.
"""
from __future__ import annotations

import argparse
import glob
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

SENSOR_W, SENSOR_H = 3280, 2464
VARSAYILAN_MODLAR = "3280x2464,1920x1080,1640x1232"
MBUS = {8: "SRGGB8_1X8", 10: "SRGGB10_1X10"}
FOURCC = {8: "RGGB", 10: "RG10"}  # V4L2 piksel biçimi adları (SRGGB8, SRGGB10)


def kos(komut, zaman_asimi=60, sessiz=False):
    """Komutu çalıştırır; (çıkış kodu, stdout+stderr). Araç yoksa ya da hata verirse durmaz."""
    if not sessiz:
        print("\n$ " + " ".join(komut), flush=True)
    if shutil.which(komut[0]) is None:
        print(f"  [YOK] '{komut[0]}' bulunamadı (kartta: sudo apt install v4l-utils)")
        return 127, ""
    try:
        r = subprocess.run(komut, capture_output=True, text=True, timeout=zaman_asimi)
        cikti = (r.stdout or "") + (r.stderr or "")
        if not sessiz:
            print("  " + cikti.strip().replace("\n", "\n  ")[:6000])
            if r.returncode:
                print(f"  [HATA] çıkış kodu {r.returncode}")
        return r.returncode, cikti
    except subprocess.TimeoutExpired:
        print(f"  [ZAMAN AŞIMI] {zaman_asimi} sn içinde bitmedi (kare gelmiyor olabilir)")
        return 124, ""


# ---- çıktı ayrıştırıcılar (kartsız, örnek metinle sınandı) ---------------------------------------------
def sensor_bul(media_metni):
    """media-ctl -p çıktısından imx219 varlık adını, alt aygıtını, biçimini ve kırpma dikdörtgenini çıkarır."""
    m = re.search(r"entity\s+\d+:\s+(imx219[^\(\n]*?)\s*\(", media_metni)
    if not m:
        return None
    blok = media_metni[m.start():]
    son = re.search(r"\n- entity\s+\d+:", blok[10:])
    blok = blok[: son.start() + 10] if son else blok
    alt = re.search(r"device node name\s+(\S+)", blok)
    fmt = re.search(r"fmt:(\w+)/(\d+)x(\d+)", blok)
    krp = re.search(r"crop:\((\d+),(\d+)\)/(\d+)x(\d+)", blok)
    return {"varlik": m.group(1).strip(), "altaygit": alt.group(1) if alt else None,
            "bicim": (fmt.group(1), int(fmt.group(2)), int(fmt.group(3))) if fmt else None,
            "kirpma": tuple(int(x) for x in krp.groups()) if krp else None}


# ---- sensör + CSI zincirini bir moda kurma (2026-12-11, hata avı 4-B2) -----------------------------------
# Kaynak (TI birincil, GitHub): TexasInstruments/edgeai-gst-apps, scripts/setup_cameras.sh, setup_imx219(),
# UB953'süz (doğrudan CSI) dal. Orada biçim ÜÇ varlığa birden verilir:
#   media-ctl -d $media_id --set-v4l2 '"imx219 <ad>":0 [fmt:SRGGB8_1X8/1920x1080]'
#   media-ctl -d $media_id --set-v4l2 '"<csi-bridge varlığı>":0 [fmt:...]'
#   media-ctl -d $media_id --set-v4l2 '"<...ticsi2rx>":0 [fmt:...]'
# Köprü adı: `media-ctl -p -e "imx219 <ad>" | grep csi-bridge`; ticsi2rx adı: `media-ctl -p -e "<köprü>" | grep ticsi2rx"`.
# T3 belgesi (docs.t3gemstone.org/tr/boards/o1/peripherals/camera) yalnız sensör satırını verir:
#   media-ctl -V '"imx219 5-0010":0[fmt:SRGGB8_1X8/640x480 field:none]'
# (-V = --set-v4l2). Bu sözdizimi iki kaynakta da aynı; 3280x2464 DEĞERİYLE hiçbir TI/T3 belgesinde örnek YOK ->
# 3280x2464'ün bu zincirden geçtiği KARTTA DOĞRULANMADI. 3280x1845 sensör modu DEĞİLDİR (imx219 modları 3280x2464,
# 1920x1080, 1640x1232, 640x480); 3280x1845 kırpımı canli_3280.py'de yazılımla (kirp_169) yapılır.
def zincir_bul(media, sensor_adi):
    """imx219 -> csi-bridge -> ticsi2rx varlık adları (TI setup_cameras.sh ile aynı yol). Bulunamayan None."""
    _, s_metin = kos(["media-ctl", "-d", media, "-p", "-e", sensor_adi], sessiz=True)
    kopru = re.search(r'"([^"]*csi-bridge[^"]*)"', s_metin)
    kopru = kopru.group(1) if kopru else None
    rx = None
    if kopru:
        _, k_metin = kos(["media-ctl", "-d", media, "-p", "-e", kopru], sessiz=True)
        m = re.search(r'"([^"]*ticsi2rx)"', k_metin)
        rx = m.group(1) if m else None
    return kopru, rx


def varlik_bicimi(media, ad):
    """`media-ctl -p -e <ad>` çıktısındaki ilk (ayak 0) biçim: ('SRGGB8_1X8', 3280, 2464) ya da None."""
    _, metin = kos(["media-ctl", "-d", media, "-p", "-e", ad], sessiz=True)
    m = re.search(r"fmt:(\w+)/(\d+)x(\d+)", metin)
    return (m.group(1), int(m.group(2)), int(m.group(3))) if m else None


def elle_komutlar(w, h, bit=8, media="/dev/media0", sensor='imx219 5-0010', kopru="<csi-bridge varlığı>",
                  rx="<...ticsi2rx varlığı>"):
    f = f"[fmt:{MBUS[bit]}/{w}x{h} field:none]"
    return "\n".join([f"  sudo media-ctl -d {media} -p        # varlık adlarını buradan oku",
                      f"  sudo media-ctl -d {media} -V '\"{sensor}\":0{f}'",
                      f"  sudo media-ctl -d {media} -V '\"{kopru}\":0{f}'",
                      f"  sudo media-ctl -d {media} -V '\"{rx}\":0{f}'",
                      f"  sudo media-ctl -d {media} -p -e '{sensor}' | grep fmt   # {w}x{h} yazmalı"])


def sensor_modu_kur(w, h, bit=8, media=None, yaz=True):
    """Sensörü ve CSI zincirini (köprü + ticsi2rx) w x h moduna kurar, GERİ OKUYUP denetler.
    Başarısızsa RuntimeError (içinde elle çalıştırılacak komutlar). Sessizce başka moda düşmez.
    KARTTA DENENMEDİ."""
    if shutil.which("media-ctl") is None:
        raise RuntimeError("media-ctl yok (kartta: sudo apt install v4l-utils).\n" + elle_komutlar(w, h, bit))
    sensor = None
    for m in ([media] if media else sorted(glob.glob("/dev/media*"))):
        _, metin = kos(["media-ctl", "-d", m, "-p"], sessiz=True)
        b = sensor_bul(metin)
        if b:
            sensor, media = b, m
            break
    if sensor is None:
        raise RuntimeError("imx219 varlığı hiçbir /dev/media* içinde bulunamadı (kamera tanınmamış, ya da "
                           "/dev/media* okuma izni yok -> root ile çalıştır).\n" + elle_komutlar(w, h, bit))
    kopru, rx = zincir_bul(media, sensor["varlik"])
    varliklar = [sensor["varlik"]] + [v for v in (kopru, rx) if v]
    if yaz:
        print(f"[sensör modu] {media}: {' -> '.join(varliklar)}  =>  {MBUS[bit]}/{w}x{h}", flush=True)
        if not (kopru and rx):
            print("  UYARI: CSI köprüsü / ticsi2rx varlığı bulunamadı; yalnız sensör ayarlanıyor (T3 belgesindeki "
                  "tek satır). Akış 'Broken pipe' verirse elle komutlara bak.", flush=True)
    f = f"[fmt:{MBUS[bit]}/{w}x{h} field:none]"
    for v in varliklar:
        kod, cikti = kos(["media-ctl", "-d", media, "-V", f'"{v}":0{f}'], sessiz=not yaz)
        if kod:
            raise RuntimeError(f"media-ctl '{v}' biçimini kabul etmedi (kod {kod}): {cikti.strip()[:300]}\n"
                               "'Device or resource busy' ise kamerayı kullanan başka süreç var.\n"
                               + elle_komutlar(w, h, bit, media, sensor["varlik"], kopru or "<köprü>", rx or "<rx>"))
    for v in varliklar:  # geri oku: sürücü en yakın moda yuvarlamış olabilir (ör. 1920x1080)
        b = varlik_bicimi(media, v)
        if b is None or b[1:] != (w, h) or b[0] != MBUS[bit]:
            raise RuntimeError(f"'{v}' {MBUS[bit]}/{w}x{h} istendi, okunan: {b}. Sürücü bu modu desteklemiyor "
                               "ya da başka moda yuvarladı.\n"
                               + elle_komutlar(w, h, bit, media, sensor["varlik"], kopru or "<köprü>", rx or "<rx>"))
    if yaz:
        print(f"[sensör modu] tamam: {len(varliklar)} varlık {w}x{h} (geri okundu)", flush=True)
    return {"media": media, "varliklar": varliklar, "bicim": (MBUS[bit], w, h)}


def secim_ayristir(metin):
    """v4l2-ctl --get-subdev-selection çıktısından (sol, üst, genişlik, yükseklik)."""
    m = re.search(r"Left\s+(\d+),\s*Top\s+(\d+),\s*Width\s+(\d+),\s*Height\s+(\d+)", metin)
    return tuple(int(x) for x in m.groups()) if m else None


def kirpma_hukmu(kirpma, cikis_w=None, cikis_h=None):
    """Kırpma dikdörtgeninden sade hüküm."""
    if not kirpma:
        return "kırpma dikdörtgeni okunamadı -> gözle denetim ya da --kare-al gerekir"
    sol, ust, w, h = kirpma
    oy, od = 100.0 * w / SENSOR_W, 100.0 * h / SENSOR_H
    yazi = f"sensörün okunan bölgesi: sol {sol}, üst {ust}, {w}x{h} = yatay %{oy:.1f}, dikey %{od:.1f}"
    if oy > 97 and od > 97:
        yazi += "  => TAM ALAN"
        if cikis_w and cikis_w < 0.9 * w:
            yazi += f" (çıkış {cikis_w}x{cikis_h}: piksel birleştirme var, çözünürlük düşük)"
    else:
        yazi += "  => KIRPIM (sensörün tamamı görünmüyor)"
    return yazi


# ---- görüş alanı karşılaştırma (dizüstünde sınandı) ---------------------------------------------------
def karsilastir(tam_yol, diger_yol):
    """'diger' karesinin, 'tam' karesinin hangi bölümünü gördüğünü öznitelik eşleştirmeyle bulur.
    Aynı sahne, sabit kamera gerekir. Düz duvar/gökyüzü gibi dokusuz sahnede çalışmaz."""
    import cv2
    import numpy as np

    a, b = cv2.imread(str(tam_yol), cv2.IMREAD_GRAYSCALE), cv2.imread(str(diger_yol), cv2.IMREAD_GRAYSCALE)
    if a is None or b is None:
        return {"durum": "görüntü okunamadı"}
    oa, ob = 1640.0 / a.shape[1], 1100.0 / b.shape[1]
    ak = cv2.resize(a, None, fx=oa, fy=oa, interpolation=cv2.INTER_AREA)
    bk = cv2.resize(b, None, fx=ob, fy=ob, interpolation=cv2.INTER_AREA)
    orb = cv2.ORB_create(nfeatures=6000)
    ka, da = orb.detectAndCompute(ak, None)
    kb, db = orb.detectAndCompute(bk, None)
    if da is None or db is None or len(ka) < 30 or len(kb) < 30:
        return {"durum": "yeterli öznitelik yok (sahne dokusuz ya da çok karanlık)"}
    ciftler = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(db, da, k=2)
    iyi = [m for m, n in (c for c in ciftler if len(c) == 2) if m.distance < 0.75 * n.distance]
    if len(iyi) < 25:
        return {"durum": f"eşleşme az ({len(iyi)}); sahne değişmiş ya da dokusuz olabilir"}
    pb = np.float32([kb[m.queryIdx].pt for m in iyi]) / ob  # diger, özgün piksel
    pa = np.float32([ka[m.trainIdx].pt for m in iyi]) / oa  # tam, özgün piksel
    M, ic = cv2.estimateAffinePartial2D(pb, pa, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    if M is None or ic is None or int(ic.sum()) < 20:
        return {"durum": "dönüşüm bulunamadı"}
    hb, wb = b.shape[:2]
    ha, wa = a.shape[:2]
    kose = (M @ np.float32([[0, 0, 1], [wb, 0, 1], [wb, hb, 1], [0, hb, 1]]).T).T
    x0, y0, x1, y1 = kose[:, 0].min(), kose[:, 1].min(), kose[:, 0].max(), kose[:, 1].max()
    olcek = float(np.hypot(M[0, 0], M[1, 0]))  # diger'in 1 pikseli tam'da kaç piksel
    yatay, dikey = 100.0 * (x1 - x0) / wa, 100.0 * (y1 - y0) / ha
    if yatay > 93 and dikey > 93:
        huk = "AYNI GÖRÜŞ ALANI (tam alan)"
    elif yatay > 93:
        huk = "yatayda tam, dikeyde kırpım (ör. 16:9 şerit)"
    else:
        huk = "KIRPIM: bu mod sahnenin yalnız bir bölümünü görüyor"
    return {"durum": "tamam", "eslesme": int(ic.sum()), "yatay_yuzde": round(float(yatay), 1),
            "dikey_yuzde": round(float(dikey), 1), "sol_ust_tam_karede": [round(float(x0)), round(float(y0))],
            "olcek": round(olcek, 3), "hukum": huk,
            "not": "olcek ~1.0: özgün piksel (kırpım); ~2.0: 2x2 piksel birleştirme (çözünürlük yarı)"}


# ---- kare alma -----------------------------------------------------------------------------------------
def ham_png(ham_yol, w, h, bit, png_yol):
    """Ham Bayer dosyasını renkli PNG'ye çevirir (ISP yok: renkler soluk/yeşilimsi olabilir, görüş alanı için yeter)."""
    import cv2
    import numpy as np

    veri = np.fromfile(str(ham_yol), dtype=np.uint8 if bit == 8 else "<u2")
    if veri.size < w * h:
        return f"ham dosya kısa: {veri.size} < {w * h} (satır dolgusu ya da farklı biçim olabilir)"
    ham = veri[: w * h].reshape(h, w)
    if bit != 8:
        ham = (ham >> (bit - 8)).astype(np.uint8)
    kod = getattr(cv2, "COLOR_BayerRGGB2BGR", cv2.COLOR_BayerBG2BGR)  # sensör deseni RGGB varsayıldı
    bgr = cv2.cvtColor(ham, kod).astype(np.float32)
    ort = bgr[::8, ::8].reshape(-1, 3).mean(axis=0) + 1e-6
    bgr = np.clip(bgr * (ort.mean() / ort), 0, 255) / 255.0
    cv2.imwrite(str(png_yol), (255.0 * np.power(bgr, 1 / 2.2)).astype(np.uint8))
    return None


def fps_olc(aygit, n1=10, n2=40):
    """İki ayrı çekimin süre farkından fps: (n2-n1)/(t2-t1). Açılış süresi böylece düşer."""
    sure = []
    for n in (n1, n2):
        t = time.perf_counter()
        kod, _ = kos(["v4l2-ctl", "-d", aygit, "--stream-mmap", f"--stream-count={n}"], zaman_asimi=90, sessiz=True)
        if kod:
            return None
        sure.append(time.perf_counter() - t)
    return (n2 - n1) / max(sure[1] - sure[0], 1e-6)


def kare_al(s, sensor, media):
    cikti = Path(s.cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    onceki = sensor["bicim"]
    alinan = {}
    for mod in s.modlar.split(","):
        w, h = (int(x) for x in mod.lower().split("x"))
        print(f"\n================ MOD {w}x{h}, {s.bit} bit ================")
        try:  # sensör + CSI köprüsü + ticsi2rx (TI setup_cameras.sh yolu), geri okuyarak denetler
            sensor_modu_kur(w, h, s.bit, media)
        except RuntimeError as h_:
            print(f"  bu mod kurulamadı, atlanıyor:\n  {h_}")
            continue
        kos(["v4l2-ctl", "-d", s.aygit, f"--set-fmt-video=width={w},height={h},pixelformat={FOURCC[s.bit]}"])
        _, sec = kos(["v4l2-ctl", "-d", sensor["altaygit"], "--get-subdev-selection", "pad=0,target=crop"])
        print("  HÜKÜM (sürücünün bildirdiği kırpma):", kirpma_hukmu(secim_ayristir(sec), w, h))
        damga = time.strftime("%Y%m%d_%H%M%S")
        ham = cikti / f"kare_{w}x{h}_{s.bit}bit_{damga}.raw"
        kod, _ = kos(["v4l2-ctl", "-d", s.aygit, "--stream-mmap", "--stream-skip=8", "--stream-count=1",
                      f"--stream-to={ham}"], zaman_asimi=60)
        if kod or not ham.is_file():
            print("  kare alınamadı. 'Broken pipe' ise ara varlıkların biçimi de ayarlanmalı (dosya başındaki nota bak); "
                  "'Device or resource busy' ise kamerayı kullanan başka süreç var.")
            continue
        png = ham.with_suffix(".png")
        hata = ham_png(ham, w, h, s.bit, png)
        print("  " + (f"PNG yazılamadı: {hata}" if hata else f"kare: {png}"))
        if not hata:
            alinan[(w, h)] = png
        fps = fps_olc(s.aygit)
        print(f"  ÖLÇÜLEN FPS: {fps:.1f}" if fps else "  fps ölçülemedi")
    if s.birak:
        print(f"\n---- --birak: kamera {s.birak} moduna kurulup öyle bırakılıyor (canli_3280.py için) ----")
        bw, bh = (int(x) for x in s.birak.lower().split("x"))
        try:
            sensor_modu_kur(bw, bh, s.bit, media)
        except RuntimeError as h_:
            print(f"  HATA: {h_}")
    elif onceki:
        print("\n---- eski biçime dönülüyor (kalıcı 3280x2464 için --birak 3280x2464) ----")
        ob = {v: k for k, v in MBUS.items()}.get(onceki[0])
        try:
            if ob is None:
                raise RuntimeError(f"bilinmeyen eski biçim {onceki[0]}")
            sensor_modu_kur(onceki[1], onceki[2], ob, media)
        except RuntimeError as h_:
            print(f"  eski biçime dönülemedi: {h_}")
    if len(alinan) >= 2:
        en_buyuk = max(alinan, key=lambda k: k[0] * k[1])
        print(f"\n================ GÖRÜŞ ALANI KARŞILAŞTIRMASI (referans {en_buyuk[0]}x{en_buyuk[1]}) ================")
        for k, yol in alinan.items():
            if k != en_buyuk:
                print(f"  {k[0]}x{k[1]}: {karsilastir(alinan[en_buyuk], yol)}")
        print("  Beklenen (ana hat sürücüye göre): 1920x1080 -> yatay ~%58,5, dikey ~%43,8, ölçek ~1,0 (KIRPIM); "
              "1640x1232 -> ~%100, ölçek ~2,0 (tam alan, yarı çözünürlük).")
    print(f"\nKareler silinmedi: {cikti}  (PNG'leri bilgisayara kopyalayıp gözle de bak)")


def main():
    a = argparse.ArgumentParser(description="IMX219 kamera modlarını ve görüş alanını doğrular (KARTTA DENENMEDİ)")
    a.add_argument("--aygit", default="/dev/video-imx219-cam0", help="video aygıtı (T3 belgesindeki ad)")
    a.add_argument("--kare-al", action="store_true", help="her modu kur, kare al, fps ölç (sensör biçimini DEĞİŞTİRİR)")
    a.add_argument("--modlar", default=VARSAYILAN_MODLAR, help="virgülle GxY listesi")
    a.add_argument("--bit", type=int, default=8, choices=(8, 10), help="Bayer bit derinliği")
    a.add_argument("--cikti", default="kamera_kareleri", help="karelerin yazılacağı klasör (silinmez)")
    a.add_argument("--karsilastir", nargs=2, metavar=("TAM", "DIGER"), help="yalnız iki görüntüyü karşılaştır")
    a.add_argument("--mod-kur", metavar="GxY", help="yalnız sensör+CSI zincirini bu moda kur, geri oku, çık "
                   "(ör. 3280x2464; root ister). Kurulamazsa çıkış kodu 2 ve elle komutlar")
    a.add_argument("--birak", metavar="GxY", help="--kare-al bitince eski moda DÖNME, bu moda kurup bırak "
                   "(ör. 3280x2464)")
    s = a.parse_args()

    if s.karsilastir:
        print(karsilastir(*s.karsilastir))
        return 0
    if s.mod_kur:
        w, h = (int(x) for x in s.mod_kur.lower().split("x"))
        try:
            sensor_modu_kur(w, h, s.bit)
        except RuntimeError as h_:
            print(f"HATA: kamera {w}x{h} moduna kurulamadı:\n{h_}")
            return 2
        return 0

    print("KARTTA DENENMEDİ betik. Hiçbir çıktıyı 'kesin' sayma; şüphede gözle denetim yap (dosya başındaki yöntem).")
    if not Path(s.aygit).exists():
        print(f"\n[UYARI] {s.aygit} yok. Kamera tanınmamış olabilir:"
              "\n  1) /boot/uEnv.txt 'overlays=' satırının sonuna k3-am67a-t3-gem-o1-csi0-imx219.dtbo ekli mi? (CSI1 ise csi1)"
              "\n  2) sudo reboot, sonra: sudo /usr/local/bin/gem-camera-setup"
              "\n  3) dmesg | grep -i imx219   (sensör I2C'de görülüyor mu, şerit kablo yönü doğru mu)")
    kos(["v4l2-ctl", "--list-devices"])
    medyalar = sorted(glob.glob("/dev/media*"))
    sensor, media = None, None
    for m in medyalar:
        _, metin = kos(["media-ctl", "-d", m, "-p"])
        bulunan = sensor_bul(metin)
        if bulunan and sensor is None:
            sensor, media = bulunan, m
    if not medyalar:
        print("\n/dev/media* yok (bu makine kart değil ya da kamera sürücüsü yüklenmemiş).")
    kos(["v4l2-ctl", "-d", s.aygit, "--list-formats-ext"])
    kos(["v4l2-ctl", "-d", s.aygit, "--get-fmt-video"])
    if sensor is None:
        print("\nSONUÇ: imx219 varlığı bulunamadı; mod ve kırpma bilgisi okunamadı.")
        return 1
    print(f"\nsensör varlığı: \"{sensor['varlik']}\"  alt aygıt: {sensor['altaygit']}  ortam aygıtı: {media}")
    alt = sensor["altaygit"]
    if alt:
        kos(["v4l2-ctl", "-d", alt, "--list-subdev-mbus-codes", "0"])
        for kod in ("0x3014", "0x300f"):  # MEDIA_BUS_FMT_SRGGB8_1X8, MEDIA_BUS_FMT_SRGGB10_1X10
            kos(["v4l2-ctl", "-d", alt, "--list-subdev-framesizes", f"pad=0,code={kod}"])
        kos(["v4l2-ctl", "-d", alt, "--get-subdev-fmt", "0"])
        _, sec = kos(["v4l2-ctl", "-d", alt, "--get-subdev-selection", "pad=0,target=crop"])
        kirpma = secim_ayristir(sec) or sensor["kirpma"]
    else:
        kirpma = sensor["kirpma"]
    print("\n================ ŞU ANKİ DURUM ================")
    if sensor["bicim"]:
        print(f"  sensör biçimi: {sensor['bicim'][0]} {sensor['bicim'][1]}x{sensor['bicim'][2]}")
    print("  " + kirpma_hukmu(kirpma, *(sensor["bicim"][1:] if sensor["bicim"] else (None, None))))
    print("  Gözcü için istenen: 3280x2464 TAM ALAN (canli_3280.py bunu 3280x1845'e kırpar).")
    if s.kare_al:
        kare_al(s, sensor, media)
    else:
        print("\nSıradaki: sudo python3 kamera_dogrula.py --kare-al   (her modda kare + fps + görüş alanı karşılaştırması)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
