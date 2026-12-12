# Z3 açık veri tekrarı: veri kaynağı ve lisans

Z3'ün açık veride tekrarı (ön kayıt: `docs/on_kayit_z3_acik.md`) MOTChallenge'ın beş sabit kamera dizisiyle yapıldı.
**Depoya görüntü ya da video konmadı.** Depoda yalnız dizi başına sayılar (`docs/sonuclar/z3_acik_dizi.csv`) ve her
tespitin puanı ile eşleşip eşleşmediği (`docs/sonuclar/z3_acik_tespitler.csv.gz`, görüntü ya da kutu koordinatı yok) var.

## Diziler

| Dizi | Görüntü (resmî video) | Etiket | Özgün çözünürlük | Kullanılan video | fps | Kare adımı |
|---|---|---|---|---|---|---|
| MOT17-02 | https://motchallenge.net/sequenceVideos/MOT17-02-raw.mp4 | MOT17 train `gt.txt` (MOT17-02-FRCNN klasörü) | 1920×1080 | 960×540 | 30 | 6 |
| MOT17-04 | https://motchallenge.net/sequenceVideos/MOT17-04-raw.mp4 | MOT17 train `gt.txt` (FRCNN klasörü) | 1920×1080 | 960×540 | 30 | 6 |
| MOT17-09 | https://motchallenge.net/sequenceVideos/MOT17-09-raw.mp4 | MOT17 train `gt.txt` (FRCNN klasörü) | 1920×1080 | 960×540 | 30 | 6 |
| MOT20-01 | https://motchallenge.net/sequenceVideos/MOT20-01-raw.mp4 | MOT20 train `gt.txt` | 1920×1080 | 960×540 | 25 | 5 |
| PETS09-S2L1 | https://motchallenge.net/sequenceVideos/PETS09-S2L1-raw.mp4 | MOT15 train `gt.txt` | 768×576 | 768×576 | 7 | 1 |

- Hepsi sabit kameradır. Etiketler MOTChallenge'ın resmî etiket arşivlerinden alındı (MOT15Labels, MOT17Labels,
  MOT20Labels; https://motchallenge.net/data/MOT15/, /MOT17/, /MOT20/).
- Resmî videolar MOT17/MOT20 için özgün çözünürlüğün yarısıdır (sıkıştırılmış); etiket kutuları video çözünürlüğüne
  ölçeklendi. Video kare sayıları `seqinfo.ini` içindeki `seqLength` ile birebir aynıdır (betik bunu denetler).
- İndirilen videoların SHA256 özetleri:

```
d560bc50e1942d5c7335c937c8ac513aa87bb41ea51ae21fa02f661151d5a066  MOT17-02-raw.mp4
ab0d2fc03bce5e112abe9a173de7a2d70b39875c0af3eca49d6160c6e317e495  MOT17-04-raw.mp4
44472faa5643b173fa9b0d4837d3018cd1f5c4a3f13ab4bc9f865cf552022f9d  MOT17-09-raw.mp4
0105c42857c50f73c6ec50d3456f9bb8a04cbe45944bf7bbc3c77dc755feeae8  MOT20-01-raw.mp4
e03a8d3ae953c640a2eb26bdeff8502111e8c5ac11e529f4dc67931dd548557e  PETS09-S2L1-raw.mp4
```

## Lisans

MOTChallenge veri sayfaları (MOT15, MOT17, MOT20; 12 Aralık 2026'da okundu) verinin "Creative Commons
Attribution-NonCommercial-ShareAlike 3.0 License (CC BY-NC-SA 3.0)" ile yayımlandığını yazar: atıf, ticari olmayan
kullanım ve aynı lisansla paylaşım şartı. Aynı sayfalara göre bazı diziler üçüncü taraf kaynaklardan alınmıştır ve
özgün kaynağın koşulları ek olarak geçerli olabilir; PETS09-S2L1 bunlardandır (kaynak:
http://www.cvg.rdg.ac.uk/PETS2009/a.html#s2). Bu yüzden görüntü/video depoya konmadı; yalnız ölçüm sonuçları var.

## Atıf

- A. Milan, L. Leal-Taixé, I. Reid, S. Roth, K. Schindler. "MOT16: A Benchmark for Multi-Object Tracking".
  arXiv:1603.00831, 2016. (MOT17 dizileri bu benchmark'ın dizileridir.)
- P. Dendorfer, H. Rezatofighi, A. Milan, J. Shi, D. Cremers, I. Reid, S. Roth, K. Schindler, L. Leal-Taixé.
  "MOT20: A benchmark for multi object tracking in crowded scenes". arXiv:2003.09003, 2020.
- L. Leal-Taixé, A. Milan, I. Reid, S. Roth, K. Schindler. "MOTChallenge 2015: Towards a Benchmark for Multi-Target
  Tracking". arXiv:1504.01942, 2015.
- PETS 2009 (PETS09-S2L1): MOT15 sayfası yalnız "Ferryman:2009:PETS" anahtarını verir (J. Ferryman ve ark., PETS
  2009). Tam künye birincil kaynaktan doğrulanmadı; yayımdan önce kontrol edilmeli.

Yazar ve başlıklar arXiv özet sayfalarından 12 Aralık 2026'da doğrulandı.

## Eğitim verisiyle çakışma (sızıntı)

Model eğitim zinciri: COCO → VisDrone → Okutama → NOMAD → karma (Tulpar, TEKNOFEST kareleri, NOMAD;
ayrıntı `model/README.md`). karma5 eğitim listesinde (48.834 satır) MOT, PETS ve VIRAT karesi aranmış, `MOT1|MOT2|PETS|S2L1|VIRAT`
deseni 0 eşleşme vermiştir. Ön kayıt yazılırken bu liste elde değildi ("bulunamadı, kesin değil" diye kaydedildi);
denetim koşudan sonra yapıldı. Üst zincirdeki COCO'nun bu dizileri içermediği doğrulanmadı.

## Yeniden üretim

```
# 1) videolar (toplam yaklaşık 79 MB) -> <video>/<dizi>-raw.mp4
for s in MOT17-02 MOT17-04 MOT17-09 MOT20-01 PETS09-S2L1; do
  curl -L -o <video>/$s-raw.mp4 https://motchallenge.net/sequenceVideos/$s-raw.mp4
done
# 2) etiketler: MOT15Labels, MOT17Labels, MOT20Labels arşivlerini <etiket> altına açın
# 3) koşu (takım klasöründe)
python src/analiz/z3_acik.py --model model/model.onnx --ad karma5_K1_best_kopya --video <video> --etiket <etiket> --cikti <klasör>
# 4) GA'yı depodaki tespit dosyasından yeniden hesaplama (görüntü gerekmez)
python src/analiz/bootstrap_durak.py --z3-acik
```
