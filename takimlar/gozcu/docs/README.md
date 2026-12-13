# docs/

- `duzenek.jpg` — kart + kamera düzeneğinin fotoğrafı. **Henüz yok**; kart gelince eklenecek.
- `test_seti_plani.md` — **eski plan** (teslimde NOMAD kullanıldı; güncel bilgi `test-seti/README.md`)
- `demo_senaryosu.md` — demo videosunun çekim planı
- `kisisel_veri.md` — kişisel veri durumu (Z3 ölçümündeki kendi çekimlerimiz, demo videosu, test seti)
- `on_kayit_z3.md` — Z3 boy haritası ön kaydının sadeleştirilmiş kopyası (SHA256 özetleriyle)
- `sonuclar/` — Z3 kilitli testinin durak bazında görüntüsüz verisi (CSV); `src/analiz/bootstrap_durak.py` ile yeniden hesaplanır
- `on_kayit_z3_acik.md` — Z3 açık veri tekrarının ön kaydı (EK v9.15, sadeleştirilmiş, SHA256 özetleriyle)
- `veri_kaynagi_acik.md` — açık veri tekrarındaki MOTChallenge dizileri: kaynak, lisans (CC BY-NC-SA 3.0), atıf, yeniden üretim
- `sonuclar/z3_acik_dizi.csv`, `sonuclar/z3_acik_tespitler.csv.gz` — açık veri tekrarının dizi başına sayıları ve tespit puanları; `src/analiz/bootstrap_durak.py --z3-acik` ile yeniden hesaplanır
- `z3_ablasyon.md` — Z3 ek çözümlemesi (ablasyon): kazancın kaynağı, ısınma, kişi boyu dilimi, maliyet (betimleyici, EK v9.17); sızıntı denetimi (EK v9.21a)
- `kazanc_acilimi.md` — 2x2 kazancının açılımı (boy dilimleri, eşli/aktör-kümeli bootstrap, görülmemiş 99 kare) ve bütçeli parça seçici (tutmadı, EK v9.22)
- `z3_kucultme.md` — Eğitim 1280 px. MOT K1 (özgün 1920×1080 px ızgara, tam ×0,390, parça ×0,702 (kart oranı)) · MOT K2 (tam kare girişinde ortanca insan boyu 16 px) · Kendi sabit kamera videomuz (3280×1845 px, tam ×0,390, parça ×0,702). Sabit ortanca, Lee-2016 ve boy dilimleri ile sabit yanlış alarm sonuçları (EK v9.19, `sonuclar/z3_kucultme_sonuc.json`, `src/analiz/z3_kucultme_olc.py`), farklı eşikli deney (EK v9.20, `sonuclar/z3_calisma_noktasi.json`, `src/analiz/calisma_noktasi.py`) ve aynı eşikte karşılaştırma (EK v9.23a).
- `egitim_manifestosu.md` — karma5 eğitim/doğrulama verisi: kaynak bazında kare/satır ve kutu sayıları, kaynak bağlantıları, lisans durumu, bölme kuralı, sızıntı denetimleri, en iyi tur seçim listesi, eğitim listesinin SHA256 özeti
- `kart_gunu.md` — kart gelince sırayla yapılacaklar (kamera modu, derleme, ölçüm, demo)
