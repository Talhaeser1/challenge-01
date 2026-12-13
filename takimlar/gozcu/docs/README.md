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
- `z3_kucultme.md` — Z3 küçültme koşulunda (kart oranı, ortanca 16 px küçük insan, kendi videomuz): sabit ortanca ve Lee-2016 tarzı kollarla karşılaştırma, boy dilimleri, çalışma eşiği (betimleyici, EK v9.19); sayılar `sonuclar/z3_kucultme_sonuc.json`, betik `src/analiz/z3_kucultme_olc.py`; Z3 çalışma noktası (çıkış eşiği 0,25^0,7, EK v9.20): `sonuclar/z3_calisma_noktasi.json`, `src/analiz/calisma_noktasi.py`
- `egitim_manifestosu.md` — karma5 eğitim/doğrulama verisi: kaynak bazında kare/satır ve kutu sayıları, kaynak bağlantıları, lisans durumu, bölme kuralı, sızıntı denetimleri, en iyi tur seçim listesi, eğitim listesinin SHA256 özeti
- `kart_gunu.md` — kart gelince sırayla yapılacaklar (kamera modu, derleme, ölçüm, demo)
