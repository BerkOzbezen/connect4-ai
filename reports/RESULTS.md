# M6-M7 Sonuclari: ozet, kaynaklar, sinirlamalar

Bu dosya M6 (deneyler) ve M7 (grafik/tablo) asamalarinin ana sayilarini,
her sayinin kaynak dosyasini, grafik altyazi onerilerini ve bilinen
sinirlamalari tek yerde toplar. Ham veriler `runs/m6/` ve `runs/m7/`
altinda (gitignore'da, sadece bu ozet ve `reports/` versiyonlanir).

## 1. Ana sayilar ve kaynaklari

### Final turnuva (11 katilimci, 20 acilis x 2 renk = eslesme basina 40 oyun, 55 eslesme, 2200 oyun)
- Kaynak: `runs/m6/tournament/matches.csv`, `runs/m6/tournament/decision_log.txt`
- Karar kurali tetiklendi: 30 acilis tahmini 4.76 saat > 4 saat esigi -> **20 acilise indirildi** (yeni tahmin 3.17 saat).
  az_s200 round-robin'den CIKARILMADI (ikinci esik asilmadi).
- Solver round-robin'de degil, sadece `vs_solver` bolumunde (her ajan 50 oyun, 1. oyuncu, bos tahtadan).

### Duzeltilmis Elo (`reports/tables/master.md`, `runs/m7/elo_corrected.csv`)
| Sira | Ajan | Elo | %95 GA |
|---|---|---|---|
| 1 | az_s200 | 1024 | [946, 1108] |
| 2 | td_cnn_d3 | 1016 | [941, 1099] |
| 3 | az_s50 | 924 | [851, 1004] |
| 4 | td_cnn_d1 | 912 | [842, 992] |
| 5 | az@82dk | 810 | [738, 885] |
| 6 | minimax6 | 783 | [711, 854] |
| 7 | minimax4 | 742 | [673, 820] |
| 8 | minimax2 | 704 | [630, 780] |
| 9 | heuristic | 558 | [477, 638] |
| 10 | td_linear | 462 | [397, 528] |
| 11 | random | 0 (sabit) | - |

Siralama, sanal-beraberlik prior'u 0.5/1/2 arasinda **degismiyor**
(`runs/m7/elo_sensitivity.csv`) -- duzeltme sadece guven araliklarinin
genisligini etkiliyor, siralamayi degil.

### vs_solver (1. oyuncu, n=50/ajan; `reports/tables/master.md`)
En iyi: **az_s200 50G/0B/0M** (solver'a karsi hic kaybetmedi), az_s50
44G/5B/1M. En kotu: random/heuristic/minimax2/minimax4/td_linear/az@82dk
**0G, tamami maglubiyet**. Proje hedefi ("1. oyuncu olarak solver'a karsi
kaybetmemek") sadece az_s200 tarafindan tutturuldu.

### Final kume OMR-weak (nontrivial), en iyiden en kotuye (`reports/tables/master.md`)
az_s200 0.932 > td_cnn_d3 0.914 > az_s50 0.916 (siralama elo ile birebir
ortusmuyor -- OMR ve Elo farkli seyler olcuyor) > td_cnn_d1 0.897 >
az@82dk 0.854 > minimax6 0.863 > minimax4 0.838 > minimax2 0.816 >
td_linear 0.729 > heuristic 0.742 > random 0.397.
**%90 OMR hedefi**: az_s50, az_s200, td_cnn_d1, td_cnn_d3 asiyor; minimax6
ve altindakiler asamadi.

### Vaka calismasi: compute_z isaret hatasi (`reports/tables/case_study.md`)
| Model | Oyun | deger-sonuc korelasyonu |
|---|---|---|
| az_run1_long (hatali, ilk ckpt) | 7168 | -0.453 |
| az_run1_long (hatali, son ckpt) | 215040 | **-0.533** |
| az_run2_long (duzeltilmis, son ckpt) | 215040 | **+0.695** |
| td_cnn_run1 (son ckpt, TD karsilastirma) | 300032 | +0.771 |

Hatali run egitim boyunca HICBIR ZAMAN pozitif korelasyona ulasmadi (ilk
checkpoint'te bile -0.45) -- agin deger tahmini, dogru isaretlendiginde
bile, egitimin EN BASINDAN ITIBAREN ters yonde ogreniyordu.

### Arama olcekleme (`reports/tables/search_scaling.md`, final kume n=4000)
En iyi dogruluk/sure dengesi AZ+MCTS ve TD-CNN+alpha-beta arasinda; minimax
(elle yazilmis deger fonksiyonu) her derinlikte ikisinin de gerisinde
kaliyor. TD-CNN depth=1 (batched) 2.6 ms/hamle ile 0.897 OMR -- en ucuz
"iyi" nokta.

### Tehdit x asama (`reports/tables/threat_phase.md`, Wilson %95 GA)
"Tehdit yok" etkisi heuristic'te HER ASAMADA kaliciydi (opening 0.59 vs
~0.96 tehditli; endgame 0.65 vs ~0.89 tehditli) -- yani sadece "acilis zor"
etkisi degil, tehdit yoklugunun kendisi de rol oynuyor. td_cnn_d1'de fark
cok daha kucuk (opening 0.83 vs ~0.95) -- ogrenilen ajan bu confound'a
heuristic kadar duyarli degil.

### Tek/cift satir tehdit farklari (`runs/m7/odd_even_diff.csv`)
Cogu ajan-oyuncu kombinasyonunda fark CI'si sifiri iceriyor (anlamli
degil). Istisna: **minimax2 ve minimax6, 1. oyuncu olarak**, tek-satir
tehditlerinde cift-satirdan anlamli derecede iyi (minimax2: +0.030
[0.004, 0.056]; minimax6: +0.025 [0.003, 0.048]) -- klasik "tek satir
1. oyuncuya yarar" teorisiyle uyumlu, ama sadece bu iki ajanda ve kucuk
etki buyuklugunde. Ogrenilen ajanlarda (td_*, az_*) anlamli fark yok.

### Acilis hipotezi: TD mi AZ mi dengesiz acilista daha iyi? (`runs/m7/opening_hypothesis.csv`)
TD (td_cnn_d1/d3) puan yuzdesi: dengeli acilislarda **%50.0** (n=40),
dengesiz (bir tarafa onceden kazanilmis) acilislarda **%43.75** (n=120).
**Hipotez desteklenmedi** -- yon beklenenin tersi (TD, dengesiz acilislarda
daha kotu, daha iyi degil), ama ornekleme kucuk (160 oyun toplam) ve fark
(%6) GA hesaplanmadan istatistiksel onem iddia edilemez; bu bulgu tanimlayici
olarak raporlanir, kesin sonuc degil.

### az@82dk (`runs/m7/az82dk_final_omr.csv`, `reports/tables/master.md`)
Checkpoint: ckpt_28160 (td_cnn_run1 ile karsilastirilabilir duvar saati,
84.9 dk vs 82.5 dk). Final kume OMR-weak (nontrivial) = **0.854**,
OMR-strong (nontrivial) = 0.728 -- ayni egitim suresindeki td_cnn_d1
(0.897) ve td_cnn_d3'ten (0.914) belirgin biçimde dusuk; MCTS'in sims=50
ile bile derin aramanin, AlphaZero-lite'in ayni sure butcesinde TD'nin
alpha-beta aramasina gore daha az verimli oldugunu gosteriyor (ayni
checkpoint'in kendi tam-egitim performansiyla da karsilastirinca --
az_s50 0.916 -- gec checkpoint'in cok daha guclu oldugu da acik).

## 2. Grafik altyazi onerileri (`reports/figures/`)

1. **learning_curves.png** -- "Ogrenme egrileri (oyun sayisi ve duvar
   saati): td_cnn, td_linear, az_run2_long, dev kume (n=1000) uzerinde
   izlendi. AZ oyun basina en hizli ogreniyor ama duvar saatinde en yavas
   (MCTS'in hamle basi maliyeti)."
2. **case_study_az_bug.png** -- "compute_z isaret hatasi vaka calismasi:
   hatali run (az_run1_long, pembe) 215 bin oyun boyunca OMR ~0.58-0.65'te
   sikisip kaliyor ve deger-sonuc korelasyonu HICBIR ZAMAN pozitife
   gecmiyor; duzeltilmis run (az_run2_long, turuncu) 0.93 OMR ve +0.69
   korelasyona ulasiyor."
3. **selfplay_game_length.png** -- "Self-play oyun uzunlugu egitim
   boyunca: guclenen ajanlar (az_run2_long, td_cnn) daha uzun oyunlar
   oynuyor; hatali az_run1_long'un oyun uzunlugu nispeten duz kaliyor."
4. **search_scaling.png** -- "Arama butcesi vs dogruluk (final kume).
   NOT: AZ sureleri tek-agac/batch'siz Python MCTS'ten -- egri YONTEMİN
   degil UYGULAMANIN hizini yansitir (BOLUM 2'deki batched MCTS, ayni
   aramayi ~100x hizli calistirabiliyor)."
5. **vs_solver.png** -- "Solver'a karsi 1. oyuncu olarak (50 oyun/ajan).
   Sadece az_s200 hic kaybetmedi; cogu baseline ve td_linear/az@82dk
   tamamen kaybetti."
6. **elo_point_ci.png** + **pairwise_heatmap.png** -- "Duzeltilmis Elo
   (sanal-beraberlik prior=1, 1000 bootstrap %95 GA) ve ikili karsilasma
   puan yuzdesi matrisi. Siralama AZ (sims=200/50) > TD-CNN > az@82dk >=
   minimax > heuristic > td_linear > random."
7. **threat_phase.png** -- "Tehdit varligi x oyun asamasi: heuristic'te
   'tehdit yok' etkisi her asamada kalici (confound degil); td_cnn_d1'de
   cok daha kucuk."
8. **td_linear_weights.png** -- "TD-linear'in ogrendigi agirliklar,
   minimax'in elle verdigi agirliklarla ayni isarette ama cok kucuk
   buyuklukte -- ozellikle sutun (merkez tercihi) agirliklari pratikte
   duz, minimax'in belirgin merkez-agirlikli oruntusunu ogrenememis."

## 3. Bilinen sinirlamalar

- **Tek seed**: her egitim run'i seed=0 ile, tek kosu. Egitim
  rastgeleliginin (self-play, ag baslatma) sonuclara etkisi olculmedi --
  raporlanan OMR/Elo farklari tek-seed gurultusunu icerebilir.
- **GPU paylasimi nedeniyle AZ sure kayitlarinin sismesi**: M6'daki
  `exp_final_tournament.py`/`exp_timing_estimate.py` ms/hamle olcumleri
  (ornegin decision_log.txt'deki az_s200 795 ms/hamle) az_run2_long
  egitimiyle GPU paylasilirken alindi -- gercek (egitim bitmis) hiz muhtemelen
  daha yuksek. Karar kurali (4 saat esigi) bu kotumser olcumle calisti; bu
  yuzden 20 acilis karari muhafazakar olabilir.
- **Eski Elo yonteminin degistirilmesi**: M6'nin ilk turnuva CI'leri
  (~9400 ust sinir, hemen her ajan icin) `c4.eval.elo.compute_elo`'nun
  (sabit adim k=16, oyun-oyun sira-bagimli guncelleme) yogun 11-ajanli
  round-robin'de duzgun yakinsamamasindan kaynaklaniyordu -- hatta basit
  3-ajanli bir zincirde bile ~%30 sapma gosterdi (bkz. `c4/eval/elo.py`
  modul dokstring'i, `tests/test_elo.py`). Bradley-Terry MM sabit-nokta
  iterasyonuna (Zermelo/Hunter) gecildi: siradan bagimsiz, garantili
  yakinsayan. Ayrica random'un sadece 2 gercek galibiyeti (heuristic'e
  karsi) oldugundan, bootstrap'ta bu 2 oyunun ornekleme disi kalmasi
  "random"i tam-supurge kurbanina cevirip CI'yi sonsuza gonderiyordu --
  oynanmis her eslesmeye 1 sanal beraberlik eklenerek (prior) duzeltildi
  (0.5/1/2 duyarlilik taramasi siralamayi degistirmedi).
- **AZ ms/hamle olcumlerinin batch'siz olusu**: `exp_search_scaling.py`
  grafiginde (search_scaling.png) AZ'nin sure egrisi tek-agac, pozisyon
  basina MCTS cagrisindan (AZAgent.select_move dogal kullanimi) -- BOLUM
  2'nin cok-agacli batched MCTS'i (cache_per_position.py) ayni aramayi
  ~100x daha hizli calistirabiliyor (az_s50: 4000 pozisyon 8.2s batched
  vs ~990s tahmini sirali). Bu fark YONTEMİN degil, UYGULAMANIN
  (tek-pozisyon vs batch cagrisi) hizini yansitiyor -- search_scaling.png
  bu yuzden AZ'nin gercek pratik hizini oldugundan yavas gosteriyor
  olabilir.
- **Turnuvanin 30 yerine 20 acilisla oynanmasi**: karar kurali (BÖLÜM 1,
  M6a) 30 acilisin tahmini >4 saat surecegini hesaplayip 20'ye indirdi.
  Bu, her eslesmedeki ornek boyutunu (60 -> 40 oyun) kuçulttu --
  Elo guven araliklarinin bir kismi bu yuzden 30-acilisli bir kosuya gore
  daha genis olabilir.
- **Acilis hipotezi orneklem kucuklugu**: TD-vs-AZ karsilastirmasi sadece
  160 oyun (4 eslesme x 20 acilis x 2 renk) -- gozlemlenen %6'lik fark
  icin guven araligi hesaplanmadi, sonuc tanimlayici kabul edilmeli.
- **"Final" kume sizintisi riski yok ama "dev" kumenin kucuklugu**:
  egitim izleme (ogrenme egrileri, Figure 1) hep 1000 pozisyonluk dev
  kumede -- final kume (4000) ile ayni dagilimdan ornekleniyor olsa da,
  ogrenme egrisindeki nokta-nokta gurultu dev kumenin kucuklugunden
  (orn. tek pozisyonun yon degistirmesi ~%0.1 OMR degisikligi demek)
  gelebilir.

## 4. Dosya haritasi
- Turnuva/Elo/pozisyon analizleri: `scripts/analyze_tournament.py`,
  `scripts/analyze_per_position.py` -> `runs/m7/*.csv`
- Pozisyon basina ajan secimi onbellegi: `scripts/cache_per_position.py`
  -> `runs/m7/per_position_*.csv`
- Grafikler: `scripts/make_figures.py` (+ `scripts/plotting_common.py`)
  -> `reports/figures/*.png`
- Tablolar: `scripts/make_tables.py` -> `reports/tables/*.{csv,md}`
- M6 ham deney ciktilari: `runs/m6/` (bkz. `scripts/run_m6.ps1`)
