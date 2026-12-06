# M6-M7 Sonuçları: özet, kaynaklar, sınırlamalar

Bu dosya M6 (deneyler) ve M7 (grafik/tablo) aşamalarının ana sayılarını,
her sayının kaynak dosyasını, grafik altyazı önerilerini ve bilinen
sınırlamaları tek yerde toplar. Ham veriler `runs/m6/` ve `runs/m7/`
altında (gitignore'da, sadece bu özet ve `reports/` versiyonlanır).

## 1. Ana sayılar ve kaynakları

### Final turnuva (11 katılımcı, 20 açılış x 2 renk = eşleşme başına 40 oyun, 55 eşleşme, 2200 oyun)
- Kaynak: `runs/m6/tournament/matches.csv`, `runs/m6/tournament/decision_log.txt`
- Karar kuralı tetiklendi: 30 açılış tahmini 4.76 saat > 4 saat eşiği -> **20 açılışa indirildi** (yeni tahmin 3.17 saat).
  az_s200 round-robin'den ÇIKARILMADI (ikinci eşik aşılmadı).
- Solver round-robin'de değil, sadece `vs_solver` bölümünde (her ajan 50 oyun, 1. oyuncu, boş tahtadan).

### Düzeltilmiş Elo (`reports/tables/master.md`, `runs/m7/elo_corrected.csv`)
| Sıra | Ajan | Elo | %95 GA |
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

Sıralama, sanal-beraberlik prior'u 0.5/1/2 arasında **değişmiyor**
(`runs/m7/elo_sensitivity.csv`) -- düzeltme sadece güven aralıklarının
genişliğini etkiliyor, sıralamayı değil.

### vs_solver (1. oyuncu, n=50/ajan; `reports/tables/master.md`)
En iyi: **az_s200 50G/0B/0M** (solver'a karşı hiç kaybetmedi), az_s50
44G/5B/1M. En kötü: random/heuristic/minimax2/minimax4/td_linear/az@82dk
**0G, tamamı mağlubiyet**. Proje hedefi ("1. oyuncu olarak solver'a karşı
kaybetmemek") sadece az_s200 tarafından tutturuldu.

### Final küme OMR-weak (nontrivial), en iyiden en kötüye (`reports/tables/master.md`)
az_s200 0.932 > az_s50 0.916 > td_cnn_d3 0.914 (sıralama Elo ile birebir
örtüşmüyor -- OMR ve Elo farklı şeyler ölçüyor) > td_cnn_d1 0.897 >
minimax6 0.863 > az@82dk 0.854 > minimax4 0.838 > minimax2 0.816 >
heuristic 0.742 > td_linear 0.729 > random 0.397.
**%90 OMR hedefi**: az_s50, az_s200, td_cnn_d1, td_cnn_d3 aşıyor; minimax6
ve altındakiler aşamadı.

### Vaka çalışması: compute_z işaret hatası (`reports/tables/case_study.md`, `reports/figures/case_study_az_bug.png`)
İki run da AYNI final kümede (n=4000), checkpoint'lerden çevrimdışı
hesaplandı (dev/final karışıklığı yok -- bkz. BÖLÜM 3'teki düzeltme notu).

| Model | Oyun | OMR-weak (final) | Değer-sonuç korelasyonu (final) |
|---|---|---|---|
| az_run1_long (hatalı, ilk ckpt) | 7168 | 0.576 | -0.453 |
| az_run1_long (hatalı, son ckpt) | 215040 | 0.567 | **-0.533** |
| az_run2_long (düzeltilmiş, son ckpt) | 215040 | 0.916 | **+0.695** |

Hatalı run, eğitimin **en başından itibaren** yanlış öğreniyordu: ilk
checkpoint'te bile (7168 oyun) korelasyon zaten negatif (-0.45) ve OMR
sadece 0.58. Hata, eğitim ilerledikçe ortaya çıkan bir sapma değil --
`compute_z`'nin işaret hatası, ağın gördüğü HER eğitim hedefini ters
çeviriyordu, yani ağ en baştan "kazanmak kötü, kaybetmek iyi" yönünde bir
değer fonksiyonu öğrenmeye başladı ve 215 bin oyun boyunca bundan hiç
kurtulamadı (korelasyon -0.45'ten -0.53'e, yani İYİLEŞMEK yerine hafifçe
KÖTÜLEŞTİ).

### Arama ölçekleme (`reports/tables/search_scaling.md`, final küme n=4000)
En iyi doğruluk/süre dengesi AZ+MCTS ve TD-CNN+alpha-beta arasında; minimax
(elle yazılmış değer fonksiyonu) her derinlikte ikisinin de gerisinde
kalıyor. TD-CNN depth=1 (batched) 2.6 ms/hamle ile 0.897 OMR -- en ucuz
"iyi" nokta.

### Tehdit x aşama (`reports/tables/threat_phase.md`, Wilson %95 GA)
"Tehdit yok" etkisinin büyüklüğü ajana göre çok değişiyor, ama DÖRDÜ DE
(heuristic, minimax6, td_cnn_d1, az_s50) her aşamada kalıcı bir fark
gösteriyor -- yani saf "açılış zor" etkisi değil:
- **heuristic**: en büyük fark -- opening 0.59 vs ~0.96 tehditli (~36 puan),
  midgame 0.51 vs ~0.82 (~31 puan), endgame 0.65 vs ~0.89 (~24 puan).
- **minimax6**: opening 0.73 vs ~0.94 (~21 puan), midgame 0.82 vs ~0.92
  (~11 puan), endgame 0.82 vs ~0.96 (~13 puan).
- **td_cnn_d1**: fark heuristic'tekinden belirgin biçimde küçük ama HER
  aşamada mevcut -- opening 0.83 vs ~0.95 (~11 puan), midgame 0.80 vs
  ~0.93 (~13 puan), endgame 0.88 vs ~0.96 (~8 puan).
- **az_s50**: en küçük ve en istikrarlı fark -- opening 0.87 vs ~0.99
  (~12 puan), midgame 0.85 vs ~0.93 (~8 puan), endgame 0.88 vs ~0.96
  (~8 puan).

Sıralama (büyükten küçüğe "tehdit yok" cezası): heuristic > minimax6 >
td_cnn_d1 ≈ az_s50 -- öğrenilen ajanlar (TD, AZ) bu confound'a elle
yazılmış değer fonksiyonlarından (heuristic, minimax6) belirgin ölçüde
daha az duyarlı, ama hiçbiri sıfırlamıyor.

### Tek/çift satır tehdit farkları (`runs/m7/odd_even_diff.csv`)
Çoğu ajan-oyuncu kombinasyonunda fark CI'si sıfırı içeriyor (anlamlı
değil). İstisna: **minimax2 ve minimax6, 1. oyuncu olarak**, tek-satır
tehditlerinde çift-satırdan anlamlı derecede iyi (minimax2: +0.030
[0.004, 0.056]; minimax6: +0.025 [0.003, 0.048]) -- klasik "tek satır
1. oyuncuya yarar" teorisiyle uyumlu, ama sadece bu iki ajanda ve küçük
etki büyüklüğünde. Öğrenilen ajanlarda (td_*, az_*) anlamlı fark yok.

### Açılış hipotezi: TD mi AZ mi dengesiz açılışta daha iyi? (`runs/m7/opening_hypothesis.csv`)
TD (td_cnn_d1/d3) puan yüzdesi: dengeli açılışlarda **%50.0** (n=40),
dengesiz (bir tarafa önceden kazanılmış) açılışlarda **%43.75** (n=120).
**Hipotez desteklenmedi** -- yön beklenenin tersi (TD, dengesiz açılışlarda
daha kötü, daha iyi değil), ama örneklem küçük (160 oyun toplam) ve fark
(%6) için güven aralığı hesaplanmadan istatistiksel önem iddia edilemez;
bu bulgu tanımlayıcı olarak raporlanır, kesin sonuç değil.

### AZ vs TD: hangi aşamada kim güçlü?
Tam eğitimli AZ (az_s50/az_s200) ve TD-CNN-d3'ün aşama bazlı OMR'sini
karşılaştırınca net bir örüntü var (`reports/tables/master.md`):

| Aşama | az_s50 | az_s200 | td_cnn_d3 |
|---|---|---|---|
| opening | **0.895** | **0.906** | 0.862 |
| midgame | 0.909 | 0.925 | **0.922** |
| endgame | 0.948 | 0.968 | **0.968** |

**AZ açılışta önde** (self-play'i hep boş tahtadan oynadığı için açılış
teorisini TD'den daha iyi içselleştirmiş görünüyor), **TD-CNN-d3 orta oyun
ve oyun sonunda önde** (derin alpha-beta araması, MCTS'in sims=50-200 ile
ulaştığından daha kesin taktik hesap yapabiliyor).

İkili karşılaşma sonuçları (`runs/m7/pairwise_matrix.csv`, 40 oyun/çift)
bu yakınlığı doğruluyor ve tek yönlü değil: **az_s200, td_cnn_d3'ü sadece
55-45 ile geçiyor** (17G/10B/13M, dar fark), ama **td_cnn_d3 az_s50'yi
58.75-41.25 ile açıkça geçiyor** (20G/7B/13M) -- yani "AZ > TD" genellemesi
sims'e bağlı: en güçlü AZ (sims=200) en güçlü TD'yi (depth=3) zar zor
geçerken, orta güçteki AZ (sims=50) aynı TD'ye kafa kafaya kaybediyor. Bu,
yukarıdaki aşama-bazlı tabloyla tutarlı: AZ'nin açılış avantajı ile TD'nin
orta oyun/oyun sonu avantajı birbirini büyük ölçüde dengeliyor, net sonuç
(kim kazanır) belirli oyunun nasıl geliştiğine ve arama bütçesine bağlı.
Açılış hipotezinin (bir üstteki bölüm) desteklenmemiş olması da bununla
tutarlı: eğer AZ'nin "boş tahta" avantajı dengesiz açılışlarda devreye
girecek olsaydı, dengesiz açılışlarda TD'nin değil AZ'nin daha iyi
performans göstermesini beklerdik; bunun yerine ikisi de birbirine yakın
kalıyor.

### az@82dk: eşit (yaklaşık) eğitim bütçesinde TD-CNN vs AZ (`reports/tables/master.md`)
**Düzeltme**: önceki bir taslakta az@82dk'nin duvar saatinin td_cnn_run1
ile "aynı" (~83-85 dk) olduğu varsayılmıştı; bu, az_run2_long'un kendi
`elapsed_total_s` kolonunun (eğitim döngüsünün kendi içinde tuttuğu,
değerlendirme süresini dışarıda bırakan ölçüm) kullanılmasından
kaynaklanan bir hataydı. Tutarlı mtime tabanlı ölçümle (BÖLÜM altındaki
"Duvar saati kaynağı" notuna bakın) az@82dk'nin GERÇEK duvar saati
**~117 dakika** -- td_cnn_run1'in ~82.5 dakikasından **%42 daha fazla**.
Yani az@82dk, TD-CNN'den DAHA UZUN eğitim süresi almasına rağmen:

| | td_cnn_d1 (~82.5 dk, 300032 oyun) | az@82dk (~117 dk, 28160 oyun) |
|---|---|---|
| OMR-weak (final) | **0.897** | 0.854 |
| Elo | **912** | 810 |
| vs_solver (1. oyuncu, G/B/M) | **12/11/27** | 0/0/50 |

TD-CNN, EŞİT YA DA DAHA AZ duvar saatinde AZ'den belirgin biçimde güçlü --
alpha-beta + öğrenilmiş değer fonksiyonu, bu eğitim bütçesinde
AlphaZero-lite'in MCTS'inden daha verimli öğreniyor. AZ'nin asıl
üstünlüğü (az_s50/az_s200, bkz. üstteki master Elo tablosu) ancak
~7 kat daha uzun eğitimle (215040 oyun, ~797 dakika) geliyor. **NOT**: bu
karşılaştırmadaki ms/hamle ve bazı ölçümler GPU boşken alındı (bkz.
sınırlamalar), ama az@82dk'nin kendisi -- 28160 oyunluk checkpoint'in
seçimi -- GPU az_run2_long'un EĞİTİMİYLE paylaşılırken yapılan bir hedef
eşlemesinden geliyor; bu da checkpoint seçiminin kendisini (hangi
checkpoint'in "~82 dk" sayıldığını) potansiyel olarak etkilemiş olabilir
-- yeniden eğitim yapmadan bunu tam doğrulamak mümkün değil.

## 2. Duvar saati kaynağı: araştırma bulgusu

Önceki bir taslakta öğrenme eğrisi grafiğinin (`learning_curves.png`)
duvar saati panelinde TD eğrileri ~40 dakikada bitiyordu, ama master
tabloda td_cnn'in süresi 82.5 dakika olarak veriliyordu -- tutarsızlık.
Kaynağı araştırıldı: her iki eğitim döngüsü de (`c4/agents/td_train.py`,
`c4/agents/az/train.py`) kendi iç zamanlayıcısını (elapsed_s / 
elapsed_total_s) periyodik DEĞERLENDİRME bloğundan (evaluate_omr,
baseline'lara karşı play_match, ...) ÖNCE durduruyor -- yani bu
değerlendirmenin süresi hiçbir CSV kolonuna yazılmıyor:
- td_cnn_run1/td_linear_run1: `elapsed_s` sadece self-play ÜRETİM
  süresi (backprop ve değerlendirme hariç) -- toplamı ~40 dk, checkpoint
  dosyalarının mtime'inden ölçülen gerçek ~82 dk'nın yaklaşık YARISI.
- az_run1_long/az_run2_long: `elapsed_total_s` self-play + backprop'u
  kapsıyor ama değerlendirmeyi hâlâ dışarıda bırakıyor -- az_run2_long'un
  loglanan toplamı ~589 dk, mtime'den ölçülen gerçek ~797 dk'nın ~%74'ü.

**Düzeltme**: `c4.eval.checkpoints.checkpoint_elapsed_seconds` (yeni,
dosya mtime tabanlı) artık TEK tutarlı duvar saati kaynağı -- hem
`learning_curves.png`'nin duvar saati paneli hem `master.md`'nin
`training_wallclock_min` kolonu hem az@82dk'nin checkpoint seçimine konu
olan hedef süre bundan hesaplanıyor. Eski `elapsed_s`/`elapsed_total_s`
kolonları metrics.csv'de duruyor ama artık hiçbir raporlama bu kolonları
kullanmıyor.

## 3. Grafik altyazı önerileri (`reports/figures/`)

1. **learning_curves.png** -- "Öğrenme eğrileri (oyun sayısı ve duvar
   saati -- log ölçek), dev küme (n=1000, y: [0.7, 1.0]). Sol panelde
   minimax6'nin dev küme OMR'si (0.897) kesikli referans çizgisi. AZ oyun
   başına en hızlı öğreniyor ama mtime tabanlı GERÇEK duvar saatinde (bkz.
   BÖLÜM 2) en yavaş -- MCTS'in hamle başı maliyeti."
2. **case_study_az_bug.png** -- "compute_z işaret hatası vaka çalışması,
   İKİ RUN DA FİNAL KÜMEDE (n=4000): hatalı run (az_run1_long, pembe)
   215 bin oyun boyunca OMR ~0.56-0.59'da sıkışıp kalıyor ve değer-sonuç
   korelasyonu hiçbir zaman pozitife geçmiyor (en başından -0.45);
   düzeltilmiş run (az_run2_long, turuncu) 0.92 OMR ve +0.70 korelasyona
   ulaşıyor."
3. **selfplay_game_length.png** -- "Self-play oyun uzunluğu, eğitim
   boyunca (hipotez, kesin sonuç değil): hatalı run (az_run1_long)
   oyunları sürekli uzuyor (26'dan 34'e) -- olası açıklama: ters değer
   fonksiyonu kazanmayı kötü gördüğü için ajan tehdit kurmaktan kaçınıyor,
   oyun sürüncemede kalıyor. Düzeltilmiş run (az_run2_long) ilk ~90 bin
   oyunda uzuyor, sonra kısalıyor (~25 hamleye) -- olası açıklama:
   güçlenen ajan keşif/hata kaynaklı uzamaları daha hızlı cezalandırıp
   oyunu erken bitiriyor. td_cnn_run1'in oyunları ise eğitim boyunca
   sürekli uzuyor (18'den 33'e)."
4. **search_scaling.png** -- "Arama bütçesi vs doğruluk (final küme, y:
   [0.78, 0.95]). NOT: AZ süreleri tek-ağaç/batch'siz Python MCTS'ten --
   eğri YÖNTEMİN değil UYGULAMANIN hızını yansıtır (BÖLÜM 2'deki batched
   MCTS, aynı aramayı ~100x hızlı çalıştırabiliyor)."
5. **vs_solver.png** -- "Solver'a karşı 1. oyuncu olarak (50 oyun/ajan).
   Sadece az_s200 hiç kaybetmedi; çoğu baseline ve td_linear/az@82dk
   tamamen kaybetti."
6. **elo_point_ci.png** + **pairwise_heatmap.png** -- "Düzeltilmiş Elo
   (sanal-beraberlik prior=1, 1000 bootstrap %95 GA) ve Elo sırasına göre
   dizilmiş ikili karşılaşma puan yüzdesi matrisi. Sıralama az_s200 ≈
   td_cnn_d3 > az_s50 ≈ td_cnn_d1 > az@82dk ≈ minimax > heuristic >
   td_linear > random."
7. **threat_phase.png** -- "Tehdit varlığı x oyun aşaması, 4 ajan
   (heuristic, minimax6, td_cnn_d1, az_s50): 'tehdit yok' cezası dördünde
   de her aşamada kalıcı (confound değil) ama büyüklüğü çok farklı --
   heuristic'te ~24-36 puan, öğrenilen ajanlarda ~8-13 puan."
8. **td_linear_weights.png** -- "TD-linear'in öğrendiği ağırlıklar
   (normalize edilmiş, kendi |maks|'ına bölünmüş) vs minimax'in elle
   verdiği ağırlıklar -- 'open' özelliklerinde şekil benzer, ama sütun
   (merkez tercihi) ağırlıklarında minimax keskin bir tepe (col3'te) çizer,
   td_linear ise kenar sütunlarda da neredeyse aynı büyüklükte kalıyor:
   merkez tercihini net bir şekilde öğrenememiş. Ham değerler
   `reports/tables/td_linear_weights.csv`'de."

### Seed sağlamlığı: TD-CNN seed 0 vs seed 1 (`runs/td_cnn_seed1/eval_final_d{1,3}.txt`)

TD-CNN, aynı config ile (`configs/td_cnn_seed1.yaml`, sadece `seed: 1`) 300 bin oyun
yeniden eğitildi ve final kümede (n=4000) `eval_checkpoint.py` ile değerlendirildi.

| ajan | seed | omr_weak_nontrivial | omr_strong_nontrivial | vs_solver (1. oyuncu, G/B/M) |
|---|---|---|---|---|
| td_cnn_d1 | 0 | 0.897 | 0.814 | 12/11/27 (n=50) |
| td_cnn_d1 | 1 | 0.891 | 0.816 | 5/0/15 (n=20) |
| td_cnn_d3 | 0 | 0.914 | 0.802 | 17/7/26 (n=50) |
| td_cnn_d3 | 1 | 0.914 | 0.802 | 4/3/13 (n=20) |

- OMR farkları en fazla 0.6 puan: TD-CNN sonucu seed'e karşı sağlam. "TD-d1 > minimax6
  (0.863)" ve "AZ-200 (0.932) > TD-d3" sıralamaları iki seed'de de korunuyor.
- Arama (d3) seed 1'de de kayıp hatalarını azaltıyor: win_to_loss 117 -> 67.
- vs_solver n=20 ile küçük; kazanma oranları (d1 %25, d3 %20) seed 0 ile güven
  aralıkları içinde uyumlu.
- 2. oyuncu olarak solver'a karşı 0/0/20 (her iki derinlik): mükemmel oynayan 1. oyuncu
  oyunu her zaman kazandığı için beklenen sonuç.
- AZ için ikinci seed koşulmadı (eğitim maliyeti yüksek); AZ sonuçları hâlâ tek seed.

## 4. Bilinen sınırlamalar

- **Tek seed (kısmen giderildi)**: TD-CNN ikinci bir seed ile tekrarlandı ve OMR
  farkı en fazla 0.6 puan çıktı (bkz. "Seed sağlamlığı"). AZ, TD-lineer ve Elo
  turnuvası hâlâ tek seed'e (seed=0) dayanıyor.
- **GPU paylaşımı nedeniyle bazı AZ süre kayıtlarının şişmesi**:
  `exp_final_tournament.py`'nin decision_log.txt'deki ms/hamle ölçümleri
  (ör. az_s200 795 ms/hamle orada) az_run2_long eğitimiyle GPU
  paylaşılırken alındı. Master tablodaki ms_per_move artık BUNU
  KULLANMIYOR -- GPU boşkenki `exp_search_scaling.py` ölçümlerinden (ve
  eksik 4 ajan için GPU boş ayrı bir ölçümden) alınıyor, kaynağı
  `ms_per_move_source` kolonunda belirtilerek. az@82dk'nin HANGİ
  checkpoint olduğu seçimi (ckpt_28160) ise hâlâ GPU paylaşılırken
  alınmış bir hedef süre eşlemesinden geliyor (bkz. az@82dk bölümü) --
  bu, yeniden deney yapılmadan düzeltilemeyen tek kalan GPU-paylaşımı
  etkisi.
- **Eski Elo yönteminin değiştirilmesi**: M6'nin ilk turnuva CI'leri
  (~9400 üst sınır, hemen her ajan için) `c4.eval.elo.compute_elo`'nun
  (sabit adım k=16, oyun-oyun sıra-bağımlı güncelleme) yoğun 11-ajanlı
  round-robin'de düzgün yakınsamamasından kaynaklanıyordu -- hatta basit
  3-ajanlı bir zincirde bile ~%30 sapma gösterdi (bkz. `c4/eval/elo.py`
  modül dokstring'i, `tests/test_elo.py`). Bradley-Terry MM sabit-nokta
  iterasyonuna (Zermelo/Hunter) geçildi: sıradan bağımsız, garantili
  yakınsayan. Ayrıca random'ın sadece 2 gerçek galibiyeti (heuristic'e
  karşı) olduğundan, bootstrap'ta bu 2 oyunun örneklem dışı kalması
  "random"ı tam-süpürge kurbanına çevirip CI'yi sonsuza gönderiyordu --
  oynanmış her eşleşmeye 1 sanal beraberlik eklenerek (prior) düzeltildi
  (0.5/1/2 duyarlılık taraması sıralamayı değiştirmedi).
- **AZ ms/hamle ölçümlerinin batch'siz oluşu**: `exp_search_scaling.py`
  grafiğinde (search_scaling.png) ve master tabloda AZ'nin süresi
  tek-ağaç, pozisyon başına MCTS çağrısından (AZAgent.select_move doğal
  kullanımı) -- BÖLÜM 2'nin çok-ağaçlı batched MCTS'i
  (cache_per_position.py) aynı aramayı ~100x daha hızlı çalıştırabiliyor
  (az_s50: 4000 pozisyon 8.2s batched vs ~990s tahmini sıralı). Bu fark
  YÖNTEMİN değil UYGULAMANIN (tek-pozisyon vs batch çağrısı) hızını
  yansıtıyor -- search_scaling.png ve master tablonun ms_per_move'u bu
  yüzden AZ'nin gerçek pratik hızını olduğundan yavaş gösteriyor olabilir
  (master tablodaki tüm AZ satırları `[batch'siz]` notuyla işaretli).
- **Turnuvanın 30 yerine 20 açılışla oynanması**: karar kuralı (M6a)
  30 açılışın tahmini >4 saat süreceğini hesaplayıp 20'ye indirdi. Bu,
  her eşleşmedeki örnek boyutunu (60 -> 40 oyun) küçülttü -- Elo güven
  aralıklarının bir kısmı bu yüzden 30-açılışlı bir koşuya göre daha
  geniş olabilir.
- **Açılış hipotezi örneklem küçüklüğü**: TD-vs-AZ karşılaştırması sadece
  160 oyun (4 eşleşme x 20 açılış x 2 renk) -- gözlemlenen %6'lık fark
  için güven aralığı hesaplanmadı, sonuç tanımlayıcı kabul edilmeli.
- **"Final" küme sızıntısı riski yok ama "dev" kümenin küçüklüğü**:
  eğitim izleme (öğrenme eğrileri, Figure 1) hep 1000 pozisyonluk dev
  kümede -- final küme (4000) ile aynı dağılımdan örnekleniyor olsa da,
  öğrenme eğrisindeki nokta-nokta gürültü dev kümenin küçüklüğünden
  (ör. tek pozisyonun yön değiştirmesi ~%0.1 OMR değişikliği demek)
  gelebilir.

## 5. Dosya haritası
- Turnuva/Elo/pozisyon analizleri: `scripts/analyze_tournament.py`,
  `scripts/analyze_per_position.py` -> `runs/m7/*.csv`
- Pozisyon başına ajan seçimi önbelleği: `scripts/cache_per_position.py`
  -> `runs/m7/per_position_*.csv`
- Duvar saati tutarlılığı: `c4/eval/checkpoints.py` (`checkpoint_elapsed_seconds`)
- Grafikler: `scripts/make_figures.py` (+ `scripts/plotting_common.py`)
  -> `reports/figures/*.png` (eski sürümler: `reports/figures/old/`)
- Tablolar: `scripts/make_tables.py` -> `reports/tables/*.{csv,md}`
- M6 ham deney çıktıları: `runs/m6/` (bkz. `scripts/run_m6.ps1`)
