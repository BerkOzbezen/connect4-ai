# Vaka incelemesi: Ham değer yanılması (zugzwang), AZ-200

**Kaynak:** `scripts/analyze_win_estimate.py --seed 0` (bkz. `runs/m8/win_estimate.csv`), oyun 0, 29. yarım hamle (yarı). Kırmızı = solver (en iyi hamleler arasında seed'li rastgele seçim), Sarı = `az_s200`.

## Pozisyon

Hamle dizisi (0-tabanlı sütunlar): `34110222422266030033006653354`

```
O . O X . . .
X . X O . . .
O . O O . . O
X . O X X . X
X O X O X O O
X X O X O X X
```

Sarı (`az_s200`) sırası, 29 taş zaten oynanmış, 4 legal sütun kaldı: 1, 4, 5, 6.

## Sayılar

| Kaynak | Değer |
|---|---|
| Solver skoru (sütun 1) | −6 (zorunlu mağlubiyet) |
| Solver skoru (sütun 4) | −6 (zorunlu mağlubiyet) |
| Solver skoru (sütun 5) | −6 (zorunlu mağlubiyet) |
| Solver skoru (sütun 6) | −6 (zorunlu mağlubiyet) |
| Ağın ham `value`'su | **+0.825** (≈ %83 kazanma "hissi") |
| Arama sonrası kök Q (ziyaretle ağırlıklı) | **−0.959** (≈ kesin kayıp) |
| Eski gösterge (ham value) ne gösterirdi | **%91** |
| Yeni gösterge (arama Q) ne gösterir | **%2** |
| Seçilen hamle | 4 (hepsi kaybettiriyor; arama en az kötüsünü seçti) |

## Yorum

Bu, dört legal hamlenin **dördünün de** solver tarafından zorunlu mağlubiyet olarak işaretlendiği klasik bir **zugzwang**: sarı ne oynarsa oynasın kaybediyor. Buna rağmen AlphaZero-200'ün ham ağ değeri (`value`, MCTS araması çalışmadan önceki tek ileri-geçiş tahmini) hâlâ **%83 kazanma** hissi veriyor -- tahtanın bu kadar dolu, bu kadar spesifik bir zorla-kayıp şeklini self-play eğitimi sırasında yeterince görmemiş olması muhtemel (ağ kendi kendine oynayarak öğrendi; neredeyse mükemmel bir rakibe karşı bu tam zugzwang şeklini üretecek kadar "hatasız" bir self-play partneri az sayıda olmuştur).

MCTS araması ise (200 simülasyon, kök düğümün tüm çocuklarının ziyaret-ağırlıklı Q'su) bu yanılgıyı **düzeltiyor**: −0.959, yani neredeyse kesin bir kayıp -- solver'ın kesin sonucuyla (zorunlu mağlubiyet) işaret olarak uyumlu.

Bu, M8.5'teki kazanma-tahmini düzeltmesinin tam gerekçesidir: gösterge artık **ham `value` yerine arama sonucunu (görünür, birincil yüzde) gösteriyor**, ham değeri ise küçük bir "Sezgi: %…" satırında ikincil bilgi olarak bırakıyor. Kullanıcının orijinal hata raporundaki "%99 gösterge, Berk 1. hamleden beri teorik olarak kaybediyor" gözlemiyle aynı kökten kaynaklanıyor: ham değer, aramanın düzelttiği sistematik bir aşırı-güven kaynağı.

## Hata analizinde kullanım notu

Bu vaka, projenin hata-analizi bölümünde "öğrenilmiş değerlendirme fonksiyonlarının kalibrasyon sınırları" örneği olarak kullanılabilir: arama (MCTS/minimax/TD'nin kendi sabit-derinlik aramasıyla) olmadan tek başına bir değer ağının ürettiği güven, özellikle yoğun/geç-oyun pozisyonlarında ciddi şekilde yanıltıcı olabilir.

## M8.6: `runs/m8/win_estimate.csv` üzerinde özet istatistikler

**Kaynak:** aynı dosya, `scripts/analyze_win_estimate.py --seed 0`'ın ürettiği 5 oyun / 69 sarı (`az_s200`) pozisyonu.

- **Toplam sarı pozisyon sayısı: 69.**
- **Önemli metodolojik not:** `solver_outcome_for_yellow` bu 69 satırın **hepsinde −1** (sabit) -- bu analiz script'i özellikle sarının kaybettiği oyunlardan örnek topluyor (yukarıdaki zugzwang vakasını göstermek için tasarlandı), dengeli/rastgele bir örneklem değil. Bu nedenle `raw_value`/`search_value` ile `solver_outcome_for_yellow` arasında klasik bir Pearson/Spearman korelasyonu **tanımsızdır** (sabit bir değişkenin varyansı sıfır olduğu için payda sıfıra bölünür). Bunun yerine, aynı soruyu yanıtlayan daha anlamlı bir metrik kullanıldı: **değerin yanlış yönde (pozitif, yani "avantajlıyım" derken) olduğu oranı**, oyun aşamasına göre.

### "Ham value > 0.8 VE teorik olarak kayıp" oranı (aşamaya göre)

Hamle sayısı = `moves_so_far` dizisinin uzunluğu (oynanan taş sayısı). Açılış: 0-10, orta oyun: 11-25, oyun sonu: 26+.

| Aşama | n (pozisyon) | raw_value > 0.8 | ...VE teorik kayıp | % (aşama içinde) |
|---|---|---|---|---|
| Açılış (0-10) | 25 | 0 | 0 | %0,0 |
| Orta oyun (11-25) | 38 | 30 | 30 | %78,9 |
| Oyun sonu (26+) | 6 | 6 | 6 | %100,0 |
| **Tümü** | **69** | **36** | **36** | **%52,2** |

(Bu örneklemde `raw_value > 0.8` olan HER pozisyon aynı zamanda teorik bir kayıp -- yani ağın "yüksek güven" bölgesi tamamen bu kayıp-pozisyon örneklemiyle örtüşüyor; beklenen bir sonuç, çünkü veri seti zaten "sarı kaybetti" oyunlarından seçildi.)

### Ham değer vs arama değeri: yanlış-yönde-güven oranı (gerçek sonuç her satırda kayıp)

| Aşama | n | ortalama `raw_value` | `raw_value` > 0 (yanlış güven) | ortalama `search_value` | `search_value` > 0 (yanlış güven) |
|---|---|---|---|---|---|
| Açılış (0-10) | 25 | −0,812 | %0,0 (0/25) | −0,691 | %20,0 (5/25) |
| Orta oyun (11-25) | 38 | +0,833 | %94,7 (36/38) | −0,011 | %55,3 (21/38) |
| Oyun sonu (26+) | 6 | +0,927 | %100,0 (6/6) | −0,743 | %0,0 (0/6) |
| **Tümü** | **69** | **+0,245** | **%60,9 (42/69)** | **−0,321** | **%37,7 (26/69)** |

**Yorum:** Açılışta hem ham değer hem arama doğru şekilde pesimist (sarı henüz kayba o kadar yakın değil ya da ağ henüz kafası karışmamış). Orta oyunda ham değer neredeyse her zaman (**%94,7**) yanlışlıkla "avantajlıyım" diyor -- ana metinde anlatılan zugzwang körlüğü tek bir vaka değil, sistemik bir orta-oyun deseni. Arama bunu **%55,3**'e düşürüyor (hâlâ sık ama yarıya yakın iyileşme). Oyun sonuna gelindiğinde ilginç bir ayrışma var: ham değer **tamamen** (6/6) yanlış kalıyor (ağ hâlâ "kazanıyorum" sanıyor) ama arama **tamamen** (0/6) doğru hâle geliyor -- 200 simülasyonluk MCTS, ufku tahtanın sonuna yetecek kadar derinleştiğinde zorunlu kaybı güvenilir şekilde görüyor.
