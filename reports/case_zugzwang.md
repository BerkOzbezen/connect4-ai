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
