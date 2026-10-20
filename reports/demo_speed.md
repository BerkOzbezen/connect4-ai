# M8.6: Demo hız profili -- önce/sonra

## Yöntem notu (önemli)

Otomatik ölçüm için headless Chromium + yazılımsal (swiftshader, CPU) render kullanmak
**yanlış sonuç veriyor**: swiftshader'ın CPU'yu doyurması, aynı makinedeki Python sunucu
sürecinin GIL'ini de aç bırakıyor ve her şeyi (hatta `/api/state` gibi 1 ms'lik trivial
çağrıları bile) 1-2 saniyeye kadar şişiriyor -- hatta `minimax6`'ın gerçek hamle süresi
(temiz ölçümde 5-100 ms) bu ortamda 1400-2600 ms gibi görünüyordu. Bu rapordaki "sonra"
sayıları, GPU render'lı (headless değil, gerçek) bir Chromium ile, oyuncunun göreceği
koşullara yakın şekilde ölçüldü. Sunucu da ölçümden önce temiz başlatıldı (önceki
oturumların biriktirdiği durumun etkisini elemek için).

## Önce/sonra (heuristic kırmızı ↔ minimax6 sarı, demo modu)

| | Önce (kullanıcının canlı ölçümü, oynanan oturum) | Sonra (bu oturumun temiz GPU ölçümü, N hamle) |
|---|---|---|
| **Hızlı** | ~1,33 sn/hamle | **~0,40 sn/hamle** (30 hamle, maks 0,59 sn) |
| **Normal** | ~1,60 sn/hamle | **~2,72 sn/hamle** (5 hamle) |
| **Yavaş** | ölçülmedi | **~4,34 sn/hamle** (3 hamle, min 3,63 sn) |

Hedefler (heuristic↔minimax6): Hızlı ≤ 0,7 sn/hamle ✅ (0,40 sn, en kötü örnekte 0,59 sn),
Yavaş ≥ 3 sn/hamle ✅ (4,34 sn, en hızlı örnekte 3,63 sn).

"Önce" ve "sonra" tam aynı yöntemle ölçülmedi (önce = kullanıcının gerçek tarayıcıda elle
oynadığı canlı oturum; sonra = bu oturumun otomatik ama GPU'lu tarayıcı ölçümü) -- yine de
hedeflenen davranış (Hızlı/Normal/Yavaş arasında büyük, net bir fark) artık doğrulanmış
durumda. "Önce" ölçümünün Hızlı/Normal arasındaki farkın küçük görünmesinin olası nedeni:
kullanıcının o oturumda muhtemelen daha ağır bir ajan (örn. `az_s200`/Berk, gerçek MCTS +
ağ çıkarımı ile 100ms-1sn arası hesaplama) kullanmış olması -- heuristic/minimax6 ikilisi
hesaplama açısından ÇOK ucuz (temiz ölçümde 5-100 ms), bu yüzden bu ikilide farkı asıl
belirleyen zaten animasyon/bekleme süreleridir, ajan hesaplama süresi değil.

## Bir hamlenin zaman çizelgesi (ms, aşama aşama)

`MoveTimer` enstrümantasyonu (`demo/static/js/main.js`, `?debug=1` ile konsolda görünür)
her hamleyi şu aşamalara ayırıyor:

1. **bekleme(think)** -- bir önceki hamlenin animasyonu sırasında başlatılan hamle
   hesaplamasının HENÜZ bitmemiş kısmı için beklenen süre (örtüşme optimizasyonu
   çalışıyorsa ~0 ms).
2. **min_think_pad** -- ajan `minThinkMs`'den daha hızlı cevap verdiyse eklenen yapay bekleme
   (Normal/Yavaş'ta "düşünüyormuş gibi" görünmesi için; Hızlı'da 0).
3. **getState** -- hamle sonrası `/api/state` ağ çağrısı (tahtanın yeni durumu, tehditler).
4. **reach_or_aim** -- Berk'in kolunu uzatıp taşı bırakması (animasyon, `animMultiplier`
   ile ölçeklenir) ya da insan oyuncunun "nişan alma" beklemesi.
5. **fall** -- taşın gerçek yerçekimiyle düşmesi + sekmeler (fizik, `animMultiplier` ile
   ölçeklenir).
6. **reaction** -- Berk'in bir tehdide tepki animasyonu (yoksa 0).
7. **inter_move_wait** -- hamleler arası sabit bekleme.

Bilgi amaçlı (toplama dahil değil): **agent_compute_ms** -- ajanın ham hesaplama süresi;
örtüşme optimizasyonu çalıştığında bu süre bir önceki hamlenin aşamalarının "arkasında"
gizlenir, bu yüzden toplama ayrıca eklenmez.

### Örnek -- Hızlı (sonra, temiz ölçüm)

| Aşama | ms |
|---|---|
| bekleme(think) | 0 |
| min_think_pad | 0 |
| getState | 8 |
| reach_or_aim | 281 |
| fall | 146 |
| reaction | 0 |
| inter_move_wait | 81 |
| **Toplam** | **516** |
| (bilgi: agent_compute_ms) | (25) |

### Örnek -- Yavaş (sonra, temiz ölçüm)

| Aşama | ms |
|---|---|
| bekleme(think) | 0 |
| min_think_pad | 1495 |
| getState | 5 |
| reach_or_aim | 553 |
| fall | 389 |
| reaction | 1601 (bir tehdit anı) |
| inter_move_wait | 1503 |
| **Toplam** | **5546** |
| (bilgi: agent_compute_ms) | (7) |

## Yapılan değişiklik

`SPEED_PROFILES.fast`: `reactionMs` 150→80, `interMoveWaitMs` 100→80 (`demo/static/js/main.js`) --
tehdit tepkisi tetiklenen hamlelerde Hızlı modun 0,7 sn sınırına güvenli bir pay bırakmak için.
Diğer tüm ölçekleme (reach/fall/hologram `animMultiplier`, min_think_pad, inter_move_wait) zaten
M8.5'te doğru kurulmuştu; bu oturum onu enstrümante edip (yeni `MoveTimer`), GPU'lu temiz bir
ortamda doğruladı.
