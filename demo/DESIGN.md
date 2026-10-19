# M8 — 3D Demo Oyunu: "Makineye Karşı Connect Four"

## Amaç
Eğittiğimiz GERÇEK ajanlara (checkpoint'ler) karşı, tarayıcıda çalışan, atmosferli bir 3D Connect Four oyunu.
Kitle: ders hocası (canlı demo) ve 5 dakikalık proje videosu.
Mesaj: "Bu ajan oyunu sıfırdan kendi kendine öğrendi; şimdi onun nasıl düşündüğünü görerek ona karşı oynayın."

## İlkeler
- Ajanlar yeniden yazılmaz: `c4/` paketindeki mevcut ajanlar ve checkpoint'ler kullanılır.
- İnternetsiz çalışır: tüm JS kütüphaneleri `demo/static/vendor/` altında yerel (sürüm sabit: three@0.160.0).
- Dış model/ses dosyası YOK: tüm 3D nesneler (oda, masa, tahta, el, robot) kodla (procedural) üretilir, sesler WebAudio ile sentezlenir. Lisans riski sıfır.
- Tek komutla başlar: `.\start_demo.ps1` → sunucu açılır, tarayıcı otomatik açılır.
- Arayüz metinleri Türkçe, kod/değişken adları İngilizce.
- `c4/` çekirdeğinde sadece geriye uyumlu eklemeler yapılabilir (örn. AZAgent'a analiz metodu). Mevcut testler bozulmamalı.

## Mimari
```
demo/
  DESIGN.md            # bu dosya
  server.py            # FastAPI: statik dosyalar + API
  agents_registry.py   # ajan listesi, checkpoint bulma, tembel yükleme + önbellek
  static/
    index.html         # import map + UI katmanı
    css/ui.css
    js/main.js         # oyun döngüsü, durum makinesi
    js/api.js          # backend çağrıları
    js/scene.js        # renderer, kamera, ışık, post-processing, oda
    js/board.js        # tahta, taşlar, düşme animasyonu, kazanma çizgisi
    js/hand.js         # oyuncunun eli (procedural)
    js/robot.js        # rakip robot (procedural)
    js/hologram.js     # ajanın düşüncesini gösteren göstergeler
    js/audio.js        # WebAudio sentez sesler
    js/ui.js           # menüler, skor, bannerlar
    vendor/three/      # three.module.js + gerekli addons (sabit sürüm)
tests/test_demo_api.py
start_demo.ps1
```

## API (durumsuz: her istekte hamle geçmişi gönderilir)
- `GET /api/agents` → `[{id, name_tr, description_tr, stars(1-5), kind}]`
- `POST /api/state` `{moves:"3342"}` → `{legal:[...], next_player:1|2, result:null|"p1"|"p2"|"draw", winning_cells:[[col,row],...]}`
- `POST /api/agent_move` `{moves, agent}` → `{move, think_ms, analysis:{kind, visits:[7]|null, q:[7] (oynanamaz=null), value:float|null}}`
  - AZ: visits = MCTS ziyaret dağılımı, q = kök Q değerleri, value = ağın kök değer tahmini.
  - TD / minimax: visits = null, q = move_scores (normalize edilmiş), value = en iyi q.
  - random / heuristic: analiz minimal.
- `POST /api/solver` `{moves}` → `{scores:[7], best:[...]}`; solver bulunamazsa 503 ve arayüz ipucunu gizler.
- Ajanlar: `random` (Rastgele), `heuristic` (Kural tabanlı), `minimax6` (Minimax-6), `td_linear` (TD-Lineer), `td_cnn_d1` (TD-CNN), `td_cnn_d3` (TD-CNN + arama), `az_s0` (AlphaZero – sadece sezgi), `az_s50` (AlphaZero-50), `az_s200` (AlphaZero-200, "usta").
- Checkpoint'ler otomatik bulunur (ilgili run klasöründeki en büyük numaralı ckpt). GPU varsa GPU.

## Sahne
- **Oda:** loş, sıcak bir çalışma odası. Ahşap masa, arkada kitaplık (kutu kitaplar), saksı bitki, halı, pencerede gece şehir ışıkları (emissive düzlemde bokeh noktaları), duvarda çerçeve.
- **Işık:** masa lambası (sıcak SpotLight, yumuşak gölge, 2048 shadow map) + zayıf ortam ışığı + pencereden soğuk mavi dolgu ışığı. ACES tone mapping, sRGB, hafif sis, ince bloom (hologramlar için), vinyet.
- **Tahta:** mavi çerçeve, `Shape` + delikler + `ExtrudeGeometry` (7×6 yuva), ayaklıklar. Taşlar pahlı silindirler: oyuncu KIRMIZI, yapay zeka SARI.
- **Düşme:** yerçekimiyle düşüş + 2 küçük sekme, her temasta "tık" sesi. Kazanma: 4 taş parlar, çizgi boyunca ışık süpürmesi.
- **Kamera:** birinci şahıs, masada oturur pozisyon. Fareyle sınırlı baş hareketi (±15°), çok hafif nefes salınımı. İmlecin üstünde olduğu sütun hafifçe vurgulanır.

## Oyuncunun eli (procedural)
- Stilize, eldiven benzeri el: avuç + 5 parmak (her biri 2-3 segment, yuvarlatılmış). Ekranın sağ alt tarafından gelir.
- Boşta: kırmızı taşı başparmakla parmaklar arasında tutar, hafif nefes hareketi.
- Sütun üstünde gezinirken el taşla birlikte o sütunun üstüne kayar (yumuşak takip).
- Tıklayınca: parmaklar açılır (eklem rotasyonları), taş düşer, el dinlenme pozisyonuna döner, yeni taş "alır".
- Klavye: 1-7 tuşları ile de oynanabilir.

## Rakip robot (procedural)
- Masanın karşısında oturan sevimli robot: yuvarlak kafa, yüzü bir ekran (emissive), boyun, gövde, iki kol, kıskaç uçlu el.
- Yüz durumları (ekranda çizilen gözler/ifadeler, CanvasTexture): boşta (göz kırpma), düşünüyor (tarama çizgisi / dönen noktalar), emin (kazandıran hamle bulduğunda), mutlu (kazanınca), üzgün (kaybedince), şaşkın (oyuncu tehdidini bloklayınca).
- Düşünme süresi = gerçek hesaplama süresi, en az 700 ms (dramatik etki).
- Hamle: kolunu ilgili sütuna uzatır, sarı taşı bırakır, geri çekilir.

## Hologram ("Düşünceyi göster" açıkken)
- Tahtanın üstünde her sütun için yarı saydam camgöbeği çubuk: AZ'de ziyaret oranı, TD/minimax'ta normalize q. Üstünde yüzde etiketi. Robot düşünürken çubuklar canlı büyür (gerçek değerlere animasyonla ulaşır).
- Robotun yanında "kazanma ihtimali" göstergesi: value → (v+1)/2 yüzdesi, renk geçişli halka.
- "Solver ipucu" açıkken: teorik olarak en iyi sütun(lar)ın deliğinde yeşil halka (oyuncunun sırasında).
- Bloom ile hafif parlama, ince tarama çizgisi efekti.

## Arayüz (HTML katmanı, Türkçe)
- **Başlangıç menüsü:** rakip kartları (isim, kısa açıklama, güç yıldızları), "Kim başlasın?" (Ben / Yapay zeka / Rastgele), anahtarlar: Düşünceyi göster, Solver ipucu, Ses. "Oyuna başla".
- **Oyun içi:** üstte skor (Sen – Makine – Berabere), rakip adı, "Yeni oyun", "Menü".
- **Bitiş bandı:** "Kazandın!" / "Makine kazandı" / "Berabere" + "Tekrar" düğmesi.
- **Demo modu (video için):** Yapay zeka vs yapay zeka, iki rakip seçimi, hız kaydırıcısı, otomatik yeni oyun. Bu modda iki robot yerine tek robot + "hayalet el" de olabilir; basit tut.
- **Hakkında paneli:** projenin 3 cümlelik özeti ve ana sonuçlar (AZ-200 solver'a karşı 50/50; %93 optimal hamle).

## Ses (WebAudio sentez, dosya yok)
- Taş tıkı: kısa filtrelenmiş gürültü patlaması (sekmelerde azalan şiddet).
- Ortam: çok düşük seviyede kahverengi gürültü (oda tonu).
- Robot düşünürken: çok hafif elektronik mırıltı. Kazanma/kaybetme: kısa akorlar.
- Ses varsayılan açık ama kullanıcı etkileşiminden sonra başlar (tarayıcı kuralı).

## Performans ve kalite hedefleri
- RTX 4060 Laptop'ta 60 fps. Gölge tek ışıktan.
- Pencere yeniden boyutlanınca düzgün ölçeklenir.
- Konsolda hata yok.

## Test
- `tests/test_demo_api.py`: /api/state legal hamle ve kazanma tespiti (Board ile birebir), kazanan hücre listesi doğru; /api/agent_move her ajan için legal hamle döndürüyor; tek hamlede kazanılan pozisyonda az_s50 ve td_cnn_d1 kazandıran hamleyi seçiyor; analysis alanlarının şekli doğru; solver yoksa 503.
- Görsel kısımlar için her oturum sonunda manuel kontrol listesi (Oturum Raporu'nda).

## Oturum planı (her biri ayrı prompt)
- **M8.1 — İskelet:** sunucu + API + testler; basit ama çalışan 3D sahne (sadece tahta, taşlar, düşme animasyonu, tıklayarak oynama, kazanma vurgusu), rakip seçimi için minimal menü, start_demo.ps1. Uçtan uca oynanabilir.
- **M8.2 — Atmosfer:** oda, ışık, gölge, post-processing, kamera hissi, sentez sesler.
- **M8.3 — Karakterler:** oyuncunun eli ve rakip robot, animasyonlar, yüz ifadeleri.
- **M8.4 — Düşünce ve cila:** hologram, kazanma ihtimali göstergesi, solver ipucu, tam menü, demo modu, hakkında paneli, README bölümü.
