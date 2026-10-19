# M8 — 3D Demo Oyunu: "Makineye Karşı Connect Four"

## Amaç
Eğittiğimiz GERÇEK ajanlara (checkpoint'ler) karşı, tarayıcıda çalışan, atmosferli bir 3D Connect Four oyunu.
Kitle: ders hocası (canlı demo) ve 5 dakikalık proje videosu.
Mesaj: "Bu ajan oyunu sıfırdan kendi kendine öğrendi; şimdi onun nasıl düşündüğünü görerek ona karşı oynayın."

## İlkeler
- Ajanlar yeniden yazılmaz: `c4/` paketindeki mevcut ajanlar ve checkpoint'ler kullanılır.
- İnternetsiz çalışır: tüm JS kütüphaneleri `demo/static/vendor/` altında yerel (sürüm sabit: three@0.160.0).
- Dış model dosyası YOK: tüm 3D nesneler (oda, masa, tahta, el, robot) kodla (procedural) üretilir. Lisans riski sıfır.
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
    js/board.js        # tahta, taşlar, düşme animasyonu, kazanma çizgisi, taş yığınları
    js/room.js         # oda: masa, mobilya, pencere, aydınlatma sahnesi
    js/hand.js         # oyuncunun eli (procedural)
    js/character.js    # rakip karakter "Deniz" (procedural)
    js/anim.js         # easing + 2 kemikli IK yardımcıları
    js/hologram.js     # ajanın düşüncesini gösteren göstergeler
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
- **Gerçek dünya ölçeği (metre):** masa ~1.4×0.8 m, yükseklik 0.75 m; tahta ~0.31×0.27 m + küçük bir ayaklık; taş çapı ~3.2 cm. Her şey `board.js`/`room.js` içinde metre cinsinden tanımlı.
- **Oda:** aydınlık, sıcak tonlu bir oturma odası. Krem duvarlar, prosedürel ahşap parke zemin, halı, ahşap masa, kanepe, kitaplık (renkli kitaplar), 2-3 saksı bitki, 2 duvar tablosu, tavandan sarkan bir lamba, büyük pencere (gökyüzü gradyanı + uzak ağaç/bina siluetleri). Masanın karşısında Deniz'in oturduğu sandalye. Tahtanın delikleri ve arkası bu odayı gösterir.
- **Işık (sadece gündüz):** pencereden giren güçlü güneş (sıcak `DirectionalLight`, yumuşak gölge) + gök/zemin `HemisphereLight`. Ortam seçimi yok. ACES tone mapping, sRGB, hafif sis. `EffectComposer` (RenderPass + `UnrealBloomPass` + `OutputPass`) ile çok yüksek eşikli (~0.97), ince bir bloom — sadece gerçekten parlak şeyler (güneş parıltısı, kazanma vurgusu, ileride hologram) parlar; tahta/mobilya üstünde parlama OLMAMALI.
- **Tahta:** mavi çerçeve, iki ince panel (`Shape` + delikler + `ExtrudeGeometry`, 7×6 yuva) — delikler arkaya açık, taşlar aralarında kayar; arka panelin hemen arkasında deliksiz, yarı saydam koyu bir "füme" panel (~%55 opaklık) var, böylece arkadaki her şey (Deniz, oda) soluklaşır ve boş delik hep "boş" okunur. Küçük bir ayaklıkla masaya oturur. Taşlar pahlı silindirler (clearcoat'lı `MeshPhysicalMaterial`): oyuncu KIRMIZI (#d62828), yapay zeka SARI (#f6c90e) — renk, motorun oyuncu numarasına değil insan/YZ rolüne bağlıdır.
- **Düşme:** gerçek yerçekimiyle (9.8 m/s²) düşüş + 2 küçük sekme. Kazanma: 4 taş kendi renginde parlar (beyaza dönmez), çizgi boyunca ışık süpürmesi.
- **Kamera:** neredeyse tam cepheden (klasik Connect Four görüntüsü) — göz, tahta merkezine yakın yükseklikte, en fazla ~4° aşağı eğimli. Tahtaya pencere oranına göre hesaplanan bir mesafede (~0.6-0.8 m) — tahta ekran yüksekliğinin ~%40-50'si, hiçbir pencere oranında kadraj dışına taşmaz. Tahtanın üstünde, karşıda oturan Deniz'in kafası ve omuzları görünür. Fareyle sınırlı/güvenli baş hareketi (fare sağa → bakış sağa, fare yukarı → bakış yukarı), çok hafif nefes salınımı. İmlecin üstünde olduğu sütun hafifçe vurgulanır.

## Oyuncunun eli (procedural, `hand.js`)
- Birinci şahıs oyunlardaki gibi sadece el + kısa bilek manşeti (nötr gri-mavi, ASLA kırmızı/sarı) — uzun kol/kol kaslı yok. IK kullanmaz: dinlenme ve sütun-üstü hedef pozisyonları arasında doğrudan konum lerp'i.
- Boşta: masada kırmızı yığının yanında, kısmen görünür, kırmızı taşı avucunda tutar (parmaklar kapalı).
- Sütun üstünde gezinirken (fare ya da klavye ile) el tahtanın üst kenarının hemen üstüne, o sütunun üzerine yumuşakça kayar; tahta düzleminin önünde kalır, asla arkasına geçmez.
- Tıklayınca (veya 1-7 tuşu: el önce o sütuna gider): parmaklar açılır, taş serbest kalır ve mevcut düşme fiziğine devredilir, el dinlenme pozisyonuna döner ve yeni taş "alır".
- Masada oyuncunun önünde 21 taşlık kırmızı bir yığın var; her hamlede bir taş azalır (`board.js`'in `setupPiles`/`createPile` yardımcıları).

## Rakip karakter "Deniz" (procedural, `character.js`)
Robot DEĞİL, Nintendo Mii / Playmobil tarzı stilize bir insan karakter (gerçekçi insan yüzü ürkütücü olur). Masanın karşısındaki sandalyede oturur; kafası ve omuzları tahtanın üstünde görünür.
- **Gövde:** büyük yuvarlak kafa, sakin petrol yeşili kazak gövde (kırmızı/sarı YOK -- "sarı oyuncu" ipucu zaten HUD ve taş yığınından anlaşılıyor), omuz-dirsek eklemli kollar (`anim.js`'in 2 kemikli IK'sı ile, gerçek bone/skinning değil, iki segment doğrudan yönlendirilir), eldiven tarzı eller. Boşta kollar kucakta/masa altında (tahtanın deliklerinden görünmez). Pürüzsüz saç (kep + kakül), sıcak nötr ten rengi.
- **Yüz:** hareket eden göz bebekleri (oyuncunun gezindiği sütunu veya düşünürken adayları takip eder), göz kırpma (göz kapağı ölçeklenir), kaşlar (dönme + yükseklik ile ifade), birkaç şekil arasında geçiş yapan ağız (düz, gülümseme, geniş gülümseme, üzgün, "o" şaşkın — her biri ayrı bir `ShapeGeometry`, görünürlük değiştirilerek seçilir).
- **Durum makinesi:** boşta (nefes, aralıklı göz kırpma) → oyuncunun sırasında (gözleri sütunu takip eder) → düşünüyor (çatık kaş; `/api/agent_move` yanıtındaki `analysis`'ten en çok düşünülen 2-3 sütuna sırayla bakıp seçtiği sütunda karar kılar; toplam en az 700 ms) → hamle (kol tahtanın üstünden uzanır, sarı taş bırakılır — bu an `board.js`'in düşme fiziğini tetikler — kol geri çekilir) → tepki (kazanınca geniş gülümseme + zıplama, kaybedince üzgün sallanma, berabere nötr).
- Masada Deniz'in önünde 21 taşlık sarı bir yığın var, hamlede bir azalır.
- HUD: "Rakip: Deniz ({ajan adı})", "Deniz düşünüyor...", skor "Sen — Deniz — Berabere".

## Hologram ("Düşünceyi göster" açıkken)
- Tahtanın üstünde her sütun için yarı saydam camgöbeği çubuk: AZ'de ziyaret oranı, TD/minimax'ta normalize q. Üstünde yüzde etiketi. Deniz düşünürken çubuklar canlı büyür (gerçek değerlere animasyonla ulaşır).
- Deniz'in yanında "kazanma ihtimali" göstergesi: value → (v+1)/2 yüzdesi, renk geçişli halka.
- "Solver ipucu" açıkken: teorik olarak en iyi sütun(lar)ın deliğinde yeşil halka (oyuncunun sırasında).
- Bloom ile hafif parlama, ince tarama çizgisi efekti.

## Arayüz (HTML katmanı, Türkçe)
- **Başlangıç menüsü:** rakip kartları (isim, kısa açıklama, güç yıldızları), "Kim başlasın?" (Ben / Yapay zeka / Rastgele), anahtarlar: Düşünceyi göster, Solver ipucu. "Oyuna başla".
- **Oyun içi:** üstte skor (Sen – Deniz – Berabere), rakip adı, "Yeni oyun", "Menü".
- **Bitiş bandı:** "Kazandın!" / "Deniz kazandı" / "Berabere!" + "Tekrar" düğmesi.
- **Demo modu (video için):** Yapay zeka vs yapay zeka, iki rakip seçimi, hız kaydırıcısı, otomatik yeni oyun. Bu modda iki karakter yerine tek Deniz + "hayalet el" de olabilir; basit tut.
- **Hakkında paneli:** projenin 3 cümlelik özeti ve ana sonuçlar (AZ-200 solver'a karşı 50/50; %93 optimal hamle).

## Performans ve kalite hedefleri
- RTX 4060 Laptop'ta 60 fps. Gölge tek ışıktan.
- Pencere yeniden boyutlanınca düzgün ölçeklenir.
- Konsolda hata yok.

## Test
- `tests/test_demo_api.py`: /api/state legal hamle ve kazanma tespiti (Board ile birebir), kazanan hücre listesi doğru; /api/agent_move her ajan için legal hamle döndürüyor; tek hamlede kazanılan pozisyonda az_s50 ve td_cnn_d1 kazandıran hamleyi seçiyor; analysis alanlarının şekli doğru; solver yoksa 503.
- Görsel kısımlar için her oturum sonunda manuel kontrol listesi (Oturum Raporu'nda).

## Oturum planı (her biri ayrı prompt)
- **M8.1 — İskelet:** sunucu + API + testler; basit ama çalışan 3D sahne (sadece tahta, taşlar, düşme animasyonu, tıklayarak oynama, kazanma vurgusu), rakip seçimi için minimal menü, start_demo.ps1. Uçtan uca oynanabilir.
- **M8.2 — Atmosfer:** oda, ışık, gölge, post-processing, kamera hissi.
- **M8.3 — Karakterler:** oyuncunun eli ve rakip karakter "Deniz", animasyonlar, yüz ifadeleri.
- **M8.4 — Düşünce ve cila:** hologram, kazanma ihtimali göstergesi, solver ipucu, tam menü, demo modu, hakkında paneli, README bölümü.
