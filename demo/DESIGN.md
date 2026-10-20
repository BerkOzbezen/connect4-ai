# M8 — 3D Demo Oyunu: "Makineye Karşı Connect Four"

## Amaç
Eğittiğimiz GERÇEK ajanlara (checkpoint'ler) karşı, tarayıcıda çalışan, atmosferli bir 3D Connect Four oyunu.
Kitle: ders hocası (canlı demo) ve 5 dakikalık proje videosu.
Mesaj: "Bu ajan oyunu sıfırdan kendi kendine öğrendi; şimdi onun nasıl düşündüğünü görerek ona karşı oynayın."

## İlkeler
- Ajanlar yeniden yazılmaz: `c4/` paketindeki mevcut ajanlar ve checkpoint'ler kullanılır.
- İnternetsiz çalışır: tüm JS kütüphaneleri `demo/static/vendor/` altında yerel (sürüm sabit: three@0.160.0).
- Dış model dosyası YOK: tüm 3D nesneler (oda, masa, tahta, hayalet taş, karakter) kodla (procedural) üretilir. Lisans riski sıfır.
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
    js/main.js         # oyun döngüsü, durum makinesi, demo modu
    js/api.js          # backend çağrıları
    js/scene.js        # renderer, kamera, ışık, post-processing, oda
    js/board.js        # tahta, taşlar, hayalet taş, düşme animasyonu, kazanma çizgisi, taş yığınları
    js/room.js         # oda: masa, mobilya, pencere, aydınlatma sahnesi
    js/character.js    # rakip karakter "Berk" (procedural)
    js/anim.js         # easing + 2 kemikli IK yardımcıları
    js/hologram.js     # Berk'in düşüncesini gösteren hologram çubuklar + solver ipucu halkaları
    js/ui.js           # menüler, skor, bannerlar, hakkında paneli, demo kontrolleri
    vendor/three/      # three.module.js + gerekli addons (sabit sürüm)
tests/test_demo_api.py
start_demo.ps1
```

## API (durumsuz: her istekte hamle geçmişi gönderilir)
- `GET /api/agents` → `[{id, name_tr, description_tr, stars(1-5), kind}]`
- `POST /api/state` `{moves:"3342"}` → `{legal:[...], next_player:1|2, result:null|"p1"|"p2"|"draw", winning_cells:[[col,row],...], threats:{mover:[...], waiting:[...]}}`
  - `threats.mover`: sırası gelen oyuncunun hemen oynayarak kazanacağı sütunlar.
  - `threats.waiting`: sırası gelmeyen oyuncunun (rakibin) hemen kazanacağı sütunlar.
  - Frontend bunu, bir önceki `/api/state` çağrısıyla karşılaştırarak Berk'in tehdit tepkilerini sürer (bkz. "Tehdit tepkileri").
- `POST /api/agent_move` `{moves, agent}` → `{move, think_ms, analysis:{kind, visits:[7]|null, q:[7] (oynanamaz=null), value:float|null}}`
  - AZ: visits = MCTS ziyaret dağılımı, q = kök Q değerleri, value = ağın kök değer tahmini.
  - TD / minimax: visits = null, q = move_scores (normalize edilmiş), value = en iyi q.
  - random / heuristic: analiz minimal (`kind: "none"`, diğerleri null).
- `POST /api/solver` `{moves}` → `{scores:[7], best:[...]}`; solver bulunamazsa 503 ve arayüz ipucunu gizler.
- Ajanlar: `random` (Rastgele), `heuristic` (Kural tabanlı), `minimax6` (Minimax-6), `td_linear` (TD-Lineer), `td_cnn_d1` (TD-CNN), `td_cnn_d3` (TD-CNN + arama), `az_s0` (AlphaZero – sadece sezgi), `az_s50` (AlphaZero-50), `az_s200` (AlphaZero-200, "usta").
- Checkpoint'ler otomatik bulunur (ilgili run klasöründeki en büyük numaralı ckpt). GPU varsa GPU.

## Sahne
- **Gerçek dünya ölçeği (metre):** masa ~1.4×0.8 m, yükseklik 0.75 m; tahta ~0.31×0.27 m + küçük bir ayaklık; taş çapı ~3.2 cm. Her şey `board.js`/`room.js` içinde metre cinsinden tanımlı.
- **Oda:** aydınlık, sıcak tonlu bir oturma odası. Krem duvarlar, prosedürel ahşap parke zemin, halı, ahşap masa, kanepe, kitaplık (renkli kitaplar), 2-3 saksı bitki, 2 duvar tablosu, tavandan sarkan bir lamba, büyük pencere (gökyüzü gradyanı + uzak ağaç/bina siluetleri). Masanın karşısında Berk'in oturduğu sandalye. Tahtanın delikleri ve arkası bu odayı gösterir.
- **Işık (sadece gündüz):** pencereden giren güçlü güneş (sıcak `DirectionalLight`, yumuşak gölge) + gök/zemin `HemisphereLight`. Ortam seçimi yok. ACES tone mapping, sRGB, hafif sis. `EffectComposer` (RenderPass + `UnrealBloomPass` + `OutputPass`) ile çok yüksek eşikli (~0.97), ince bir bloom — sadece gerçekten parlak şeyler (güneş parıltısı, kazanma vurgusu, hologram) parlar; tahta/mobilya üstünde parlama OLMAMALI.
- **Tahta:** mavi çerçeve, iki ince panel (`Shape` + delikler + `ExtrudeGeometry`, 7×6 yuva) — delikler arkaya açık, taşlar aralarında kayar; arka panelin hemen arkasında deliksiz, yarı saydam koyu bir "füme" panel (~%55 opaklık) var, böylece arkadaki her şey (Berk, oda) soluklaşır ve boş delik hep "boş" okunur. Küçük bir ayaklıkla masaya oturur. Taşlar pahlı silindirler (clearcoat'lı `MeshPhysicalMaterial`): oyuncu KIRMIZI (#d62828), yapay zeka SARI (#f6c90e) — renk, motorun oyuncu numarasına değil insan/YZ rolüne bağlıdır.
- **Düşme:** gerçek yerçekimiyle (9.8 m/s²) düşüş + 2 küçük sekme. Kazanma: 4 taş kendi renginde parlar (beyaza dönmez), çizgi boyunca ışık süpürmesi.
- **Kamera:** neredeyse tam cepheden (klasik Connect Four görüntüsü) — göz, tahta merkezine yakın yükseklikte, en fazla ~4° aşağı eğimli. Tahtaya pencere oranına göre hesaplanan bir mesafede (~0.6-0.8 m) — tahta ekran yüksekliğinin ~%40-50'si, hiçbir pencere oranında kadraj dışına taşmaz. Tahtanın üstünde, karşıda oturan Berk'in kafası ve omuzları görünür. Fareyle sınırlı/güvenli baş hareketi (fare sağa → bakış sağa, fare yukarı → bakış yukarı), çok hafif nefes salınımı. İmlecin üstünde olduğu sütun hafifçe vurgulanır.

## Oyuncunun hamlesi: "hayalet taş" (procedural, `board.js`)
El/kol YOK -- klasik bir "ghost piece": oyuncunun sırasında, gezinilen sütunun tam üstünde, tahtanın üst kenarının hemen üstünde, yarı saydam (opaklık ~0.4) kırmızı bir taş belirir; hafifçe yukarı-aşağı süzülür ve yavaşça döner (bir "hologram" hissi için). Tahta düzleminin önünde kalır, asla arkasına geçmez, Berk'in yüzünü asla kapatmaz.
- Tıklayınca (veya 1-7 tuşu): hayalet taş kaybolur, gerçek (opak) kırmızı taş aynı konumdan düşmeye başlar -- mevcut düşme fiziğine (`dropPiece`) sorunsuzca devreder.
- Masada oyuncunun önünde 21 taşlık kırmızı bir yığın var; her hamlede bir taş azalır (`board.js`'in `setupPiles`/`createPile` yardımcıları).
- Demo modunda (bkz. aşağı) kırmızı tarafı oynayan ajan için de aynı hayalet taş kullanılır -- gerçek bir karakter/el yok.

## Rakip karakter "Berk" (procedural, `character.js`)
Robot DEĞİL, Nintendo Mii / Playmobil tarzı stilize bir insan karakter (gerçekçi insan yüzü ürkütücü olur). Masanın karşısındaki sandalyede oturur; kafası ve omuzları tahtanın üstünde görünür.
- **Gövde:** büyük yuvarlak kafa, sakin petrol yeşili kazak gövde (kırmızı/sarı YOK -- "sarı oyuncu" ipucu zaten HUD ve taş yığınından anlaşılıyor), omuz-dirsek eklemli kollar (`anim.js`'in 2 kemikli IK'sı ile, gerçek bone/skinning değil, iki segment doğrudan yönlendirilir), eldiven tarzı eller. Boşta kollar kucakta/masa altında (tahtanın deliklerinden görünmez). Pürüzsüz saç (kep + kakül), sıcak nötr ten rengi.
- **Yüz:** hareket eden göz bebekleri (oyuncunun gezindiği sütunu veya düşünürken adayları takip eder), göz kırpma (göz kapağı ölçeklenir), kaşlar (dönme + yükseklik ile ifade), birkaç şekil arasında geçiş yapan ağız (düz, gülümseme, geniş gülümseme, üzgün, "o" şaşkın — her biri ayrı bir `ShapeGeometry`, görünürlük değiştirilerek seçilir).
- **Durum makinesi:** boşta (nefes, aralıklı göz kırpma) → oyuncunun sırasında (gözleri sütunu takip eder) → düşünüyor (çatık kaş; `/api/agent_move` yanıtındaki `analysis`'ten en çok düşünülen 2-3 sütuna sırayla bakıp seçtiği sütunda karar kılar; toplam en az 700 ms) → hamle (kol tahtanın üstünden uzanır, sarı taş bırakılır — bu an `board.js`'in düşme fiziğini tetikler — kol geri çekilir) → tepki.
- **Tepkiler (`react(kind)`):** kazanınca geniş gülümseme + zıplama ("win"), kaybedince üzgün sallanma ("lose"), berabere nötr ("draw"). **Tehdit tepkileri (M8.4):** kendi hamlesi yeni bir kazandıran tehdit oluşturduysa hafif gülümseme ("threat"); oyuncunun hamlesi Berk'in bir tehdidini blokladıysa şaşkın kaş + "o" ağız ("block"); oyuncunun hamlesi yeni bir tehdit kurduysa endişeli kaş ("worried"). Bu üçü `/api/state`'in `threats` alanından, bir önceki ve yeni durum karşılaştırılarak `main.js`'in `reactToThreats()` fonksiyonunda tetiklenir.
- Masada Berk'in önünde 21 taşlık sarı bir yığın var, hamlede bir azalır.
- HUD: "Rakip: Berk ({ajan adı})", "Berk düşünüyor...", skor "Sen — Berk — Berabere".

## Hologram (`hologram.js`, "Düşünceyi göster" açıkken, varsayılan AÇIK)
- **Yerleşim:** tahtanın ÖNÜNDE, masanın üstünde (tahtanın ayaklığının hemen önü), her sütunla aynı hizada 7 yarı saydam camgöbeği çubuk. Tahtanın ÜSTÜNDE değil -- orada Berk'in yüzü var. Çubuklar kısa tutulur (en fazla ~10cm) ve taşları/Berk'in yüzünü kapatmaz.
- **Değer:** AZ için MCTS ziyaret oranı (en çok ziyaret edilene göre normalize), TD/minimax için normalize q, `(q+1)/2` ile 0..1'e ölçeklenir. Üstünde küçük bir yüzde etiketi (canvas doku, sprite).
- **Animasyon:** herhangi bir ajan (Berk ya da demo modundaki kırmızı taraf) düşünmeye başladığında çubuklar önce 0'a çöker, analiz gelince gerçek değerlere üstel bir yaklaşımla büyür. Seçilen sütunun çubuğu nabız gibi parlar (emissive). Oyuncunun sırasında çubuklar söner (opaklık düşer) ama son analiz görünür kalır.
- random/heuristic gibi analiz döndürmeyen ajanlarda hologram tamamen gizlenir.

## Kazanma tahmini göstergesi (`ui.js`, HUD'da üst-orta)
- "Berk'in kazanma tahmini: %NN" + renk geçişli (kırmızı→sarı→yeşil) yatay çubuk. `value → (v+1)/2 * 100`.
- Sadece Berk'in (sarı tarafın) hamlesi analiz döndürdüğünde güncellenir/görünür; analiz yoksa (random/heuristic) gizlenir.

## Solver ipucu (menüde, varsayılan KAPALI)
- Açıkken ve solver mevcutken, oyuncunun sırasında `/api/solver` bir kez sorgulanır; teorik olarak en iyi sütun(lar)ın hologram çubuğunun altında yeşil bir halka belirir.
- Solver mevcut değilse (ilk `/api/solver` çağrısı 503 dönerse) menüdeki seçenek tamamen gizlenir.

## Demo modu (`main.js`, video için)
- Menüde ayrı bir bölüm: kırmızı taraf ve sarı taraf (Berk) için ayrı ayrı ajan seçimi, hız seçimi (yavaş/normal/hızlı → düşünme süresi 1400/700/250 ms), "Demoyu başlat" düğmesi.
- İki taraf da yapay zeka: kırmızı taraf hayalet taşla "oynar" (kısa bir "nişan alma" anından sonra taş düşer), sarı taraf Berk'in normal kol animasyonuyla oynar. Hologram her iki tarafın düşüncesini de gösterir (toggle açıksa); kazanma tahmini sadece Berk için.
- Üstte "DEMO MODU" rozeti. Oyun bitince 3 saniye sonra otomatik yeni oyun başlar (skor korunur). Herhangi bir tuşa basmak ya da "Menü"ye tıklamak demoyu durdurur ve menüye döner.
- Demo skoru normal oyun skorundan ayrı tutulur (`game.demoScore`).

## Hakkında paneli (menüde "Hakkında" düğmesi)
- Projenin 3 cümlelik özeti (DEÜ BİL 4112 Yapay Zeka dersi; Connect Four'u sıfırdan self-play ile öğrenen ajanlar; Berk de bu ajanlardan biri).
- Ana sonuç: az_s200, Pascal Pons solver'ına karşı 1. oyuncu olarak 50/0/0 (50 galibiyet/0 beraberlik/0 mağlubiyet), triviyal olmayan pozisyonlarda %93.2 OMR-weak (`reports/tables/master_compact.md`'deki gerçek sayılar).
- Her ajan türü için `agents_registry`'deki `description_tr`'den bir cümlelik açıklama listesi.

## Arayüz (HTML katmanı, Türkçe)
- **Başlangıç menüsü:** rakip kartları (isim, kısa açıklama, güç yıldızları), "Kim başlasın?" (Ben / Yapay zeka / Rastgele), anahtarlar: Düşünceyi göster (varsayılan açık), Solver ipucu (varsayılan kapalı, solver yoksa gizli). "Oyuna başla". Ayrıca demo modu bölümü ve "Hakkında" düğmesi.
- **Oyun içi:** üstte skor (Sen – Berk – Berabere), rakip adı, "Yeni oyun", "Menü"; üst-ortada kazanma tahmini göstergesi.
- **Bitiş bandı:** "Kazandın!" / "Berk kazandı" / "Berabere!" (demo modunda "Kırmızı kazandı" / "Sarı (Berk) kazandı") + "Tekrar" düğmesi.

## Performans ve kalite hedefleri
- RTX 4060 Laptop'ta 60 fps. Gölge tek ışıktan.
- Pencere yeniden boyutlanınca düzgün ölçeklenir.
- Konsolda hata yok.

## Test
- `tests/test_demo_api.py`: /api/state legal hamle ve kazanma tespiti (Board ile birebir), kazanan hücre listesi doğru, `threats` alanı (mover/waiting) Board'un `is_winning_move`/`is_winning_move_for_opponent` ile birebir, terminal pozisyonda boş; /api/agent_move her ajan için legal hamle döndürüyor; tek hamlede kazanılan pozisyonda az_s50 ve td_cnn_d1 kazandıran hamleyi seçiyor; analysis alanlarının şekli doğru; solver yoksa 503.
- Görsel kısımlar için her oturum sonunda manuel kontrol listesi (Oturum Raporu'nda).

## Oturum planı (her biri ayrı prompt)
- **M8.1 — İskelet:** sunucu + API + testler; basit ama çalışan 3D sahne (sadece tahta, taşlar, düşme animasyonu, tıklayarak oynama, kazanma vurgusu), rakip seçimi için minimal menü, start_demo.ps1. Uçtan uca oynanabilir.
- **M8.2 — Atmosfer:** oda, ışık, gölge, post-processing, kamera hissi.
- **M8.3 — Karakterler:** oyuncunun eli ve rakip karakter, animasyonlar, yüz ifadeleri.
- **M8.4 — Düşünce ve cila:** oyuncunun eli hayalet taşla değiştirildi, karakter "Berk" olarak adlandırıldı, hologram (tahtanın önünde), kazanma ihtimali göstergesi, solver ipucu, tehdit tepkileri, tam menü, demo modu, hakkında paneli, README bölümü.
