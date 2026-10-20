# Connect Four: Sıfırdan Öğrenen Ajan (BİL 4112 Yapay Zeka Projesi)

## Proje özeti
DEÜ BİL 4112 dersi için, Stanford CS221 proje formatında bir proje.
Hedef: Connect Four'u (7 sütun x 6 satır) hiç insan verisi kullanmadan, sıfırdan self-play ile öğrenen
bir ajan geliştirmek ve "profesyonel" seviyeye ne kadar yaklaştığını, oyunu tamamen çözen bir solver'a
karşı ölçmek.

Stanford formatı gereği her deney şu yapıda raporlanır:
- **Baseline'lar:** random, kural tabanlı, minimax + alpha-beta (elle yazılmış değerlendirme fonksiyonu)
- **Ana yöntem A:** TD öğrenme ile self-play (öğrenilen değerlendirme fonksiyonu)
- **Ana yöntem B:** AlphaZero-lite (MCTS + policy/value ağı, self-play)
- **Oracle:** Pascal Pons'un Connect Four solver'ı (third_party/connect4)
- **Analiz:** öğrenme eğrileri, hata analizi, ablation, etik değerlendirme

## Donanım ve ortam
- İşletim sistemi: Windows 11 (yerel; WSL KULLANILMIYOR). Proje klasörü: `C:\Users\BERK\Desktop\connect4-ai`.
  Kabuk: PowerShell (Git for Windows kurulu).
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU (driver 617.42, CUDA UMD 13.4).
- Python 3.11+, sanal ortam: `.venv` (aktive etmek için: `.venv\Scripts\Activate.ps1`).
- **PyTorch CUDA'lı sürümle kurulmalı.** Düz `pip install torch` Windows'ta CPU sürümünü kurar. `nvidia-smi`'deki
  CUDA sürümüne uygun komutu pytorch.org "Get Started" sayfasından al (`--index-url .../whl/cuXXX`).
- C++ derleyici: MinGW-w64 g++ (WinLibs). Solver bununla derlenir.

**Windows'a özel kurallar:**
- `multiprocessing` kullanan her script'te kod `if __name__ == "__main__":` bloğu içinde olmalı
  (Windows "spawn" kullanır).
- Dosya yolları için her zaman `pathlib.Path` kullan, elle `/` veya `\` birleştirme yapma.
- Dosyaları açarken her zaman `encoding="utf-8"` belirt.
- Uzun eğitimleri ben ayrı bir PowerShell penceresinde çalıştırırım. Bana o pencerede çalıştıracağım tek satırlık
  komutu ver (`nohup` yok).
- Kütüphaneler: numpy, torch, pytest, pandas, matplotlib, pyyaml, tqdm

## Ana metrikler (projenin "başarı" tanımı)
1. **Optimal hamle oranı (OMR):** Solver ile etiketlenmiş test pozisyonlarında, ajanın seçtiği hamle ne kadar
   iyi? İki ayrı tanım kullanılır:
   - **OMR-weak (ANA METRİK):** ajanın hamlesi, pozisyonun teorik sonucunu (sign(score): kazanç/beraberlik/
     kayıp) koruyor mu? Yani `sign(scores[hamle]) == sign(max(scores))`.
   - **OMR-strong:** ajanın hamlesi max skorlu hamlelerden biri mi (en hızlı kazanç / en geç kayıp).
   Her ikisi için ayrı "trivial" tanımı vardır: tüm legal hamleler o tanıma göre optimalse pozisyon
   trivial'dır. Raporlarda OMR hem tüm sette hem trivial olmayanlarda verilir. Oyun aşamasına göre de ayrı
   raporlanır: açılış (0-10 taş), orta oyun (11-25 taş), oyun sonu (26+ taş).
2. **Solver'a karşı sonuç:** Ajan 1. oyuncu ve 2. oyuncu olarak solver'a karşı galibiyet/beraberlik/mağlubiyet.
3. **Elo:** Tüm ajanlar arasında turnuva ile hesaplanır.
4. **Öğrenme eğrisi:** Self-play oyun sayısına göre OMR.

Proje hedefi: ilk oyuncu olarak solver'a karşı kaybetmemek ve test setinde %90'ın üzerinde OMR.

## Klasör yapısı
```
connect4-ai/
  CLAUDE.md
  README.md
  requirements.txt
  configs/              # deney ayarları (yaml)
  c4/                   # ana python paketi
    board.py            # bitboard tabanlı oyun motoru
    solver.py           # Pons solver wrapper'ı
    agents/
      base.py           # ortak Agent arayüzü
      random_agent.py
      heuristic_agent.py
      minimax_agent.py
      td_agent.py
      az/               # AlphaZero-lite: mcts.py, net.py, selfplay.py, train.py
    eval/
      testset.py        # test seti üretimi ve yükleme
      metrics.py        # OMR ve aşama bazlı metrikler
      tournament.py     # ajan-ajan maçları
      elo.py
  scripts/              # komut satırı giriş noktaları (generate_testset.py, train_td.py, ...)
  tests/                # pytest testleri
  third_party/connect4/ # Pons solver (DOKUNMA, sadece derle ve çağır)
  data/                 # test setleri (gitignore, büyük dosyalar)
  runs/<run_adi>/       # checkpoint'ler, metrics.csv, config kopyası (gitignore)
  reports/figures/      # rapor grafikleri
```

## Sabit kurallar ve konvansiyonlar

**Kritik: perspektif kuralı (en sık hata kaynağı).**
- Tüm değerler, skorlar ve ödüller **sırası gelen oyuncunun bakış açısından** tutulur (negamax konvansiyonu).
  Kazanç +1, beraberlik 0, kayıp -1.
- MCTS ve TD'de değer bir üst seviyeye taşınırken işaret çevrilir. Bu kuralı kontrol eden testler zorunludur.

**Diğer konvansiyonlar:**
- **Sütunlar:** Kod içinde 0-6 (0 = en sol). Pons solver 1-tabanlı (1-7) hamle dizisi bekler. Dönüşüm sadece
  `c4/solver.py` içinde yapılır.
- **Solver skorları:** Solver'ın skor konvansiyonunu kaynak kodunu okuyarak doğrula. Kendi konvansiyonumuza
  çeviren fonksiyon için test yaz.
- **Ajan arayüzü:** Her ajan `select_move(board) -> int` metodunu uygular. İsteğe bağlı olarak
  `move_scores(board) -> dict[int, float]` de sunar.
- **Tekrarlanabilirlik:** Her script `--seed` alır. Her eğitim koşusu, kullandığı config'i `runs/<run_adi>/`
  içine kopyalar.

## Claude Code için çalışma kuralları
1. Bana (kullanıcıya) her zaman Türkçe cevap ver. Kod, değişken adları ve yorumlar İngilizce olsun.
2. Küçük adımlarla çalış. Her modülü yazdıktan sonra testini yaz ve `pytest -q` çalıştır.
3. **Uzun eğitim koşusu başlatma.** Oturum içinde en fazla ~2 dakikalık bir "smoke test" çalıştır. Uzun eğitim
   için bana ayrı bir PowerShell penceresinde çalıştıracağım komutu ver.
4. Terminale uzun log basma. Eğitimler metrikleri `runs/<run_adi>/metrics.csv` dosyasına yazar. Sen sadece
   özetini oku.
5. `third_party/` altındaki koda dokunma.
6. Her tamamlanan milestone sonunda git commit at (kısa, açıklayıcı mesaj).
7. Emin olmadığın bir tasarım kararında tahmin etme, bana sor.
8. Her görevin sonunda aşağıdaki formatta bir **Oturum Raporu** ver (en fazla 30 satır):

```
## Oturum Raporu
- Yapılanlar: (dosya: ne değişti)
- Test durumu: (X passed / Y failed, başarısız olan varsa adı)
- Önemli sayılar: (varsa: OMR, kazanma oranı, süre vb.)
- Benim çalıştırmam gereken komutlar: (varsa)
- Açık sorunlar / emin olmadığım noktalar:
- Sonraki önerilen adım:
```

## Milestone durumu
- [x] M1: Oyun motoru (bitboard) + testler
- [x] M2: Solver entegrasyonu + solver etiketli test seti
- [x] M3: Baseline'lar (random, heuristic, minimax) + turnuva + Elo + OMR değerlendirmesi
- [x] M4: TD self-play ajanı + öğrenme eğrisi
- [x] M5: AlphaZero-lite (MCTS + ağ) + eğitim
- [x] M6: Deneyler: ablation, hata analizi, zugzwang (tek-çift tehdit) testi
- [x] M7: Grafikler + rapor için tablolar
- [x] M8: 3D demo oyunu (Three.js, yerel Python sunucu üzerinden AZ ajanı, birinci şahıs kamera, hayalet taş, rakip karakter "Berk", ajanın düşüncesini gösteren hologram göstergeler)
