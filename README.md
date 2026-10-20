# Connect Four: Sıfırdan Öğrenen Ajan

DEÜ BİL 4112 Yapay Zeka dersi projesi. Detaylı proje tanımı, klasör yapısı ve konvansiyonlar
için `CLAUDE.md`'ye bakın.

## Kurulum

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

## Testler

```powershell
pytest -q
```

(`pytest.ini`'deki `pythonpath = .` sayesinde proje kökünden düz `pytest -q` çalışır; `python -m
pytest` kullanmaya gerek yok.)

## Solver (third_party/connect4)

`third_party/connect4`, Pascal Pons'un [Connect 4 Game Solver](https://github.com/PascalPons/connect4)
reposunun bir git submodule'üdür (AGPL v3). Bu klasördeki kaynağa dokunulmaz; sadece derlenip
stdin/stdout üzerinden çağrılır (`c4/solver.py`).

İlk kurulumda submodule'ü çekmek için:

```powershell
git submodule update --init --recursive
```

Solver'ı yeniden derlemek için (proje köküden):

```powershell
g++ --std=c++11 -W -Wall -O3 -DNDEBUG -static -o third_party/bin/c4solver.exe third_party/connect4/main.cpp third_party/connect4/Solver.cpp
```

**Önemli:** `-static` bayrağı zorunludur. Dinamik link edilen bir derleme, Windows'ta bu makinedeki
WinLibs g++ 16.2.0'ın ürettiği ikili ile PATH'te önce bulunan Git for Windows'un kendi
`libstdc++-6.dll`'i arasındaki ABI uyuşmazlığı yüzünden `ifstream` oluştururken (opening book
yüklenirken) her zaman segfault veriyor. `-static` bu DLL bağımlılığını tamamen ortadan kaldırır.

Açılış kitabını (`7x6.book`, ~33 MB) indirip `third_party/bin/` içine koymak için:

```powershell
curl -L -o third_party/bin/7x6.book https://github.com/PascalPons/connect4/releases/download/book/7x6.book
```

`third_party/bin/` git'e alınmaz (`.gitignore`); her ortamda yukarıdaki iki komutla yeniden
üretilir.

## Demo: "Makineye Karşı Connect Four"

Eğitilmiş gerçek ajanlara karşı tarayıcıda oynanabilen, atmosferli bir 3D Connect Four demosu
(bkz. `demo/DESIGN.md`). Dış model/asset dosyası yok -- oda, tahta, karakter ve hologram tamamen
procedural olarak (three.js ile) üretilir; internet bağlantısı gerektirmez.

Çalıştırmak için (proje kökünden, `.venv` kurulu olmalı):

```powershell
.\start_demo.ps1
```

Bu, `127.0.0.1:8000` adresinde bir FastAPI sunucusu başlatır ve tarayıcıyı otomatik açar.
Ajanlar (ve GPU varsa onun checkpoint'leri) ilk istekte tembel yüklenir, bu yüzden sunucu hemen
açılır ama bir ajanla ilk hamle birkaç saniye sürebilir.

**Özellikler:**
- Gerçek dünya ölçeğinde 3D sahne: oturma odası, masa, mavi plastik tahta, gerçek yerçekimiyle
  düşen taşlar.
- Rakip karakter "Berk": yüz ifadeleri, göz takibi, düşünürken sütunlar arasında bakış gezintisi,
  kazanma/kaybetme/tehdit tepkileri.
- Hologram: Berk düşünürken her sütun için bir "ne kadar beğendiği" çubuğu + kazanma tahmini
  yüzdesi; isteğe bağlı solver ipucu (teorik en iyi sütun).
- Demo modu: iki yapay zekayı birbirine karşı izleyin (video çekimi için) -- hız ayarlanabilir,
  oyun bitince otomatik yeniden başlar.
- "Hakkında" paneli: projenin özeti ve solver'a karşı elde edilen gerçek sonuçlar.

Ekran görüntüleri eklenecekse `reports/figures/` altına konur (diğer rapor grafikleriyle birlikte).
