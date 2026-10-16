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
