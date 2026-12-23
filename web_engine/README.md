# Sunucusuz web sürümü

`docs/` klasörü oyunun tamamen tarayıcıda çalışan halidir (GitHub Pages bu klasörü yayınlar).
Python sunucusunun yaptığı işi WebAssembly modülleri yapar:

- `engine.cpp`: AZ ağı + MCTS, TD-CNN / TD-lineer + negamax, minimax
- `solver_wasm.cpp`: Pascal Pons solver'ı (AGPL v3, `third_party/connect4`)
- `export_weights.py`: checkpoint'leri `docs/engine/*.bin` dosyalarına çevirir
- `build.sh`: .wasm dosyalarını derler (`pip install ziglang`)
- `build_site.py`: `demo/static` + buradaki `static/` dosyalarını `docs/` altında birleştirir

Yerelde denemek için: `python -m http.server 8080 -d docs`
