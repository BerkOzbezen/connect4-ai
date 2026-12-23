"""Assemble the server-free site in docs/ (GitHub Pages): demo/static + browser engine.

    python web_engine/build_site.py            # front-end files only
    sh web_engine/build.sh                     # rebuild the .wasm files
    python web_engine/export_weights.py        # re-export the networks
"""
import ast, gzip, json, shutil
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; OUT = ROOT / "docs"
for d in ("css", "js", "vendor"): shutil.copytree(ROOT / "demo/static" / d, OUT / d, dirs_exist_ok=True)
for f in ("rules.js", "engine.js", "worker.js"): shutil.copy(HERE / "static" / f, OUT / "js" / f)
tree = ast.parse((ROOT / "demo/agents_registry.py").read_text(encoding="utf-8"))
cat = next(n.value for n in tree.body if isinstance(n, ast.AnnAssign) and n.target.id == "_CATALOGUE")
agents = [{"id": k.value, **{kk.value: vv.value for kk, vv in zip(v.keys, v.values) if isinstance(vv, ast.Constant)}} for k, v in zip(cat.keys, cat.values)]
api = (HERE / "static/api.js").read_text(encoding="utf-8").replace("__AGENTS__", json.dumps(agents, ensure_ascii=False, indent=2))
(OUT / "js/api.js").write_text(api, encoding="utf-8", newline="\n")
html = (ROOT / "demo/static/index.html").read_text(encoding="utf-8")
def sub(a, b):
    global html
    assert html.count(a) == 1, a
    html = html.replace(a, b)
sub('<meta charset="utf-8" />', '<meta charset="utf-8" />\n  <meta name="viewport" content="width=device-width, initial-scale=1" />')
sub('/> Solver ipucu</label>', '/> Solver ipucu <small>(ilk açılışta 26 MB indirir)</small></label>')
sub('<button id="about-close-btn"', '''<p class="about-note">
        Bu sürüm tamamen tarayıcınızda çalışır, sunucu yoktur ve oyun kaydı tutulmaz. Solver ipucu,
        Pascal Pons'un <a href="https://github.com/PascalPons/connect4">connect4</a> çözücüsünü
        kullanır (AGPL v3). Kaynak kod:
        <a href="https://github.com/BerkOzbezen/connect4-ai">github.com/BerkOzbezen/connect4-ai</a>
      </p>
      <button id="about-close-btn"''')
sub('css/ui.css" />', 'css/ui.css" />\n  <link rel="stylesheet" href="css/web.css" />')
(OUT / "index.html").write_text(html, encoding="utf-8", newline="\n")
shutil.copy(HERE / "static/web.css", OUT / "css/web.css")
(OUT / ".nojekyll").write_text("")
book = ROOT / "third_party/bin/7x6.book"
if book.exists() and not (OUT / "engine/book-1.bin").exists():
    data = gzip.compress(book.read_bytes(), 9, mtime=0); half = len(data) // 2 + 1  # two parts: some hosts cap files at 25 MB
    (OUT / "engine").mkdir(exist_ok=True)
    (OUT / "engine/book-1.bin").write_bytes(data[:half]); (OUT / "engine/book-2.bin").write_bytes(data[half:])
