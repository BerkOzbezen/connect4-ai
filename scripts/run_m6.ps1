# M6 deneylerini sirayla calistirir. az_run2_long egitimi BITTIKTEN SONRA
# calistirilmali (bu script checkpoint'leri otomatik bulur, en son/en
# buyuk numarali checkpoint'i kullanir).
#
# Kullanim (proje kokunden):
#   .\scripts\run_m6.ps1
#
# Her deneyin konsol ciktisi ayni zamanda runs\m6\<deney>.txt'ye yazilir.
# Tahmini sureler scriptlerin kendi docstring'lerinden alinmistir.

$ErrorActionPreference = "Stop"
$python = ".\.venv\Scripts\python.exe"
$outDir = "runs\m6"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

function Run-Experiment($name, $args) {
    Write-Host "`n=== $name ===" -ForegroundColor Cyan
    $logPath = Join-Path $outDir "$name.txt"
    & $python @args 2>&1 | Tee-Object -FilePath $logPath
    Write-Host "log: $logPath"
}

# ~10-15 dk: TD-CNN+alpha-beta (depth 1-4, batched leaf eval) + AZ+MCTS
# (sims 0/25/50/100/200/400) + minimax (depth 2/4/6) arama olcekleme.
Run-Experiment "exp_search_scaling" @("scripts\exp_search_scaling.py")

# ~3-5 dk: td_linear_run1 (8 checkpoint) + td_cnn_run1 OMR serisi,
# ogrenilen lineer agirliklar vs minimax'in elle verilmis agirliklari.
Run-Experiment "exp_td_linear_diag" @("scripts\exp_td_linear_diag.py")

# ~10-15 dk: tehdit/parite (odd/even threat) analizi, final kumede
# agent x grup OMR-weak (nontrivial).
Run-Experiment "exp_threats" @("scripts\exp_threats.py")

# ~3-10 dk x N agent: hata analizi (asama x hata turu, n_legal/n_best
# bucket'lari, 8 ornekli markdown rapor, vs-solver ilk-hata-hamlesi).
Run-Experiment "exp_errors_td_cnn" @("scripts\exp_errors.py", "--agent", "td_cnn")
Run-Experiment "exp_errors_td_linear" @("scripts\exp_errors.py", "--agent", "td_linear")
Run-Experiment "exp_errors_az" @("scripts\exp_errors.py", "--agent", "az")
Run-Experiment "exp_errors_minimax6" @("scripts\exp_errors.py", "--agent", "minimax6")

# BIRKAC SAAT: 12 katilimci x round-robin (eslesme basina 60 oyun) +
# 1000 tekrarli bootstrap Elo CI + vs-solver (ajan basina 50 oyun) +
# az_run1_long (hatali) vaka calismasi satiri.
Run-Experiment "exp_final_tournament" @("scripts\exp_final_tournament.py")

Write-Host "`nTum M6 deneyleri tamamlandi. Ciktilar: $outDir" -ForegroundColor Green
