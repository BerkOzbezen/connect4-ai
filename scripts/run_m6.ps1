# M6 deneylerini UCUZDAN PAHALIYA sirayla calistirir. az_run2_long egitimi
# BITTIKTEN SONRA calistirilmali (checkpoint'leri otomatik bulur).
#
# Kullanim (proje kokunden):
#   .\scripts\run_m6.ps1
#
# Her adimin konsol ciktisi runs\m6\<deney>.txt'ye yazilir; basla/bitis
# saatleri ve suresi de bu dosyaya ve ekrana loglanir. Bir adim hata
# verirse diger adimlara devam edilir; sonunda hangi adimlarin basarisiz
# oldugu ozetlenir. Tahmini sureler scripts/exp_timing_estimate.py ile
# olculmustur (bkz. runs/m6/timing_estimate.csv) -- GPU egitimle paylasimli
# oldugunda bu tahminler kotumserdir.

$ErrorActionPreference = "Stop"
$python = ".\.venv\Scripts\python.exe"
$outDir = "runs\m6"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$failed = @()

function Run-Experiment($name, $scriptArgs) {
    $start = Get-Date
    Write-Host "`n=== $name (basladi: $start) ===" -ForegroundColor Cyan
    $logPath = Join-Path $outDir "$name.txt"
    try {
        & $python @scriptArgs 2>&1 | Tee-Object -FilePath $logPath
        if ($LASTEXITCODE -ne 0) { throw "exit code $LASTEXITCODE" }
        $ok = $true
    } catch {
        Write-Host "HATA ($name): $_" -ForegroundColor Red
        Add-Content -Path $logPath -Value "`nHATA: $_"
        $ok = $false
    }
    $end = Get-Date
    $dur = $end - $start
    $summary = "$name : bitti $end, sure $($dur.ToString('hh\:mm\:ss'))"
    Write-Host $summary -ForegroundColor $(if ($ok) { "Green" } else { "Red" })
    Add-Content -Path $logPath -Value "`n$summary"
    if (-not $ok) { $script:failed += $name }
}

# ~12 dk: td_linear_run1 (8 checkpoint) + td_cnn_run1 OMR serisi,
# ogrenilen lineer agirliklar vs minimax'in elle verilmis agirliklari.
Run-Experiment "exp_td_linear_diag" @("scripts\exp_td_linear_diag.py")

# ~21 dk: tehdit/parite (odd/even threat) analizi, final kumede
# agent x grup OMR-weak (nontrivial).
Run-Experiment "exp_threats" @("scripts\exp_threats.py")

# ~14 dk toplam: 4 ajan icin hata analizi (asama x hata turu, n_legal/
# n_best bucket'lari, 8 ornekli markdown rapor, vs-solver ilk-hata-hamlesi).
Run-Experiment "exp_errors_td_cnn" @("scripts\exp_errors.py", "--agent", "td_cnn")
Run-Experiment "exp_errors_td_linear" @("scripts\exp_errors.py", "--agent", "td_linear")
Run-Experiment "exp_errors_az" @("scripts\exp_errors.py", "--agent", "az")
Run-Experiment "exp_errors_minimax6" @("scripts\exp_errors.py", "--agent", "minimax6")

# ~1.9 saat: TD-CNN+alpha-beta (depth 1-4, batched leaf eval) + AZ+MCTS
# (sims 0/25/50/100/200/400) + minimax (depth 2/4/6) arama olcekleme.
Run-Experiment "exp_search_scaling" @("scripts\exp_search_scaling.py")

# ~2.3 saat (olcum anindaki tahmin; --resume varsayilan acik, kesilirse
# yeniden calistirilabilir): 11-12 katilimci round-robin + vs-solver +
# 1000 tekrarli bootstrap Elo CI + az_run1_long (hatali) vaka calismasi.
Run-Experiment "exp_final_tournament" @("scripts\exp_final_tournament.py")

Write-Host "`n=== M6 OZET ===" -ForegroundColor Cyan
if ($failed.Count -eq 0) {
    Write-Host "Tum deneyler basarili. Ciktilar: $outDir" -ForegroundColor Green
} else {
    Write-Host "Basarisiz adimlar: $($failed -join ', ')" -ForegroundColor Red
    Write-Host "Diger adimlar tamamlandi. Ciktilar: $outDir (hata loglari ilgili .txt dosyasinda)" -ForegroundColor Yellow
}
