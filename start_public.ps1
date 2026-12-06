# Connect Four demo launcher: starts the server and a public tunnel, opens the browser,
# copies the shareable link to the clipboard. Closing (Enter) stops everything.
# Started from the desktop shortcut "Connect Four Demo".

$ErrorActionPreference = "Stop"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}
$Host.UI.RawUI.WindowTitle = "Connect Four Demo"

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot
$LogDir = Join-Path $RepoRoot "demo\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$PidFile = Join-Path $LogDir "share_pids.txt"
$Port = 8000
$LocalUrl = "http://127.0.0.1:$Port"
$script:Pids = @()

function Write-Step([string]$Msg) { Write-Host "  > $Msg" -ForegroundColor Cyan }
function Write-Warn([string]$Msg) { Write-Host "  ! $Msg" -ForegroundColor DarkYellow }

function Save-Pids { Set-Content -Path $PidFile -Value ($script:Pids -join "`r`n") -Encoding ASCII }

function Stop-Started {
    foreach ($id in $script:Pids) { Stop-Process -Id $id -Force -ErrorAction SilentlyContinue }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
}

function Stop-Previous {
    # Processes left over from a run whose window was closed with X.
    if (-not (Test-Path $PidFile)) { return }
    foreach ($line in Get-Content $PidFile) {
        $id = 0
        if ([int]::TryParse($line.Trim(), [ref]$id)) {
            $p = Get-Process -Id $id -ErrorAction SilentlyContinue
            if ($p -and $p.ProcessName -match '^(python|cloudflared|ngrok)$') {
                Stop-Process -Id $id -Force -ErrorAction SilentlyContinue
            }
        }
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 500
}

function Fail([string]$Msg) {
    Write-Host ""
    Write-Host "  HATA: $Msg" -ForegroundColor Red
    Stop-Started
    Read-Host "  Kapatmak için Enter'a bas" | Out-Null
    exit 1
}

function Test-Server {
    try {
        $r = Invoke-WebRequest -Uri "$LocalUrl/api/agents" -UseBasicParsing -TimeoutSec 2
        return ($r.StatusCode -eq 200)
    } catch { return $false }
}

function Find-Exe([string]$Name, [string[]]$Extra) {
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    foreach ($p in $Extra) { if ($p -and (Test-Path $p)) { return $p } }
    return $null
}

function Ensure-Shortcut {
    # Keeps the desktop shortcut (with the Connect Four icon) in place.
    try {
        $desktop = [Environment]::GetFolderPath("Desktop")
        $lnkPath = Join-Path $desktop "Connect Four Demo.lnk"
        if (Test-Path $lnkPath) { return }
        $ws = New-Object -ComObject WScript.Shell
        $lnk = $ws.CreateShortcut($lnkPath)
        $lnk.TargetPath = Join-Path $env:WINDIR "System32\WindowsPowerShell\v1.0\powershell.exe"
        $lnk.Arguments = "-NoProfile -ExecutionPolicy Bypass -File `"$RepoRoot\start_public.ps1`""
        $lnk.WorkingDirectory = $RepoRoot
        $lnk.IconLocation = "$RepoRoot\assets\connect4.ico,0"
        $lnk.Description = "Connect Four demo sunucusunu ve paylaşım linkini açar"
        $lnk.Save()
    } catch { Write-Warn "Masaüstü kısayolu oluşturulamadı: $($_.Exception.Message)" }
}

Write-Host ""
Write-Host "  CONNECT FOUR DEMO" -ForegroundColor Yellow
Write-Host ""
Ensure-Shortcut
Stop-Previous
Remove-Item (Join-Path $LogDir "public_url.txt") -Force -ErrorAction SilentlyContinue

# 1) Server
if (Test-Server) {
    Write-Step "Sunucu zaten açık, o kullanılıyor."
} else {
    $py = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path $py)) { Fail ".venv bulunamadı: $py" }
    Write-Step "Sunucu başlatılıyor..."
    $srv = Start-Process -FilePath $py `
        -ArgumentList "-m", "uvicorn", "demo.server:app", "--host", "127.0.0.1", "--port", "$Port" `
        -WorkingDirectory $RepoRoot -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $LogDir "server_out.log") `
        -RedirectStandardError (Join-Path $LogDir "server_err.log")
    $script:Pids += $srv.Id
    Save-Pids
    $ok = $false
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep -Milliseconds 500
        if (Test-Server) { $ok = $true; break }
        if ($srv.HasExited) { break }
    }
    if (-not $ok) { Fail "Sunucu açılmadı. Ayrıntı: demo\logs\server_err.log" }
    Write-Step "Sunucu hazır."
}

# 2) Public tunnel: ngrok (fixed link) if installed and set up, otherwise cloudflared (new link each run)
$PublicUrl = $null
$Mode = $null

$ngrok = Find-Exe "ngrok" @("$env:LOCALAPPDATA\Microsoft\WinGet\Links\ngrok.exe")
if ($ngrok) {
    Write-Step "ngrok tüneli açılıyor (sabit link)..."
    $ng = Start-Process -FilePath $ngrok -ArgumentList "http", "$Port", "--log", "stdout" `
        -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $LogDir "ngrok_out.log") `
        -RedirectStandardError (Join-Path $LogDir "ngrok_err.log")
    $script:Pids += $ng.Id
    Save-Pids
    for ($i = 0; $i -lt 30; $i++) {
        Start-Sleep -Milliseconds 500
        try {
            $t = Invoke-RestMethod -Uri "http://127.0.0.1:4040/api/tunnels" -TimeoutSec 2
            $u = $t.tunnels | Where-Object { $_.public_url -like "https://*" } | Select-Object -First 1
            if ($u) { $PublicUrl = $u.public_url; $Mode = "ngrok"; break }
        } catch {}
        if ($ng.HasExited) { break }
    }
    if (-not $PublicUrl) {
        Write-Warn "ngrok çalışmadı (authtoken eklenmemiş olabilir). Cloudflare deneniyor."
        Stop-Process -Id $ng.Id -Force -ErrorAction SilentlyContinue
    }
}

if (-not $PublicUrl) {
    $cf = Find-Exe "cloudflared" @(
        "${env:ProgramFiles(x86)}\cloudflared\cloudflared.exe",
        "$env:ProgramFiles\cloudflared\cloudflared.exe",
        "$env:LOCALAPPDATA\Microsoft\WinGet\Links\cloudflared.exe")
    if (-not $cf) {
        Write-Warn "cloudflared bulunamadı; oyun sadece bu bilgisayarda açılacak."
        Write-Warn "Kurmak için: winget install --id Cloudflare.cloudflared"
    } else {
        $cfLog = Join-Path $LogDir "cloudflared.log"
        for ($attempt = 1; ($attempt -le 3) -and (-not $PublicUrl); $attempt++) {
            Write-Step "Cloudflare tüneli açılıyor (deneme $attempt/3)..."
            Remove-Item $cfLog -Force -ErrorAction SilentlyContinue
            $cfp = Start-Process -FilePath $cf -ArgumentList "tunnel", "--url", $LocalUrl `
                -WindowStyle Hidden -PassThru `
                -RedirectStandardOutput (Join-Path $LogDir "cloudflared_out.log") `
                -RedirectStandardError $cfLog
            $script:Pids += $cfp.Id
            Save-Pids
            for ($i = 0; $i -lt 60; $i++) {
                Start-Sleep -Milliseconds 500
                try {
                    # The tunnel's own address; api.trycloudflare.com (in error lines) is not it.
                    $m = Select-String -Path $cfLog -Pattern 'https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com' -ErrorAction Stop |
                        Select-Object -First 1
                    if ($m) { $PublicUrl = $m.Matches[0].Value; $Mode = "cloudflare"; break }
                } catch {}
                if ($cfp.HasExited) { break }
            }
            if (-not $PublicUrl) {
                Stop-Process -Id $cfp.Id -Force -ErrorAction SilentlyContinue
                if ($attempt -lt 3) { Start-Sleep -Seconds 3 }
            }
        }
        if (-not $PublicUrl) {
            Write-Warn "Tünel açılamadı: Cloudflare'e bağlantı kurulamadı (internet/ağ engeli olabilir)."
            Write-Warn "Ayrıntı: demo\logs\cloudflared.log"
        }
    }
}

# 3) Browser, clipboard, info
Start-Process $LocalUrl
if ($PublicUrl) {
    try { Set-Clipboard -Value $PublicUrl } catch {}
    Set-Content -Path (Join-Path $LogDir "public_url.txt") -Value $PublicUrl -Encoding UTF8
}

Write-Host ""
Write-Host "  ==========================================================" -ForegroundColor DarkGray
Write-Host "  Bu bilgisayarda : $LocalUrl"
if ($PublicUrl) {
    Write-Host "  Paylaşım linki  : " -NoNewline
    Write-Host $PublicUrl -ForegroundColor Green
    Write-Host "  (Link panoya kopyalandı, Ctrl+V ile yapıştırabilirsin.)" -ForegroundColor DarkGray
    if ($Mode -eq "cloudflare") {
        Write-Host "  Not: Cloudflare linki her açılışta değişir; ilk 10-20 sn açılmayabilir." -ForegroundColor DarkGray
    } else {
        Write-Host "  Not: ngrok linki sabit; arkadaşların ilk girişte bir uyarı sayfası görür, 'Visit Site' desinler." -ForegroundColor DarkGray
    }
} else {
    Write-Host "  Paylaşım linki  : yok (sadece bu bilgisayar)" -ForegroundColor DarkYellow
}
Write-Host "  ==========================================================" -ForegroundColor DarkGray
Write-Host ""
Write-Host "  Bu pencere açık kaldıkça oyun açık kalır ve bilgisayar uykuya geçmez." -ForegroundColor DarkGray
Write-Host "  (Kapağı kapatırsan yine uyuyabilir.)" -ForegroundColor DarkGray
Write-Host ""

# Keep the PC awake while the window is open.
try {
    Add-Type -Namespace C4Demo -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
    [C4Demo.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null
} catch {}

try {
    Read-Host "  Kapatmak için Enter'a bas" | Out-Null
} finally {
    Write-Step "Kapatılıyor..."
    Stop-Started
    try { [C4Demo.Power]::SetThreadExecutionState([uint32]2147483648) | Out-Null } catch {}
}
