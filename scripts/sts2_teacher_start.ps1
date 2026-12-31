param([switch]$Start, [switch]$Fresh, [switch]$Verify, [switch]$Act1, [ValidateRange(1,100)][int]$Count=100,[switch]$LocalTest,[switch]$Compact,[switch]$Mixed)
if (($Compact -or $Mixed) -and !$LocalTest) {throw 'Compact or mixed runs require LocalTest'}
if ($Mixed) {$Compact=$true}
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot)
$data = 'data/sts2-validation'
. (Join-Path $PSScriptRoot 'sts2_paths.ps1')
$game = Get-SpireGameDirectory
$worker = "$game\mods\AlphaDefectAdvisor\worker.py"
$config=Get-Content "$env:APPDATA\SlayTheSpire2\mod_configs\AlphaDefectAdvisor.cfg" -Raw | ConvertFrom-Json
foreach($key in 'ShowWinEstimate','ShowEnemyHighlight','ShowCardHighlight','ShowOptionHighlight','AutoCombatGold','AutoCombatRelics'){
    if($config.$key -ne 'False'){throw "Unexpected Advisor config $key"}
}
if($config.EnableAnalysis -ne 'True' -or $config.IroncladModel -ne 'SpireNet'){throw 'SpireNet decisions unavailable'}
if ((Get-FileHash $worker).Hash -ne (Get-FileHash references/worker-instrumented.py).Hash) { throw 'Worker changed' }
if ((Get-Content "$game\release_info.json" -Raw | ConvertFrom-Json).commit -ne 'cc1f9462') {throw 'Game version changed'}
if ((Get-PSDrive C).Free -lt 15000000000) {throw 'Low disk space'}
foreach ($item in 'whole.arm','mouse-jobs/arm','flow-pilot/arm') {
    if (Test-Path "$data/$item") {throw "Busy $item"}
}
if (Get-Process SlayTheSpire2 -ErrorAction SilentlyContinue) {throw 'Close game before deployment'}
$drivers = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object CommandLine -Match 'sts2_mouse_teacher.py')
if ($drivers.Count) {
    if (!$Start) {throw 'Driver already running'}
    # With the game closed, let a surviving driver flush and exit before recovery.
    Set-Content "$data/teacher.stop" -Value 'resume' -Encoding ascii
    foreach ($driver in $drivers) {
        $proc = Get-Process -Id $driver.ProcessId -ErrorAction SilentlyContinue
        if ($proc -and !$proc.WaitForExit(185000)) {throw 'Previous driver still active'}
    }
    if (Get-Process SlayTheSpire2 -ErrorAction SilentlyContinue) {throw 'Game restarted during recovery'}
}
$queueArgs=@('--prepare')
if ($Act1) {$queueArgs+='--act1'} else {$queueArgs+='--full'}
if ($LocalTest) {
    if (!$Fresh -or !$Act1) {throw 'Specify -Act1 -Fresh for an isolated teacher batch'}
    if (!(Get-Process steam -ErrorAction SilentlyContinue)) {throw 'Steam not running'}
    $receipt='outputs/sts2-act1-epoch1/last-pilot-deployment.sha256'
    $installed=(Get-FileHash "$game\mods\ReplayProbe\ReplayProbe.dll").Hash
    if ($installed -ne (Get-Content $receipt -Raw).Trim()) {throw 'Unexpected installed mod'}
    $queueArgs+='--no-repair'
}
if ($Fresh) {$queueArgs+='--fresh'}
$pending=@(& .\.venv-restored\Scripts\python.exe scripts/sts2_mouse_queue.py @queueArgs)
if ($LASTEXITCODE -ne 0) {throw 'Checkpoint unavailable'}
$seeds=@($pending | Select-Object -First $Count)
if (!$Start -or !$seeds.Count) {Write-Output "Pending $($pending.Count), selected $($seeds.Count)."; return}
foreach ($item in 'teacher.arm','teacher.active') {
    if (Test-Path "$data/$item") {Move-Item "$data/$item" "$data/$item-$([datetime]::UtcNow.Ticks).bak"}
}
Write-Output "Starting $($seeds.Count) seeds"
Copy-Item mods/ReplayProbe/ReplayProbe.dll "$game\mods\ReplayProbe\ReplayProbe.dll" -Force
if ($LocalTest) {
    $expected=(Get-FileHash mods/ReplayProbe/ReplayProbe.dll).Hash
    if ((Get-FileHash "$game\mods\ReplayProbe\ReplayProbe.dll").Hash -ne $expected) {throw 'Plugin copy mismatch'}
    Set-Content -LiteralPath $receipt -Value $expected -Encoding ascii
}
if (Test-Path "$data/teacher.verify") {Move-Item "$data/teacher.verify" "$data/verify-$([datetime]::UtcNow.Ticks).txt"}
if ($Verify) {Set-Content "$data/teacher.verify" 'stop after first terminal'}
if (Test-Path "$data/teacher.act1") {Move-Item "$data/teacher.act1" "$data/act1-$([datetime]::UtcNow.Ticks).txt"}
if ($Act1) {Set-Content "$data/teacher.act1" 'stop each seed on floor 18'}
$seeds | Set-Content "$data/teacher.arm" -Encoding ascii
if (Test-Path "$data/teacher.stop") {Move-Item "$data/teacher.stop" "$data/pause-$([datetime]::UtcNow.Ticks).txt"}
foreach ($ext in 'log','err') {
    if (Test-Path "$data/mousepilot.$ext") {Move-Item "$data/mousepilot.$ext" "$data/mousepilot-$([datetime]::UtcNow.Ticks).$ext"}
}
if ($LocalTest) {
    $envGame=@{SteamAppId='2868840';STS2_LOCAL_TEACHER='1';STS2_COMPACT=[string][int]$Compact.IsPresent;STS2_MIXED=[string][int]$Mixed.IsPresent}
    Start-Process -WindowStyle Hidden -FilePath "$game\SlayTheSpire2.exe" -WorkingDirectory $game -Environment $envGame -PassThru | Select-Object Id
} else {
    Start-Process -WindowStyle Hidden -FilePath 'steam://rungameid/2868840'
}
Start-Process -WindowStyle Hidden -FilePath (Resolve-Path .venv-restored/Scripts/python.exe).Path -ArgumentList '-u','scripts/sts2_mouse_teacher.py' -WorkingDirectory (Get-Location).Path -RedirectStandardOutput 'data/sts2-validation/mousepilot.log' -RedirectStandardError 'data/sts2-validation/mousepilot.err' -PassThru | Select-Object Id
