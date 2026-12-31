param([ValidateSet('spatial','prior','qwen','grounded','ui','stable','focus','tempo','camp','trail','rescue','draw','shared','context','supervised','auxiliary','night','night_fit','night_memory','night_blend','night_items','night_pure','night_aligned','night_reward','night_loop')][string]$Model='spatial',[switch]$Extended,[string[]]$Seeds,[switch]$LocalTest,[string]$Weights)
$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot)
. (Join-Path $PSScriptRoot 'sts2_paths.ps1')
$game = Get-SpireGameDirectory
$plugin=Join-Path $game 'mods\ReplayProbe\ReplayProbe.dll'
$backup='outputs/sts2-act1-epoch1/ReplayProbe-before-frame-check.dll'
if (Get-Process SlayTheSpire2 -ErrorAction SilentlyContinue) {throw 'Game already running'}
if (-not (Get-Process steam -ErrorAction SilentlyContinue)) {throw 'Steam not running'}
if ((Get-Content "$game\release_info.json" -Raw | ConvertFrom-Json).commit -ne 'cc1f9462') {throw 'Game version changed'}
foreach ($flag in 'teacher.arm','teacher.active','whole.arm','mouse-jobs/arm','flow-pilot/arm','flow-pilot/stop') {
    if (Test-Path "data/sts2-validation/$flag") {throw "Active job or stop flag $flag"}
}
if ((Get-PSDrive C).Free -lt 15000000000) {throw 'Low disk space'}
$source='mods/ReplayProbe/ReplayProbe.dll'
$receipt='outputs/sts2-act1-epoch1/last-pilot-deployment.sha256'
$expected=(Get-FileHash $source).Hash
$allowed=@(
    'D0601ADE3FE87A9824E1A579924016C5CCB24B6F12015F0E6742629375332AAA'
    '050ACF62DBC28694F86C1F12CE48C6EA43D0E29FEA17E4B04FF92F86E017C062'
    (Get-FileHash $backup).Hash
    $expected
)
if (Test-Path -LiteralPath $receipt) {
    $allowed+=(Get-Content -LiteralPath $receipt -Raw).Trim()
}
$installed=(Get-FileHash $plugin).Hash
if ($installed -notin $allowed) {
    throw 'Installed plugin changed'
}
if ($installed -ne $expected) {
    Copy-Item -LiteralPath $source -Destination $plugin -Force
    if ((Get-FileHash $plugin).Hash -ne $expected) {throw 'Plugin copy mismatch'}
}
Set-Content -LiteralPath $receipt -Value $expected -Encoding ascii
$runArgs=@('--model',$Model)
if ($Extended) {$runArgs+='--extended'}
if ($LocalTest) {$runArgs+='--local-test'}
if ($Seeds) {$runArgs+='--seeds';$runArgs+=$Seeds}
if ($Weights) {$runArgs+='--weights';$runArgs+=$Weights}
& .\.venv-restored\Scripts\python.exe -u scripts/sts2_flow_pilot.py @runArgs
if ($LASTEXITCODE -ne 0) {throw 'Pilot failed'}
