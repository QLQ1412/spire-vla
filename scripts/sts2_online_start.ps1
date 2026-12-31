param([Parameter(Mandatory)][ValidatePattern('^[a-f0-9]{32}$')][string]$Session)
$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot)
. (Join-Path $PSScriptRoot 'sts2_paths.ps1')
$game = Get-SpireGameDirectory
$root='data/sts2-validation'
if (Get-Process SlayTheSpire2 -ErrorAction SilentlyContinue) {throw 'Game already running'}
if (!(Get-Process steam -ErrorAction SilentlyContinue)) {throw 'Steam not running'}
if ((Get-Content "$game/release_info.json" -Raw | ConvertFrom-Json).commit -ne 'cc1f9462') {throw 'Game version changed'}
foreach($item in 'teacher.arm','teacher.active','whole.arm','whole.stop','mouse-jobs/arm','flow-pilot/arm','flow-pilot/stop','nodes/request.json','nodes/stop','first-fight.arm') {
    if(Test-Path "$root/$item"){throw "Job or stop flag $item"}
}
if (!(Test-Path "$root/online/$Session/arm") -or (Get-PSDrive C).Free -lt 20000000000) {throw 'No request or low space'}
$plugin="$game/mods/ReplayProbe/ReplayProbe.dll"
$receipt='outputs/sts2-act1-epoch1/last-pilot-deployment.sha256'
$source='mods/ReplayProbe/ReplayProbe.dll'
$expected=(Get-FileHash $source).Hash
$installed=(Get-FileHash $plugin).Hash
if ($installed -ne (Get-Content $receipt -Raw).Trim()) {throw 'Installed mod changed'}
if ($expected -ne $installed) {
    $backup="outputs/sts2-act1-epoch1/ReplayProbe-$installed.dll"
    if (!(Test-Path $backup)) {Copy-Item $plugin $backup}
    if ((Get-FileHash $backup).Hash -ne $installed) {throw 'Mod backup mismatch'}
    Copy-Item $source $plugin -Force
    if ((Get-FileHash $plugin).Hash -ne $expected) {throw 'Mod deployment failed'}
    Set-Content $receipt $expected -Encoding ascii
}
$proc=Start-Process -WindowStyle Hidden -FilePath "$game/SlayTheSpire2.exe" -WorkingDirectory $game -Environment @{SteamAppId='2868840';STS2_ONLINE_SESSION=$Session} -PassThru
Write-Output $proc.Id
