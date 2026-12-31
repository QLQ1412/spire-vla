param([string]$Snapshot,[string]$Plan,[ValidatePattern('^[a-f0-9]{32}$')][string]$Session)
$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot)
. (Join-Path $PSScriptRoot 'sts2_paths.ps1')
$game = Get-SpireGameDirectory
$root='data/sts2-validation'
$running=@(Get-Process SlayTheSpire2 -ErrorAction SilentlyContinue)
if ($running.Count) {
    if (!$Session -or $running.Count -ne 1 -or !(Test-Path "$root/nodes/$Session.active") -or
        $running[0].Id -ne [int](Get-Content "$root/nodes/$Session.active" -Raw) -or
        $running[0].Path -ne "$game\SlayTheSpire2.exe") {throw 'Game already running'}
}
if (!(Get-Process steam -ErrorAction SilentlyContinue)) {throw 'Steam not running'}
if ((Get-Content "$game/release_info.json" -Raw|ConvertFrom-Json).commit -ne 'cc1f9462') {throw 'Game version changed'}
foreach($item in 'teacher.arm','teacher.active','whole.arm','whole.stop','mouse-jobs/arm','flow-pilot/arm','flow-pilot/stop','nodes/request.json','nodes/stop','first-fight.arm') {
    if(Test-Path "$root/$item"){throw "Job or stop flag $item"}
}
if ((Get-PSDrive C).Free -lt 15000000000) {throw 'Low disk space'}
$plugin="$game/mods/ReplayProbe/ReplayProbe.dll"
$receipt='outputs/sts2-act1-epoch1/last-pilot-deployment.sha256'
$source='mods/ReplayProbe/ReplayProbe.dll'
$expected=(Get-FileHash $source).Hash
$installed=(Get-FileHash $plugin).Hash
if ($installed -ne (Get-Content $receipt -Raw).Trim()) {throw 'Installed mod changed'}
if ($expected -ne $installed) {
    if ($running.Count) {throw 'Cannot update running game'}
    $backup="outputs/sts2-act1-epoch1/ReplayProbe-$installed.dll"
    if (!(Test-Path $backup)) {Copy-Item $plugin $backup}
    if ((Get-FileHash $backup).Hash -ne $installed) {throw 'Mod backup mismatch'}
    Copy-Item $source $plugin -Force
    if ((Get-FileHash $plugin).Hash -ne $expected) {throw 'Mod deployment failed'}
    Set-Content $receipt $expected -Encoding ascii
}
$params=@()
if ($Snapshot) {$params+='--snapshot';$params+=$Snapshot}
if ($Plan) {$params+='--plan';$params+=$Plan}
$python='.venv-restored/Scripts/python.exe'
& $python scripts/sts2_nodes.py @params
if ($LASTEXITCODE -ne 0) {throw 'Bad plan'}
$before=@(Get-ChildItem "$root/nodes/run-*" -Directory|ForEach-Object Name)
if ($running.Count) {$proc=$running[0]} else {
    $proc=Start-Process -WindowStyle Hidden -FilePath "$game/SlayTheSpire2.exe" -WorkingDirectory $game -Environment @{SteamAppId='2868840';STS2_NODE_TEST='1';STS2_NODE_SESSION=[string]$Session} -PassThru
}
Write-Output "Node runner $($proc.Id)"
$deadline=(Get-Date).AddSeconds(150)
while (!$proc.WaitForExit(2000)) {
    if ($Session -and !(Test-Path "$root/nodes/request.json")) {
        $next=@(Get-ChildItem "$root/nodes/run-*" -Directory|Where-Object Name -NotIn $before)
        if ($next.Count -eq 1 -and (Test-Path "$($next[0].FullName)/done")) {break}
    }
    if ((Get-Date) -gt $deadline -and (Test-Path "$root/nodes/request.json")) {throw 'Game did not claim the node request'}
}
$batch=@(Get-ChildItem "$root/nodes/run-*" -Directory | Where-Object Name -NotIn $before)
if ($batch.Count -ne 1) {throw 'Missing or ambiguous batch'}
& $python scripts/sts2_nodes.py --verify $batch[0].FullName
if ($LASTEXITCODE -ne 0) {throw 'Node verification failed'}
