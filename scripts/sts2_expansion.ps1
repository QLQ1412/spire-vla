param([Parameter(Mandatory)][int]$CurrentGame,[Parameter(Mandatory)][string]$CurrentPlan,[switch]$CheckOnly)
$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot)
$root='data/sts2-validation'
$out='outputs/sts2-unified/expansion'
$python=(Resolve-Path .venv-restored/Scripts/python.exe).Path
. (Join-Path $PSScriptRoot 'sts2_paths.ps1')
$gamePath = Join-Path (Get-SpireGameDirectory) 'SlayTheSpire2.exe'
$plan=Get-Item -LiteralPath "$root/$CurrentPlan"
if ($plan.Name -notmatch '^plan-\d+\.txt$') {throw 'Unexpected plan'}
$hash=(Get-FileHash mods/ReplayProbe/ReplayProbe.dll).Hash
function Assert-CollectorReady {
    if ((Test-Path "$root/teacher.stop") -or (Test-Path "$out/pause") -or (Test-Path "$root/flow-pilot/stop")) {throw 'Paused'}
    if ((Get-PSDrive C).Free -lt 16000000000) {throw 'Disk reserve'}
    if ((Get-FileHash mods/ReplayProbe/ReplayProbe.dll).Hash -ne $hash) {throw 'Mod changed'}
}
function Wait-CollectorBatch($game,$planFile) {
    $ids=@(Get-Content $planFile.FullName)
    if ($game.Path -ne $gamePath -or [math]::Abs(($planFile.CreationTime-$game.StartTime).TotalSeconds) -gt 180) {throw 'Unrecognized game process'}
    Write-Output "Monitoring $($game.Id), $($ids.Count) seeds"
    if ($CheckOnly) {return}
    while (!$game.WaitForExit(30000)) {
        Assert-CollectorReady
        $flag="$root/teacher.active"
        if ((Test-Path $flag) -and ((Get-Date)-(Get-Item $flag).LastWriteTime).TotalMinutes -gt 4) {throw 'Stale game heartbeat'}
    }
    Assert-CollectorReady
    if (Test-Path "$root/teacher.active") {throw 'Unclean session'}
    $ended=@(Get-ChildItem "$root/teacher-6*/started" | Where-Object {$ids -contains (Get-Content -LiteralPath $_.FullName -Raw).Trim()} | ForEach-Object {
        Get-Content -LiteralPath (Join-Path $_.DirectoryName 'ended') -Raw
    })
    if ($ended.Count -ne $ids.Count -or @($ended | Where-Object {$_ -notin 'stalled','act1_complete','gameover','death','limit'}).Count) {throw 'Batch incomplete or stopped'}
    & $python scripts/sts2_cohort.py
    if ($LASTEXITCODE -ne 0) {throw 'Audit failed'}
    $deadline=(Get-Date).AddMinutes(4)
    while (@(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object CommandLine -Match 'sts2_mouse_teacher.py').Count) {
        if ((Get-Date) -gt $deadline) {throw 'Driver still active'}
        Start-Sleep -Seconds 5
    }
}
Assert-CollectorReady
Wait-CollectorBatch (Get-Process -Id $CurrentGame) $plan
if ($CheckOnly) {return}
foreach ($count in @(1,9,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10,10)) {
    Assert-CollectorReady
    $summary=Get-Content "$out/report.json" -Raw|ConvertFrom-Json
    if ($summary.ready -ge 38332 -and @($summary.seeds.psobject.Properties).Count -ge 142) {break}
    $used=(Get-ChildItem $root -File -Recurse |Measure-Object Length -Sum).Sum
    if ($used -gt 48500000000) {throw 'Storage guard'}
    if (Get-Process SlayTheSpire2 -ErrorAction SilentlyContinue) {throw 'Game already open'}
    $prior=$plan.Name
    & ./scripts/sts2_teacher_start.ps1 -Start -Fresh -Act1 -LocalTest -Mixed -Count $count
    $until=(Get-Date).AddMinutes(3)
    do {
        Start-Sleep -Seconds 5
        $plan=Get-ChildItem "$root/plan-*.txt"|Sort-Object Name|Select-Object -Last 1
    } while ($plan.Name -eq $prior -and (Get-Date) -lt $until)
    if ($plan.Name -eq $prior) {throw 'Plan unclaimed'}
    Wait-CollectorBatch (Get-Process SlayTheSpire2) $plan
    $summary=Get-Content "$out/report.json" -Raw|ConvertFrom-Json
    $recent=@(Get-Content $plan.FullName | ForEach-Object {$summary.seeds.$_})
    if (($recent|Measure-Object accepted -Sum).Sum -lt 10*$recent.Count -or
        ($recent|Measure-Object after_student -Sum).Sum -lt 1) {throw 'Insufficient verified corrections'}
}
