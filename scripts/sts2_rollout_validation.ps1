# Load a rebuilt ReplayProbe only after the last scheduled validation run exits.
param([Parameter(Mandatory)][ValidatePattern('^plan-[0-9]+\.txt$')][string]$Plan)
$ErrorActionPreference='Stop'
Set-Location (Split-Path $PSScriptRoot)
$root='data/sts2-validation'
$process=Get-Process SlayTheSpire2
$seed=Get-Content "$root/$Plan" -Tail 1
$after=$Plan.Substring(5).Split('.')[0]
$limit=(Get-Date).AddHours(5)
while ((Get-Date) -lt $limit) {
    if ($process.HasExited -or (Test-Path "$root/teacher.stop") -or (Test-Path "$root/teacher.arm")) {return}
    $latest=(Get-ChildItem "$root/plan-*.txt" | Sort-Object Name -Descending | Select-Object -First 1).Name
    if ($latest -ne $Plan) {return}
    $d=Get-ChildItem "$root/teacher-6*" -Directory | Sort-Object Name -Descending | Select-Object -First 1
    if ($d.Name -gt "teacher-$after" -and (Test-Path "$d/ended") -and (Get-Content "$d/started") -eq $seed) {
        if ((Get-Content "$d/ended") -notin 'death','gameover','stalled','limit') {return}
        Start-Sleep -Seconds 12
        if ($process.HasExited -or (Test-Path "$root/teacher.stop") -or (Test-Path "$root/teacher.active") -or (Test-Path "$root/teacher.arm")) {return}
        $line=Select-String -Path "$env:APPDATA\SlayTheSpire2\logs\godot.log" -Pattern 'Time to main menu|Player vote changed|playing card|Creating NCombatRoom|Preloading .Act=|New run|Loading run' | Select-Object -Last 1 -ExpandProperty Line
        if ($line -notmatch 'Time to main menu') {throw 'Game not at main menu'}
        if (!$process.CloseMainWindow() -or !$process.WaitForExit(20000)){throw 'Still open'}
        Start-Sleep -Seconds 4
        if (!(Test-Path "$root/teacher.stop")) { & "$PSScriptRoot/sts2_teacher_start.ps1" -Start -Fresh -Count 1 }
        return
    }
    Start-Sleep -Seconds 5
}
