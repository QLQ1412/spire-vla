param([ValidateSet('status','pause','resume')][string]$Action='status')
$ErrorActionPreference='Stop'
$base=Split-Path $PSScriptRoot
$root=Join-Path $base 'outputs/sts2-selfplay/continuous-v1'
$journal=Join-Path $root 'journal.json'
$pause=Join-Path $root 'pause'
if ((Test-Path -LiteralPath $pause) -and (Get-Content $pause -Raw) -eq 'online-node-grpo') {
    & (Join-Path $PSScriptRoot 'sts2_online.ps1') -Action $Action
    return
}
$state=if(Test-Path -LiteralPath $journal){Get-Content -LiteralPath $journal -Raw -Encoding utf8 | ConvertFrom-Json}
$proc=if($state){Get-Process -Id $state.pid -ErrorAction SilentlyContinue}
$labFile=Join-Path $base 'outputs/sts2-selfplay/lab-v1/journal.json'
$hybridFile=Join-Path $base 'outputs/sts2-selfplay/hybrid-v1/journal.json'
if(Test-Path -LiteralPath $hybridFile){$labFile=$hybridFile}
$lab=if(Test-Path -LiteralPath $labFile){Get-Content -LiteralPath $labFile -Raw -Encoding utf8 | ConvertFrom-Json}
if($lab -and $lab.phase -eq 'play' -and $state.paused -and -not $lab.error){
    $lab | Add-Member -NotePropertyName counter -NotePropertyValue @($lab.games).Count
    $lab | Add-Member -NotePropertyName totals -NotePropertyValue $state.totals
    $state=$lab
    $proc=Get-Process -Id $state.pid -ErrorAction SilentlyContinue
    Write-Output "Lab comparison  model=$($state.trial)  completed=$($state.counter)  normal training queued"
}
if($Action -eq 'pause'){
    New-Item -ItemType File -Path $pause -Force | Out-Null
    Write-Output 'Paused at next stage boundary. Current game or fit may continue.'
    return
}
if($Action -eq 'resume'){
    if(Test-Path -LiteralPath $pause){Remove-Item -LiteralPath $pause}
    if($proc){Write-Output 'Driver is present. No additional instance started.';return}
    Start-Process -WindowStyle Hidden -FilePath (Join-Path $base '.venv-restored/Scripts/python.exe') -ArgumentList '-u','scripts/sts2_continual.py' -WorkingDirectory $base -RedirectStandardOutput (Join-Path $root 'driver.log') -RedirectStandardError (Join-Path $root 'driver.err') -PassThru | Select-Object Id
    return
}
if(-not $state){Write-Output 'No journal';return}
[pscustomobject]@{Running=[bool]$proc; PauseRequested=(Test-Path -LiteralPath $pause); Stage=$state.phase; Seed=$state.seed; Trial=[bool]$state.trial; Completed=$state.counter; Error=$state.error; Checkpoint=$state.checkpoint}
foreach($entry in $state.totals.PSObject.Properties){
    $v=$entry.Value
    Write-Output "$($entry.Name)  games=$($v.played)  wins=$($v.won)  best_floor=$($v.best)  promotions=$($v.promoted)"
}
if($state.active){
    $pilot=Join-Path $base 'data/sts2-validation/flow-pilot'
    foreach($d in Get-ChildItem -LiteralPath $pilot -Directory -Filter 'batch-*'){
        if($d.Name -in $state.active.before){continue}
        $settings=Join-Path $d.FullName 'settings.json'
        if(-not (Test-Path -LiteralPath $settings)){continue}
        $cfg=Get-Content -LiteralPath $settings -Raw | ConvertFrom-Json
        if($cfg.run_token -ne $state.token){continue}
        $dir=Join-Path $d.FullName $state.seed
        if(-not (Test-Path -LiteralPath $dir)){continue}
        $last=Get-ChildItem -LiteralPath $dir -Filter '*.state' | Sort-Object Name -Descending | Select-Object -First 1
        $n=@(Get-ChildItem -LiteralPath $dir -Filter '*.ack').Count
        if($last){
            $line=(Get-Content -LiteralPath $last.FullName -First 1) -split ' '
            Write-Output "$($d.Name)  floor=$($line[1])  room=$($line[2])  hp=$($line[3])  gold=$($line[4])  actions=$n"
        }
    }
}
