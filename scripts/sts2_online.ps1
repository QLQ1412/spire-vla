param([ValidateSet('status','pause','resume')][string]$Action='status')
$ErrorActionPreference='Stop'
$base=Split-Path $PSScriptRoot
$root=Join-Path $base 'outputs/sts2-selfplay/online-grpo'
$journal=Join-Path $root 'live.json'
$pause=Join-Path $root 'pause'
$interlock=Join-Path $base 'outputs/sts2-selfplay/continuous-v1/pause'
if (!(Test-Path -LiteralPath $interlock) -or (Get-Content $interlock -Raw).Trim() -ne 'online-node-grpo') {throw 'Online trainer does not own the handover'}
if ($Action -eq 'pause') {
    New-Item -ItemType File -Path $pause -Force | Out-Null
    Write-Output 'Online pause requested. Resume from the last committed map or pending group.'
    return
}
if ($Action -eq 'resume') {
    $drivers=@(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object { $_.CommandLine -match 'sts2_online_(grpo|env)\.py' })
    if ($drivers.Count -or (Get-Process SlayTheSpire2 -ErrorAction SilentlyContinue)) {throw 'Driver or game already active'}
    $previous=Join-Path $root 'driver.log'
    if (Test-Path -LiteralPath $previous) {
        $slots=@(0..7 | ForEach-Object {Join-Path $root "driver-$_.log"})
        $target=$slots | Where-Object {!(Test-Path -LiteralPath $_)} | Select-Object -First 1
        if (!$target) {$target=(Get-Item -LiteralPath $slots | Sort-Object LastWriteTimeUtc | Select-Object -First 1).FullName}
        Copy-Item -LiteralPath $previous -Destination $target -Force
    }
    if (Test-Path -LiteralPath $pause) {Remove-Item -LiteralPath $pause}
    $python = Join-Path $base '.venv-restored/Scripts/python.exe'
    if (!(Test-Path -LiteralPath $python)) { $python = Join-Path $base '.venv/Scripts/python.exe' }
    Start-Process -WindowStyle Hidden -FilePath $python -ArgumentList '-u','scripts/sts2_online_grpo.py' -WorkingDirectory $base -RedirectStandardOutput (Join-Path $root 'driver.log') -RedirectStandardError (Join-Path $root 'driver.err') -PassThru | Select-Object Id
    return
}
if (!(Test-Path -LiteralPath $journal)) {Write-Output 'Starting online session';return}
$s=Get-Content $journal -Raw -Encoding utf8 | ConvertFrom-Json
$age=[DateTimeOffset]::Now.ToUnixTimeSeconds()-[long]$s.time
$stage=$s.phase
if ($age -gt 240 -and $stage -notin 'error','paused') {$stage="stale (last stage $stage)"}
$latest=$s.history | Where-Object event -eq 'group' | Select-Object -Last 1
$statsPath=Join-Path $root 'learning-report.json'
$stats=if (Test-Path -LiteralPath $statsPath) {Get-Content -LiteralPath $statsPath -Raw -Encoding utf8 | ConvertFrom-Json}
$follow=Join-Path $root ('consensus-followup/{0:D2}.json' -f ([int]$s.groups % 24))
$comparison=if ($s.groups -gt 38 -and (Test-Path -LiteralPath $follow)) {
    $record=Get-Content -LiteralPath $follow -Raw -Encoding utf8 | ConvertFrom-Json
    if ($record.group -eq $s.groups) {$record}
}
$risk=$s.history | Where-Object { $_.event -eq 'verify' -and $_.proposal.source -eq 'risk_probe' } | Select-Object -Last 1
$probe=Join-Path $root 'boss-retest.json'
if (!(Test-Path $probe)) {$probe=Join-Path $root 'boss-retest-done.json'}
$attempts=@()
if (Test-Path $probe) {$attempts=@((Get-Content $probe -Raw | ConvertFrom-Json).trials | Where-Object {$_})}
$timing=Join-Path $root 'protocol-audit.json'
$durations=$null
if (Test-Path -LiteralPath $timing) {
    $perf=Get-Content -LiteralPath $timing -Raw | ConvertFrom-Json
    if ($perf.session -eq $s.session) {$durations=$perf.summary}
}
[pscustomobject]@{
    Stage=$stage; AgeSeconds=$age; Seed=$s.seed; Floor=$s.floor; HP=$s.hp; Actions=$s.actions
    MainNodes=$s.nodes; Deaths=$s.deaths; Act1Wins=$s.completed; Failures=$s.failures
    Trigger=$s.trigger; Branch=$s.branch; GroupSize=$s.group; Groups=$s.groups; Updates=$s.updates
    GamePID=$s.pid; PauseRequested=(Test-Path -LiteralPath $pause); Error=$s.error
    MainCombatSamples=$s.main_effects.rows; MainProbeEligible=$s.main_effects.eligible
    MainProbeTrials=$s.main_effects.trials; FastDragMedianMs=$durations.fast_drag.median_ms
    BattlePolicy=$s.battle_policy; LastBattleAdoption=$s.last_battle_test.adopted
    EndTurnMedianMs=$durations.end_turn.median_ms
    BossAttempt=$s.attempt; BossRetests=$attempts.Count
    BossRetestWins=@($attempts | Where-Object {$_.result.reason -eq 'act1_complete'}).Count
    BranchWinsInProgress=@($s.trials | Where-Object {$_.reason -eq 'act1_complete'}).Count
    LastGroupStored=$latest.stored; LastGroupReplay=$latest.replay
    LastGroupStep=$latest.step_scale; LastGroupSkip=$latest.skipped
    VisualMemory=$s.visual_memory
    StaticInference=$s.static_inference; StudentMedianMs=$s.inference_ms.student.p50
    QwenMedianMs=$s.inference_ms.qwen.p50; MainSwitches=$s.deployment.switches
    MatchedStates=$latest.matched_states; StatePairs=$latest.matched_pairs
    SharedFrames=$s.frame_channel.shared; PixelChecks=$s.frame_channel.checked; PixelMismatches=$s.frame_channel.mismatch
    LastVerification=$s.last_verify.verdict; VerifiedVariant=$s.last_verify.variant
    VerificationDragChanges=$s.last_verify.control.drags
    CheckVariant=$s.variant; LastPairedVerdict=$s.last_verify.paired
    CheckSource=$s.source; RiskAttempts=$stats.risk_interventions.attempts
    NearMissChecks=$stats.risk_interventions.near_miss_checks; NearMissActive=[bool]$s.near_miss
    LastMatchRule=$risk.proposal.matcher; SameNextTurn=$risk.same_next_turn
    FollowupGroup=$comparison.group; FollowupSkip=$comparison.reason
    ComparableDrags=$comparison.results.agree.summary.pairs
    GRPOTopGains=$comparison.results.grpo.summary.top_gain
    ConsensusTopGains=$comparison.results.strong.summary.top_gain
    ConsensusTopLosses=$comparison.results.strong.summary.top_loss
    RiskMatches=$stats.risk_interventions.matched; RiskAdoptions=$stats.risk_interventions.adopted
    RiskReversals=$stats.risk_interventions.reversals
    LastRiskNodeHPGain=if ($risk.matched_state -and $risk.after.returned -and $risk.baseline.returned) {
        $risk.after.hp_out-$risk.baseline.hp_out
    }
    CompleteMainLogs=$stats.main_runs.finished; LoggedMainWins=$stats.main_runs.wins
    AcceptedVisualPairs=$s.verified_pairs; Recovery=$s.recovery
    LastGroupChanges=$latest.greedy.changes; LastGroupForks=$latest.forks
    Updated=[DateTimeOffset]::FromUnixTimeSeconds([long]$s.time).LocalDateTime
}
