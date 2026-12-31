$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')

$runs = @(
    @{ Path = 'outputs/multigame-cpt-v1'; Offset = 0 },
    @{ Path = 'outputs/multigame-cpt-v1-continued'; Offset = 1 },
    @{ Path = 'outputs/multigame-cpt-v1-epochs4-5'; Offset = 3 },
    @{ Path = 'outputs/multigame-cpt-v1-epochs6-7'; Offset = 5 }
)
$previous = $runs[2].Path
$output = $runs[3].Path
$bestPath = 'outputs/multigame-cpt-best.json'
$checkpointFiles = 'adapter_model.safetensors', 'adapter_config.json', 'optimizer.pt', 'scheduler.pt', 'rng_state.pth', 'trainer_state.json'

function Get-CompleteCheckpoints($runPath) {
    Get-ChildItem (Join-Path $runPath 'adapter') -Directory -Filter 'checkpoint-*' -ErrorAction SilentlyContinue |
        Where-Object {
            $checkpoint = $_
            @($checkpointFiles | Where-Object { -not (Test-Path (Join-Path $checkpoint.FullName $_) -PathType Leaf) }).Count -eq 0
        }
}

function Update-BestCheckpoint {
    $best = $null
    foreach ($run in $runs) {
        foreach ($checkpoint in Get-CompleteCheckpoints $run.Path) {
            try {
                $state = Get-Content (Join-Path $checkpoint.FullName 'trainer_state.json') -Raw | ConvertFrom-Json
            } catch {
                continue # An active trainer may still be writing the checkpoint.
            }
            foreach ($entry in $state.log_history) {
                if ($null -eq $entry.eval_loss -or $entry.step -ne $state.global_step) { continue }
                if ($null -eq $best -or $entry.eval_loss -lt $best.eval_loss) {
                    $best = [ordered]@{
                        epoch = $run.Offset + $entry.epoch
                        eval_loss = $entry.eval_loss
                        eval_mean_token_accuracy = $entry.eval_mean_token_accuracy
                        checkpoint = Join-Path $run.Path "adapter/$($checkpoint.Name)"
                    }
                }
            }
        }
    }
    if ($null -eq $best) { throw 'No complete checkpoint has a validation result' }
    $best | ConvertTo-Json | Set-Content "$bestPath.tmp" -Encoding utf8
    [IO.File]::Move((Join-Path (Get-Location) "$bestPath.tmp"), (Join-Path (Get-Location) $bestPath), $true)
    $best | ConvertTo-Json -Compress
}

$previousId = [int](Get-Content "$previous/train.pid")
New-Item -ItemType Directory -Path $output -Force | Out-Null
Update-BestCheckpoint
while (-not (Test-Path "$previous/adapter/memory.json")) {
    if (-not (Get-Process -Id $previousId -ErrorAction SilentlyContinue)) {
        throw 'Epochs 4–5 stopped before saving their final adapter. Resume that run first.'
    }
    Start-Sleep -Seconds 20
    Update-BestCheckpoint
}

if (-not (Test-Path "$output/adapter/memory.json")) {
    $python = (Resolve-Path '.venv-restored/Scripts/python.exe').Path
    $trainArgs = @('-u', '-m', 'game_vla.train', '--data', 'data/multigame-cpt-v1/cpt-train',
        '--validation', 'data/multigame-cpt-v1/cpt-validation', '--output', "$output/adapter",
        '--init-adapter', "$previous/adapter", '--epochs', '2', '--learning-rate', '2.5e-5',
        '--batch-size', '4', '--gradient-accumulation-steps', '4', '--save-every-steps', '250',
        '--history-size', '4', '--cpt-chunk-size', '4', '--repeat-gamma', '1')
    $latest = Get-CompleteCheckpoints $output | Sort-Object { [int]($_.Name -replace '^checkpoint-', '') } -Descending | Select-Object -First 1
    if ($latest) { $trainArgs += @('--resume-from-checkpoint', "$output/adapter/$($latest.Name)") }
    $training = Start-Process -FilePath $python -ArgumentList $trainArgs -WorkingDirectory (Get-Location).Path `
        -RedirectStandardOutput (Join-Path (Get-Location) "$output/train.log") `
        -RedirectStandardError (Join-Path (Get-Location) "$output/train.err") -WindowStyle Hidden -PassThru
    $training.Id | Set-Content "$output/train.pid"
    while (-not $training.WaitForExit(20000)) { Update-BestCheckpoint }
    Update-BestCheckpoint
    if ($training.ExitCode -ne 0 -or -not (Test-Path "$output/adapter/memory.json")) {
        throw "CPT stopped before completion (exit code $($training.ExitCode))"
    }
}
