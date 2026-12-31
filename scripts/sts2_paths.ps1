function Get-SpireGameDirectory {
    $local = Join-Path (Split-Path $PSScriptRoot) '.local'
    $gameFile = Join-Path $local 'STS2_GAME_DIR.txt'
    $steamFile = Join-Path $local 'STEAM_DIR.txt'
    if ($env:STS2_GAME_DIR) { return $env:STS2_GAME_DIR }
    if (Test-Path -LiteralPath $gameFile) { return (Get-Content -LiteralPath $gameFile -Raw -Encoding utf8).Trim() }
    $steam = $env:STEAM_DIR
    if (!$steam -and (Test-Path -LiteralPath $steamFile)) {
        $steam = (Get-Content -LiteralPath $steamFile -Raw -Encoding utf8).Trim()
    }
    if (!$steam) { $steam = Join-Path ${env:ProgramFiles(x86)} 'Steam' }
    return Join-Path $steam 'steamapps/common/Slay the Spire 2'
}
