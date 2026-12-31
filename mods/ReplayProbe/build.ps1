param([string]$Game, [switch]$CheckOnly)
$ErrorActionPreference = 'Stop'
$project = Split-Path (Split-Path $PSScriptRoot)
. (Join-Path $project 'scripts/sts2_paths.ps1')
if (!$Game) { $Game = Get-SpireGameDirectory }
# Compile the local validation directory into the plugin without editing source.
$validation = (Join-Path $project 'data/sts2-validation').Replace('\','/') + '/'
$literal = [Microsoft.CodeAnalysis.CSharp.SymbolDisplay]::FormatLiteral($validation,$true)
$paths = [Microsoft.CodeAnalysis.CSharp.CSharpSyntaxTree]::ParseText("namespace ReplayProbe; internal static class LocalPaths { internal const string Validation = $literal; }")
if ((Get-Content "$Game\release_info.json" -Raw | ConvertFrom-Json).commit -ne 'cc1f9462') { throw 'Unexpected game build' }
$lib = Join-Path $Game 'data_sts2_windows_x86_64'
$refs = [Microsoft.CodeAnalysis.MetadataReference[]]@(
  foreach ($name in 'System.Private.CoreLib','System.Runtime','System.Console','System.Collections','System.Linq','sts2','0Harmony','GodotSharp','System.Text.Json','System.Memory','System.IO.MemoryMappedFiles','System.Runtime.InteropServices') {
    [Microsoft.CodeAnalysis.MetadataReference]::CreateFromFile("$lib\$name.dll")
  }
)
$tree = [Microsoft.CodeAnalysis.CSharp.CSharpSyntaxTree]::ParseText([IO.File]::ReadAllText("$PSScriptRoot\ReplayProbe.cs"))
$options = [Microsoft.CodeAnalysis.CSharp.CSharpCompilationOptions]::new([Microsoft.CodeAnalysis.OutputKind]::DynamicallyLinkedLibrary)
$mouse = [Microsoft.CodeAnalysis.CSharp.CSharpSyntaxTree]::ParseText([IO.File]::ReadAllText("$PSScriptRoot\MouseBatch.cs"))
$whole = [Microsoft.CodeAnalysis.CSharp.CSharpSyntaxTree]::ParseText([IO.File]::ReadAllText("$PSScriptRoot\Whole.cs"))
$teacher = [Microsoft.CodeAnalysis.CSharp.CSharpSyntaxTree]::ParseText([IO.File]::ReadAllText("$PSScriptRoot\Teacher.cs"))
$pilot = [Microsoft.CodeAnalysis.CSharp.CSharpSyntaxTree]::ParseText([IO.File]::ReadAllText("$PSScriptRoot\FlowPilot.cs"))
$nodes = [Microsoft.CodeAnalysis.CSharp.CSharpSyntaxTree]::ParseText([IO.File]::ReadAllText("$PSScriptRoot\Nodes.cs"))
$online = [Microsoft.CodeAnalysis.CSharp.CSharpSyntaxTree]::ParseText([IO.File]::ReadAllText("$PSScriptRoot\Online.cs"))
$comp = [Microsoft.CodeAnalysis.CSharp.CSharpCompilation]::Create('ReplayProbe',[Microsoft.CodeAnalysis.SyntaxTree[]]@($paths,$tree,$mouse,$whole,$teacher,$pilot,$nodes,$online),$refs,$options)
$buf = [IO.MemoryStream]::new()
$result = $comp.Emit($buf)
if (!$result.Success) { throw ($result.Diagnostics -join [Environment]::NewLine) }
if ($CheckOnly) { Write-Output 'ReplayProbe compilation OK'; return }
[IO.File]::WriteAllBytes("$PSScriptRoot\ReplayProbe.dll",$buf.ToArray())
