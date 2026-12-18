# Repeatable, bounded baseline benchmarks for the Were engine (release build).
#
# Every run uses --no-settings (defaults; the user's saved settings are neither read nor written),
# --benchmark (warm-up, then averaged timings, then exit) and fixed sizes. Path tracing is bounded
# to 1 sample per pixel and 4 bounces with a 60 fps cap, so no run approaches the Windows ~2 s GPU
# timeout. Runs are staged from light to heavy; the script stops at the first run that does not
# shut down cleanly (device loss, crash) so a failure is investigated before escalating.
#
# Usage:  powershell -ExecutionPolicy Bypass -File tools\run_baseline.ps1 [-Tag name] [-Only raster|pt|all]
param(
    [string]$Tag = (Get-Date -Format "yyyyMMdd-HHmm"),
    [ValidateSet("raster", "pt", "all")][string]$Only = "all",
    [int]$Frames = 600
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$bin = Join-Path $root "build\release\bin"
$exe = Join-Path $bin "sponza_renderer.exe"
$log = Join-Path $bin "sponza_renderer.log"
$outDir = Join-Path $root "docs\benchmarks"
New-Item -ItemType Directory -Force $outDir | Out-Null
$out = Join-Path $outDir "baseline_$Tag.txt"

$bistro = Join-Path $root "assets\scenes\Bistro_v5_2\BistroExterior.fbx"
$common = @("--no-settings", "--benchmark", "--frames", "$Frames", "--width", "1920", "--height", "1080", "--vsync", "0")
$pt = @("--render-mode", "pt", "--pt-spp", "1", "--pt-bounces", "4", "--fps-cap", "60", "--denoiser", "dlss-rr")

$runs = @()
if ($Only -ne "pt") {
    $runs += ,@("sponza raster, no weather", @("--weather", "off"))
    $runs += ,@("sponza raster, weather clear, sky low", @("--weather", "clear", "--sky-quality", "low", "--weather-freeze"))
    $runs += ,@("bistro exterior raster, no weather", @("--scene", $bistro, "--weather", "off"))
}
if ($Only -ne "raster") {
    $runs += ,@("sponza pt DLAA (scale 1.0), no weather", ($pt + @("--rr-scale", "1.0", "--weather", "off")))
    $runs += ,@("sponza pt Quality (0.667), no weather", ($pt + @("--rr-scale", "0.667", "--weather", "off")))
    $runs += ,@("sponza pt Performance (0.5), no weather", ($pt + @("--rr-scale", "0.5", "--weather", "off")))
}

"# Were baseline $Tag  ($(Get-Date -Format s))" | Set-Content -Encoding utf8 $out
foreach ($run in $runs) {
    $label = $run[0]
    $args = $common + $run[1]
    Write-Host "=== $label"
    "`n=== $label`nargs: $($args -join ' ')" | Add-Content -Encoding utf8 $out
    $p = Start-Process -FilePath $exe -ArgumentList $args -WorkingDirectory $bin -PassThru -Wait -WindowStyle Normal
    $lines = Get-Content $log | Select-String -Pattern "BENCHMARK|ERROR|device lost|Shut down" | ForEach-Object { $_.Line }
    $lines | Add-Content -Encoding utf8 $out
    "exit code: $($p.ExitCode)" | Add-Content -Encoding utf8 $out
    $clean = ($lines | Select-String -Pattern "Shut down cleanly" -Quiet)
    if ($p.ExitCode -ne 0 -or -not $clean) {
        "STOPPED: run did not shut down cleanly; investigate before escalating." | Add-Content -Encoding utf8 $out
        Write-Host "STOPPED after '$label' (exit $($p.ExitCode)); see $out"
        exit 1
    }
}
Write-Host "Results: $out"
