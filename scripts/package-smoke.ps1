param(
    [Parameter(Mandatory = $true)]
    [string]$Archive
)

# Extracts one release archive into a private directory and exercises the packaged binaries without
# network access: version, offline model status, and the HTTP process in its fail-closed shell.

$ErrorActionPreference = "Stop"
Set-StrictMode -Version 3.0

$archivePath = (Resolve-Path -LiteralPath $Archive).Path
$leaf = Split-Path -Leaf $archivePath
if ($leaf -notmatch '^impossible-ocr-(?<version>[0-9]+\.[0-9]+\.[0-9]+)-(?<target>[a-z0-9_]+-[a-z0-9_]+-[a-z0-9_]+-[a-z0-9_]+)\.(?<format>zip|tar\.gz)$') {
    throw "archive name does not follow impossible-ocr-VERSION-TARGET"
}
$version = $Matches.version
$format = $Matches.format
$root = $leaf -replace '\.(zip|tar\.gz)$', ''

$sidecar = "$archivePath.sha256"
if (-not (Test-Path -LiteralPath $sidecar -PathType Leaf)) { throw "archive checksum file is missing" }
$expected = ((Get-Content -LiteralPath $sidecar -Raw).Trim() -split '\s+')[0]
$actual = (Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actual -cne $expected) { throw "archive checksum does not match" }

$work = Join-Path ([IO.Path]::GetTempPath()) ("impossible-ocr-smoke-" + [Guid]::NewGuid().ToString('N'))
[IO.Directory]::CreateDirectory($work) | Out-Null
$server = $null
try {
    if ($format -ceq "zip") {
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        [IO.Compression.ZipFile]::ExtractToDirectory($archivePath, $work)
    }
    else {
        tar -xzf $archivePath -C $work
        if ($LASTEXITCODE -ne 0) { throw "tar extraction failed" }
    }
    $top = @(Get-ChildItem -LiteralPath $work -Force)
    if ($top.Count -ne 1 -or $top[0].Name -cne $root) { throw "archive must contain exactly one versioned directory" }
    $package = $top[0].FullName

    $required = @(
        "README.md", "LICENSE-APACHE", "LICENSE-MIT", "NOTICE.md",
        "contracts/openapi.yaml", "contracts/impossible_ocr_v1.proto",
        "contracts/ocr-recognize.schema.json", "contracts/ocr-batch.schema.json",
        "runtime/onnxruntime-1.28.0.json", "scripts/install-onnxruntime.ps1"
    )
    $suffix = if ($IsWindows) { ".exe" } else { "" }
    foreach ($binary in @("impossible-ocr-server", "import-model-bundle", "qualify-runtime")) {
        $required += "bin/$binary$suffix"
    }
    foreach ($relative in $required) {
        if (-not (Test-Path -LiteralPath (Join-Path $package $relative) -PathType Leaf)) {
            throw "archive is missing $relative"
        }
    }
    $forbidden = @(Get-ChildItem -LiteralPath $package -Recurse -File | Where-Object {
        $_.Extension -cin @(".onnx", ".yml", ".dll", ".so", ".dylib") -or $_.Name -clike "libonnxruntime*"
    })
    if ($forbidden.Count -ne 0) { throw "archive must not contain model or native runtime files" }

    $exe = Join-Path $package "bin/impossible-ocr-server$suffix"
    $reported = & $exe --version
    if ($LASTEXITCODE -ne 0 -or $reported -notmatch [regex]::Escape($version)) {
        throw "packaged server does not report version $version"
    }

    $store = Join-Path $work "models"
    $status = & $exe models status --model-store $store
    if ($LASTEXITCODE -ne 1 -or $status -cne '{"schema_version":1,"status":"ok","model":"paddlex-ocr-3.7-max960","state":"missing"}') {
        throw "packaged model status did not report an empty store"
    }

    $listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, 0)
    $listener.Start(); $httpPort = $listener.LocalEndpoint.Port
    $grpcListener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, 0)
    $grpcListener.Start(); $grpcPort = $grpcListener.LocalEndpoint.Port
    $listener.Stop(); $grpcListener.Stop()
    $server = Start-Process -FilePath $exe -PassThru -NoNewWindow `
        -ArgumentList @("--bind", "127.0.0.1:$httpPort", "--grpc-bind", "127.0.0.1:$grpcPort")
    $base = "http://127.0.0.1:$httpPort"
    $live = $false
    for ($attempt = 0; $attempt -lt 100 -and -not $live; $attempt++) {
        if ($server.HasExited) { throw "packaged server exited during startup" }
        try { $live = (Invoke-WebRequest -Uri "$base/health/live" -TimeoutSec 2).StatusCode -eq 200 }
        catch { Start-Sleep -Milliseconds 100 }
    }
    if (-not $live) { throw "packaged server never became live" }
    $ready = Invoke-WebRequest -Uri "$base/health/ready" -TimeoutSec 2 -SkipHttpErrorCheck
    if ($ready.StatusCode -ne 503) { throw "a server without a backend must not report ready" }
    $capabilities = Invoke-WebRequest -Uri "$base/v1/capabilities" -TimeoutSec 2
    if ($capabilities.StatusCode -ne 200) { throw "packaged server did not serve its capabilities" }
    Write-Output "Smoke-tested $leaf."
}
finally {
    if ($null -ne $server -and -not $server.HasExited) { $server.Kill($true); $server.WaitForExit() }
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
}

# `models status` exits 1 for the expected empty store; do not let that native exit code become the
# script's result once every assertion has passed.
exit 0
