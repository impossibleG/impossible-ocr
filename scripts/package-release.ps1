param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("x86_64-pc-windows-msvc", "x86_64-unknown-linux-gnu")]
    [string]$Target,
    [string]$OutputDirectory = "dist"
)

# Builds one native release archive. The archive carries the server and its two model tools with
# the ONNX backend compiled in, the transport contracts, and the pinned ONNX Runtime installer. It
# never contains model weights or native ONNX Runtime binaries: operators install both explicitly.

$ErrorActionPreference = "Stop"
Set-StrictMode -Version 3.0

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $repoRoot
try {
    $metadata = cargo metadata --locked --no-deps --format-version 1 | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0) { throw "cargo metadata failed" }
    $versions = @($metadata.packages | Select-Object -ExpandProperty version -Unique)
    if ($versions.Count -ne 1) { throw "workspace packages must share one version" }
    $version = [string]$versions[0]

    cargo build --locked --release --target $Target -p impossible-ocr-server --features onnx-runtime --bins
    if ($LASTEXITCODE -ne 0) { throw "release build failed" }

    $windows = $Target -clike "*-windows-*"
    $suffix = if ($windows) { ".exe" } else { "" }
    $name = "impossible-ocr-$version-$Target"
    $output = [IO.Path]::GetFullPath($OutputDirectory)
    $staging = Join-Path $output $name
    if (Test-Path -LiteralPath $staging) { Remove-Item -LiteralPath $staging -Recurse -Force }
    foreach ($directory in @("", "bin", "contracts", "runtime", "scripts")) {
        [IO.Directory]::CreateDirectory((Join-Path $staging $directory)) | Out-Null
    }

    $binaries = Join-Path $repoRoot "target/$Target/release"
    foreach ($binary in @("impossible-ocr-server", "import-model-bundle", "qualify-runtime")) {
        Copy-Item -LiteralPath (Join-Path $binaries "$binary$suffix") -Destination (Join-Path $staging "bin")
    }
    $files = [ordered]@{
        "README.md" = ""
        "LICENSE-APACHE" = ""
        "LICENSE-MIT" = ""
        "NOTICE.md" = ""
        "crates/impossible-ocr-server/openapi.yaml" = "contracts"
        "crates/impossible-ocr-protocol/proto/impossible_ocr_v1.proto" = "contracts"
        "crates/impossible-ocr-protocol/schemas/ocr-recognize.schema.json" = "contracts"
        "crates/impossible-ocr-protocol/schemas/ocr-batch.schema.json" = "contracts"
        "crates/impossible-ocr-onnx/runtime/onnxruntime-1.28.0.json" = "runtime"
        "scripts/install-onnxruntime.ps1" = "scripts"
    }
    foreach ($entry in $files.GetEnumerator()) {
        Copy-Item -LiteralPath (Join-Path $repoRoot $entry.Key) -Destination (Join-Path $staging $entry.Value)
    }

    # Stable timestamps keep the archive bytes independent of the build clock.
    $epoch = if ($env:SOURCE_DATE_EPOCH) { [long]$env:SOURCE_DATE_EPOCH } else { [long](git log -1 --format=%ct) }
    $timestamp = [DateTimeOffset]::FromUnixTimeSeconds($epoch).UtcDateTime
    foreach ($item in @(Get-ChildItem -LiteralPath $staging -Recurse -Force) + @(Get-Item -LiteralPath $staging)) {
        $item.LastWriteTimeUtc = $timestamp
    }

    if ($windows) {
        $archive = Join-Path $output "$name.zip"
        if (Test-Path -LiteralPath $archive) { Remove-Item -LiteralPath $archive -Force }
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        [IO.Compression.ZipFile]::CreateFromDirectory($staging, $archive,
            [IO.Compression.CompressionLevel]::Optimal, $true)
    }
    else {
        $archive = Join-Path $output "$name.tar.gz"
        tar --sort=name --mtime="@$epoch" --owner=0 --group=0 --numeric-owner `
            -czf $archive -C $output $name
        if ($LASTEXITCODE -ne 0) { throw "tar failed" }
    }
    Remove-Item -LiteralPath $staging -Recurse -Force

    $digest = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant()
    $leaf = Split-Path -Leaf $archive
    [IO.File]::WriteAllText("$archive.sha256", "$digest *$leaf`n", [Text.UTF8Encoding]::new($false))
    Write-Output $archive
}
finally { Pop-Location }
