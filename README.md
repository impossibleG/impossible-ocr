<p align="center">
  <img src="docs/assets/impossible-ocr-header.png" alt="Impossible G — OCR" width="860">
</p>

# Impossible OCR

Impossible OCR is a local-first OCR server. Version 0.1 is deliberately scoped to synchronous OCR
of static PNG or JPEG raster images with the curated PP-OCRv5 mobile detector and English mobile
recognizer bundle. HTTP, unary gRPC, and MCP all use the same bounded pipeline.

The server starts on loopback by default. Liveness is available immediately, while readiness stays
false and OCR requests return a stable `unavailable` error unless the optional ONNX backend is
enabled, its exact local bundle is installed, its integrity-bound native runtime is admitted, and
every session passes warm-up. This fail-closed behavior is intentional.

<p align="center">
  <img src="docs/assets/impossible-ocr-scene.png" alt="An eye scanning visual material into structured information" width="100%">
</p>

## Quick start from source

Rust 1.88.0 is selected by `rust-toolchain.toml`. The runtime installer needs PowerShell 7 (`pwsh`).
These steps use Windows x64, the platform with a recorded inference qualification. From a fresh clone,
in PowerShell 7:

```powershell
git clone https://github.com/impossibleG/impossible-ocr
cd impossible-ocr

# 1. ONNX Runtime 1.28.0: downloads Microsoft's pinned release archive and checks every hash.
$runtime = ./scripts/install-onnxruntime.ps1 -Action Install -Platform windows-x86_64 `
  -RuntimeRoot "$PWD/runtime-artifacts" -AllowDownload

# 2. PP-OCRv5 models: downloads the four pinned files from Hugging Face and checks every hash.
$env:IMPOSSIBLE_OCR_MODEL_STORE = "$PWD/models"
cargo run --locked --release -p impossible-ocr-server --features onnx-runtime -- models install

# 3. Start the server with the local backend. The size and SHA-256 pin the exact library.
$env:IMPOSSIBLE_OCR_RUNTIME_DIRECTORY = $runtime
$env:IMPOSSIBLE_OCR_RUNTIME_LIBRARY = "onnxruntime.dll"
$env:IMPOSSIBLE_OCR_RUNTIME_LIBRARY_BYTES = "15809848"
$env:IMPOSSIBLE_OCR_RUNTIME_LIBRARY_SHA256 = "18370c375f07357fa5874344a9d9ac17e6b6fe1eb18b1dd209d79483b4470257"
cargo run --locked --release -p impossible-ocr-server --features onnx-runtime
```

The runtime and model directories are ignored by git, and both install steps are safe to rerun. In a
second terminal, wait for readiness, then read the text in this repository's header image:

```powershell
curl.exe -s http://127.0.0.1:8080/health/ready
curl.exe -s http://127.0.0.1:8080/v1/ocr:raw `
  -H "content-type: image/png" -H "x-image-format: png" `
  -H "x-image-width: 2172" -H "x-image-height: 724" `
  --data-binary "@docs/assets/impossible-ocr-header.png"
```

The response holds one page of text blocks whose lines carry their text, confidence, and polygon.
For the header image, the first line is `OCR` with a confidence of about 0.999. For your own images, send the real format, width, and height, or use the JSON route `POST /v1/ocr` with
base64 data (see the [OpenAPI contract](crates/impossible-ocr-server/openapi.yaml)). The same server
also speaks unary gRPC on `127.0.0.1:50051` and MCP, either over HTTP at `/mcp` or over stdio with
`--mcp-stdio`.

On Linux x64, use `-Platform linux-x86_64`, `libonnxruntime.so.1.28.0`, `24268848` bytes, and SHA-256
`1461ef7cc3d9e49982591721683cc3e3a55580aeca9a5254e7aac47b75ee4bab`. That archive is
packaging-qualified, but inference on Linux has not been qualified yet (see below).

## Workspace

- `impossible-ocr-domain`: validated raster input, options, errors, geometry, and canonical results.
- `impossible-ocr-protocol`: transport-neutral HTTP, gRPC, and MCP boundary contracts.
- `impossible-ocr-pipeline`: backend lifecycle and synchronous pipeline traits.
- `impossible-ocr-onnx`: explicit model lifecycle, bounded graph admission, and optional CPU ONNX
  Runtime adapter.
- `impossible-ocr-server`: CLI plus bounded HTTP control plane and transport extension modules.
- `vendor/impossible-server`: provisional reviewed source snapshot of the neutral server foundation.

## Documentation

- [Product contract](docs/product-contract.md)
- [Model admission boundary](docs/model-admission.md)
- [Native ONNX Runtime packaging](docs/onnxruntime-packaging.md)
- [Releasing and verifying release archives](docs/releasing.md)
- [Deferred work and cross-project lessons](docs/backlog.md)

The backlog records possible follow-up work only. It does not block the current v0.1 scope and does
not commit the project to dates or features.

## Development

```text
cargo fmt --all -- --check
cargo check --locked --workspace --all-targets
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
cargo doc --locked --workspace --no-deps
pwsh ./scripts/verify-dependency-policy.ps1
pwsh ./scripts/verify-model-contracts.ps1
pwsh ./scripts/install-onnxruntime.tests.ps1
pwsh ./scripts/runtime-qualification-attestation.tests.ps1
pwsh ./scripts/verify-runtime-qualification-attestation.ps1
pwsh ./scripts/privacy-scan.tests.ps1
pwsh ./scripts/privacy-scan.ps1
pwsh ./scripts/verify-foundation-snapshot.ps1
cargo deny check advisories bans licenses sources
```

## Local ONNX backend

The default build contains no native ONNX Runtime dependency and remains an unavailable server
shell. Build with `--features onnx-runtime` to enable the CPU adapter. Startup remains strictly
offline: it never scans the machine, searches `PATH`, or downloads a model or runtime. The model
bundle must already exist in an explicit model store, and the native library must be supplied with
its exact byte length and lowercase SHA-256.

Install the curated bundle into an explicit store with the `models install` command. It is the only
model operation that uses the network: it downloads the four PaddlePaddle files over HTTPS from their
pinned upstream revisions, verifies every byte length and SHA-256 while streaming, validates both
configuration files, and promotes the complete bundle atomically. Rerunning it reports
`already_verified`, and it repairs a bundle that no longer verifies. `models status` checks the store
without network access and exits non-zero unless the bundle is verified. Both print one fixed JSON
object and never echo paths or URLs:

```text
cargo run --locked --release -p impossible-ocr-server -- models install --model-store <absolute-model-store>
cargo run --locked --release -p impossible-ocr-server -- models status --model-store <absolute-model-store>
```

`--model-store` can also come from `IMPOSSIBLE_OCR_MODEL_STORE`, the same variable the server reads.
Hosts without network access can import the four already-downloaded, pinned files instead. That
command performs no network access and emits the same kind of fixed JSON status object:

```text
cargo run --locked -p impossible-ocr-server --bin import-model-bundle -- \
  --model-store <absolute-model-store> \
  --detector-graph <detector-inference.onnx> \
  --detector-config <detector-inference.yml> \
  --recognizer-graph <recognizer-inference.onnx> \
  --recognizer-config <recognizer-inference.yml>
```

```text
cargo run --locked -p impossible-ocr-server --features onnx-runtime \
  --bin impossible-ocr-server -- \
  --model-store /opt/impossible-ocr/models \
  --runtime-directory /opt/impossible-ocr/runtime \
  --runtime-library libonnxruntime.so.1.28.0 \
  --runtime-library-bytes <exact-native-library-size> \
  --runtime-library-sha256 <exact-native-library-sha256> \
  --runtime-lanes 1 --runtime-intra-threads 1 --runtime-inter-threads 1
```

Only the curated `paddlex-ocr-3.7-max960` profile is accepted. Runtime API 28 is compiled in. The
official Windows x64 and Linux x64 ONNX Runtime 1.28.0 archives and their extracted redistribution
files are packaging-qualified and allowlisted. Windows inference qualification is bound to the
checked-in privacy-safe attestation produced by a fresh real run. Linux archive inspection does not
execute Linux binaries, so Linux is packaging-qualified but inference-unqualified until the same
harness passes natively on Linux. No weights or native runtime binaries are committed here.

The Windows attestation contains only pinned public identities and fixed boolean probe outcomes. It
contains no paths, machine specifications, timings, tensors, or recognized text. Any relevant code,
model contract, or Windows runtime-record change invalidates it in CI.

Licensed under either Apache-2.0 or MIT, at your option.
