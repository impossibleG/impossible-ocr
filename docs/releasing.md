# Releasing

## Maintainer procedure

1. Update the single workspace version in `Cargo.toml` and regenerate `Cargo.lock` if required.
2. Re-record the Windows runtime qualification attestation from a fresh real run, because any
   source or lockfile change invalidates it.
3. Run the commands in the README's Development section from a clean checkout and wait for CI on
   `main` to pass.
4. Create and push an annotated `vMAJOR.MINOR.PATCH` tag on that commit.
5. Let `.github/workflows/release.yml` publish the release. Do not upload hand-built replacements.

The workflow rejects a tag that differs from the workspace version. It then runs the complete CI
workflow as its gate, including the dependency, model-contract, attestation, privacy, foundation,
and supply-chain checks. It builds Windows and Linux x86-64 archives with the ONNX backend compiled
in, smoke-tests each packaged binary and its HTTP process offline, writes SHA-256 checksums, and
requests a keyless Sigstore-backed GitHub build provenance attestation before creating the GitHub
release. An existing release is never overwritten.

Pull requests that change the workflow or the packaging scripts run the same build and smoke test
as a dry run, without publishing anything.

## Archive contract

Each archive contains one versioned top-level directory, `impossible-ocr-VERSION-TARGET`, with:

- `bin/`: `impossible-ocr-server`, `import-model-bundle`, and `qualify-runtime`.
- `contracts/`: the OpenAPI document, protobuf source, and MCP JSON schemas.
- `runtime/onnxruntime-1.28.0.json` and `scripts/install-onnxruntime.ps1`: the pinned ONNX Runtime
  manifest and its verifying installer.
- The README, both licenses, and `NOTICE.md`.

Archives never contain model weights or native ONNX Runtime binaries. Install the models with
`impossible-ocr-server models install --model-store <absolute-dir>` and the runtime with:

```powershell
./scripts/install-onnxruntime.ps1 -Action Install -Platform windows-x86_64 `
  -ManifestPath ./runtime/onnxruntime-1.28.0.json -RuntimeRoot <absolute-dir> -AllowDownload
```

Then start the server as shown in the README quick start. Windows inference is qualified by the
checked-in attestation; Linux is packaging-qualified only until the same harness passes natively.

## Consumer verification

Download an archive and `SHA256SUMS` from the same release, then verify the archive:

```shell
sha256sum --check SHA256SUMS --ignore-missing
```

On Windows PowerShell, compare:

```powershell
(Get-FileHash .\impossible-ocr-0.1.0-x86_64-pc-windows-msvc.zip -Algorithm SHA256).Hash.ToLowerInvariant()
```

When the release shows a GitHub attestation, verify its keyless signature and workflow identity:

```shell
gh attestation verify impossible-ocr-0.1.0-x86_64-unknown-linux-gnu.tar.gz \
  --repo impossibleG/impossible-ocr
```

A checksum detects corruption only when its source is trusted. The attestation additionally binds
the archive digest to this repository's tag workflow. Treat a missing or unverifiable attestation as
missing provenance, not as a successful verification. Attestation availability depends on the
repository's visibility and plan.
