# Running Aegis-Tensor in CI and pre-commit

Aegis-Tensor ships both a composite GitHub Action (`action.yml`) and a `pre-commit` hook
(`.pre-commit-hooks.yaml`, id `aegis-scan`) covering:

`safetensors`, `gguf`, `pt`, `pth`, `bin`, `pkl`, `ckpt`, `keras`, `h5`, `onnx`, `nemo`, `joblib`.

## Exit codes

| Exit code | Meaning | CI / pre-commit result |
|---|---|---|
| `0` | No finding at or above `fail-on` (default: `medium`) | Pass |
| `1` | One or more findings at or above `fail-on` | Fail (SARIF uploaded first) |
| `2` | A file could not be scanned (missing, unreadable, invalid arguments) | Fail (never passes) |

## GitHub Actions

Copy to `.github/workflows/aegis-scan.yml`. Results appear in the pull request and under
**Security → Code scanning** via `github/codeql-action/upload-sarif`.

```yaml
name: Model security scan

on:
  pull_request:
    paths:
      - "**/*.safetensors"
      - "**/*.gguf"
      - "**/*.pt"
      - "**/*.pth"
      - "**/*.bin"
      - "**/*.pkl"
      - "**/*.ckpt"
      - "**/*.keras"
      - "**/*.h5"
      - "**/*.onnx"
      - "**/*.nemo"
      - "**/*.joblib"

permissions:
  contents: read
  security-events: write

jobs:
  aegis-scan:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262  # v4
        with:
          fetch-depth: 0
          lfs: true

      - uses: KrishG7/Aegis-Tensor@v0.2.0
        with:
          paths: "**/*.{safetensors,gguf,pt,pth,bin,pkl,ckpt,keras,h5,onnx,nemo,joblib}"
          fail-on: medium
          format: sarif
          version: v0.2.0
```

### Inputs

| Input | Default | Description |
|---|---|---|
| `paths` | `**/*.{safetensors,gguf,pt,pth,bin,pkl,ckpt,keras,h5,onnx,nemo,joblib}` | Glob pattern (supports `{a,b}` braces and `**/`) |
| `fail-on` | `medium` | Minimum severity that fails the job (`low`, `medium`, `high`, `critical`) |
| `format` | `sarif` | Output format (`sarif`, `json`, `text`) |
| `version` | `v0.2.0` | GitHub Release tag to install |
| `sha256` | `""` | Required when overriding `version` to a release without a built-in hash |
| `upload-sarif` | `"true"` | Upload SARIF with `github/codeql-action/upload-sarif` |
| `sarif-file` | `aegis.sarif` | Output path for the SARIF log |
| `category` | `aegis-tensor` | Code-scanning category |
| `changed-only` | `"true"` | On `pull_request` events, scan only added, modified, or renamed files |

### Outputs

- `exit-code`: exit code returned by `aegis scan` (`0`, `1`, or `2`).
- `sarif-file`: path to the written SARIF file (empty when not written).
- `files-scanned`: number of matched model files.

### Supply-chain pinning

`aegis-tensor` is installed from its GitHub Release (`v0.2.0`) and its SHA-256 digest is verified
before `pip install` runs. Built-in digests cover Linux x86-64, macOS arm64, macOS x86-64, and the
source tarball. Overriding `version` without providing `sha256` fails with exit `2`.

Third-party actions inside `action.yml` are pinned to full commit SHAs.

## Pre-commit hook

Add to `.pre-commit-config.yaml`:

```yaml
repos:
  - repo: https://github.com/KrishG7/Aegis-Tensor
    rev: v0.2.0
    hooks:
      - id: aegis-scan
```

To override the severity threshold:

```yaml
      - id: aegis-scan
        args: ["--fail-on", "high"]
```

To test the hook locally without committing:

```bash
pre-commit try-repo . aegis-scan --files path/to/model.safetensors
```

The hook runs `aegis scan` once per commit across all matched model files (`require_serial: true`)
and exits `1` on findings or `2` on unreadable files.
