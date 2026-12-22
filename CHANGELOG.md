# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

Every PR adds a line under Unreleased.

## [Unreleased]

### Added
- Pickles stored as data inside a pickle are scanned (T52, #91). Loading such a file runs nothing, but code that later loads the hidden value runs whatever it imports, as in ModelAudit's `nested_pickle_*.pkl` samples. Every string and bytes value the pickle builds is now read: a value that is a pickle, holds one as latin-1 text, or holds one in base64 (standard, URL-safe or line-wrapped) or hex, encoded up to three times, is scanned as a pickle when it imports a global. Values computed by allowed codec calls, such as `_codecs.decode(data, 'zlib')`, are read too. The nested pickle's findings carry the outer location and keep their severity, so a hidden `os.system` call is critical, and the nested pickle itself is AEGIS-P018 (`nested_pickle`, medium) with the globals it imports. Pickles inside nested pickles (multistage) are followed, sharing the T35 cap of 3 pickles deep; deeper ones are reported as not scanned. A nested pickle that imports nothing is not reported; one without a PROTO header must also reach STOP or import something critical, so text that only resembles protocol 0 is not flagged. A legacy `torch.save` file stored as data is scanned whole without a finding of its own, and a value handed to `torch.storage._load_from_bytes` is scanned once, as before (T35). Work is bounded: cheap tests on the first byte and character set clear ordinary keys and tensor bytes, at most 64 MiB is decoded from one string, and 256 MiB is decoded or read per file; a value past that budget that starts with a PROTO header is reported, not skipped. On a 302 MB checkpoint the scan takes at most 8% longer in the zip, legacy and pickled-tensor formats. All 6 T52 misses of the public-corpus benchmark are now flagged (Aegis: 229 of 230 malicious files, 3 of 21 benign, claim C37), no other file in its three corpora gets a new finding, and none of the 45 checkpoints of `benchmarks/pickle_checkpoints.py` does either. Claim C41; limit L06 now covers T53 only.
- docs/UNDETECTABLE_PAYLOADS.md: the defence against payloads no statistic can detect (L01, L04), linked from a new "Known limits" section of the README, docs/KNOWN_BYPASSES.md and docs/THREAT_MATRIX.md. A payload in the weights needs code to extract and run it, and the page lists the routes that code can take, which ones Aegis checks (pickles, GGUF chat templates, Keras and ONNX custom code, `trust_remote_code` repositories) and which it cannot (installed packages, your own scripts). It explains how to compare the SHA-256 hashes in an `aegis report-bundle` manifest with the publisher's Git LFS hash, and why quantizing the publisher's float weights yourself helps, with what that does not protect against (quantization-conditioned attacks by the publisher, arXiv 2405.18137). A new test checks that a bundle of a file with no findings records its hash, repository and revision (#87).
- Shadowed pickle callables are flagged (T51, #90). The allowlist trusts a callable by name, so ShadowPickle's Overwritten Module attack calls `collections.OrderedDict` with Python source or a shell command, which runs only where an installed package has replaced `OrderedDict` with `exec` or `os.system` and which also passes `torch.load(weights_only=True)`. Every call to an allowed global now has its arguments checked: a string that parses as Python and imports a module or calls a global the scan reports as critical is AEGIS-P015 (`source_argument`, critical), and a non-empty string or bytes as the first argument of `OrderedDict`, `defaultdict` or `dict`, which fails in a clean Python, is AEGIS-P016 (`impossible_argument`, critical). BUILD state and items added to an allowed object (SETITEM, SETITEMS, APPEND, APPENDS, ADDITEMS) are checked too, with strings inside tuples, lists and dicts; bytes are decoded by their coding line, as `exec` decodes them; names are read in NFKC form, as Python reads them; and allowed codec and conversion calls (`_codecs.decode(s, 'rot13')`, base64, hex, zlib, `bytes(s, enc)`) are computed by the scan with bounded output, so encoded source is checked. No string is skipped: a gate reads every string at about 10 ms per MiB and clears those that name nothing the check acts on, text up to 1 MiB is parsed, and a value the scan cannot compute or longer text that names a trigger is AEGIS-P017 (`source_unverified`, medium). Strings that only mention `os` or `import`, Python that calls only harmless names, and source kept as plain data are not flagged. All 25 T51 misses of the public-corpus benchmark are now flagged and no other file in its three corpora gets either finding; nor does any of 45 pickle checkpoints from 40 popular Hugging Face repositories, scanned in place over range requests by the new `benchmarks/pickle_checkpoints.py` (report in docs/pickle_checkpoints.md). Claim C38; limit L06 now covers T52 and T53 only.
- Public-corpus benchmark (`benchmarks/public_corpus.py`, report in docs/public_corpus.md, data in benchmarks/results/public_corpus.json): Aegis, picklescan 1.0.5, ModelScan 0.8.8 and Fickling 0.1.13 on 250 labelled files the Aegis team did not write (picklescan's test samples, ModelAudit's regression corpus and the ShadowPickle payloads, each pinned to a commit and checked by sha256 in benchmarks/public_corpus_manifest.json) and 16 benign rebuilds of Fickling's published bypasses (`benchmarks/public_fixtures.py`). Each tool is scored on the formats it checks. Aegis flagged 198 of 230 malicious files, picklescan 114 of 228, ModelScan 50 of 230 and Fickling 193 of 228; Aegis flagged 3 of 21 benign files (object-dtype numpy arrays, AEGIS-P008 by design). The samples are downloaded at run time and never committed. Claim C37; the results carry a detection fingerprint (`benchmarks/fingerprint.py`), so the claim goes stale when the detection code changes (#83).
- Known gaps from the public corpus, each with a benign strict-xfail rebuild, a threat-matrix row and an issue (limit L06): Python source passed to an allowed pickle callable such as `collections.OrderedDict`, ShadowPickle's Overwritten Module attack (T51, 25 of the 32 misses, #90); a pickle stored as data inside a pickle (T52, 6 misses, #91); Python source in a short safetensors metadata value (T53, 1 miss, #92).
- Research document 3 (docs/RESEARCH_V3.md): which AI, ML and LLM security issues leave a trace in files a static scanner can read, checked against primary sources where possible and marked UNVERIFIED where not. It covers model artifacts, LLM application code, agents and MCP, data and RAG, serving infrastructure, taxonomies and model-level threats, and includes a prioritised roadmap (P0 to P3) with the shared foundations it needs. Its detection ideas, false-positive estimates and priorities are analysis, not measurements; none is a claim until calibrated. Linked from the README.
- `aegis scan hf://` scans pickle checkpoints (`.bin`, `.pt`, `.pth`, `.pkl`, `.ckpt`) before download: the local pickle scan reads the remote file in place through HTTP range requests. A PyTorch zip checkpoint is read from its zip index and non-tensor entries, never its tensor storages; a legacy checkpoint only up to its storages. A file that would need more than 64 MiB, or a server that ignores Range, is reported as needing a download, never as clean. They used to be refused unread (C26, threat matrix T50).
- Wheels for every common platform: Linux on ARM64 and Alpine (musl) on x86-64 and ARM64, and Windows on x86-64 and ARM64, alongside Linux x86-64 and both macOS builds. Each is built on a runner of its own platform and smoke-tested there (`scripts/wheel_smoke.sh`: the core loads, the commands run, a clean model passes and a known payload is flagged) on every pull request as well as at release. The required `wheel` check passes only when all 8 do.
- Small float tensors are pooled in GGUF, ONNX and Keras/HDF5 files too: F32, F16 and BF16 tensors under 256 elements are checked together by dtype once the file is read, as in safetensors, so a payload split across many tiny tensors is flagged and the finding names every contributing tensor (T19b, C22). The Rust core gets `scan_small_tensor_pool`. Limit L03 is retired.
- MLX quantized weights are judged (T49, #82). The scanner unpacks MLX's U32 words as `mlx_int4` and `mlx_int8`, takes the group size from the `scales` tensor (a `scales` shape that does not fit the weight is flagged `unreadable`), and applies three rules to tensors of at least 100,000 values: whole-tensor entropy above 3.92 (4-bit) or 7.85 (8-bit) (AEGIS-T007); `mlx_group_anchor` (AEGIS-T009, high), any group without a level-0 value, which MLX's quantizer always writes; and `packed_window_entropy` (AEGIS-T008, high), the most random run of 4,096 values, above 7.93 for 8-bit. 4-bit MLX has no window limit, because random windows score within 0.01 bit of clean ones. Limits come from 20 MLX repos (plain affine, DWQ, AWQ and mixed precision; 3,072 4-bit and 325 8-bit tensors, 433 million groups), with no clean tensor flagged, and from payloads planted in 11 of them (docs/calibration.md, P3). A 1% block in a 4-bit tensor under about 400,000 values is still missed (T49b, L04, strict xfail). Claim C31 now covers MLX. The Rust core gets `max_window_entropy` and MLX group counts in the packed statistics, and `scan_safetensors` takes `packed_window_entropy_thresholds` and `mlx_group_anchor_limit`. The full calibration was re-run under the new rules (fingerprint `946193bf38c12ab1`) with the 9 new MLX repos in the lock: no new false positive, and C10 now covers 23 MLX models (0 flagged). The performance benchmark (C34) was re-run too.

### Fixed
- Taxonomy references in JSON and SARIF output use current MITRE ATLAS and OWASP IDs. `aegis/atlas.py` is regenerated from atlas-data v2026.11 (`dist/v6/ATLAS-2026.11.yaml`, 235 techniques and sub-techniques); it was pinned to data version 5.6.0, whose `dist/ATLAS.yaml` is deprecated. Two IDs Aegis printed are retired there, so tensor and header payload findings now cite AML.T0148 Embed Malicious Code in AI Artifacts instead of AML.T0018.002 Embed Malware, and the fuzzer's backdoor finding (AEGIS-B001) cites AML.T0147 Poison AI Model and AML.T0115.001 Publish Poisoned AI Artifacts: Models instead of AML.T0018.000 and AML.T0058, following the ATLAS changelog (2026.07 and 2026.11). AML.T0018.000 still exists but now means Modify AI Model Weights. AML.T0010.003 is now named Model Repository. OWASP LLM references are given in both numberings, LLM03:2025 with LLM04:2026 Supply Chain and LLM04:2025 with LLM05:2026 Data and Model Poisoning, so the findings schema moves to 1.2.0 and accepts 2026 IDs. The references are listed in docs/THREAT_MATRIX.md. No detection rule changed.
- numpy arrays pickled at protocol 5 are no longer reported: numpy pickles them through `numpy._core.numeric._frombuffer` (numpy 2) or `numpy.core.numeric._frombuffer` (numpy 1), which now join the checkpoint allowlist. `_frombuffer` only views a buffer, and numpy refuses an object dtype there. Each such array used to raise an unrecognised-global finding (AEGIS-P002, medium).
- `aegis disarm` exits `2` when it cannot write the disarmed copy (it used to exit `1`, the code for findings), and a destination it cannot write or an input it cannot read is an error message instead of a traceback. Claim C36.
- `aegis scan --output-json` to a path that cannot be written exits `2` with a message instead of a traceback.
- The TorchScript refusal tests of `aegis fuzz` read a committed TorchScript archive (`tests/data/torchscript_linear.pt`) instead of writing one at test time: PyTorch 2.16 removed `torch.jit.save` and `torch.jit.script`, so the tests failed on the newest PyTorch.
- The alert panel of the safetensors text view takes its level from the file's verdict. An overwritten tensor used to show a "CRITICAL MALWARE" badge while the verdict said SUSPICIOUS; the panel now says how many suspicious tensors show structural evidence.

## [0.2.0] - 2026-12-02

### Added
- Performance benchmark (`benchmarks/performance.py`, report in docs/performance.md, data in benchmarks/results/performance.json): wall time and memory of `aegis scan` on synthetic safetensors files from 0.27 to 4.3 GB, Rust core throughput and multi-core speedup, startup time, `aegis disarm` on 1 GiB, three real models, and the bytes `hf://` checks download from a 15.2 GB, a 121 GB GGUF and a 145 GB repository. Results carry the rules fingerprint, so claim C34 goes stale when the scan code changes. The figures RESEARCH_COMPENDIUM.md marked as not measured now cite these results.
- Detection comparison (`benchmarks/comparison.py`, report in docs/comparison.md, data in benchmarks/results/comparison.json): Aegis, picklescan 1.0.5, ModelScan 0.8.8 and Fickling 0.1.13 on the 30 benign attack samples of the test suite and 7 clean files, each tool scored only on the formats it supports and run with its optional extras. Aegis flagged 30 of 30 and no clean file; on the 23 pickle-based samples picklescan flagged 15, ModelScan 9 and Fickling 18 (Fickling also flagged a clean PyTorch checkpoint). Claim C35; its test re-runs Aegis on the corpus.
- `packed_entropy` rule (AEGIS-T007, high): measures the entropy of the unpacked values of GPTQ (4/8-bit), AWQ 4-bit, bitsandbytes 4-bit and FP8 tensors of at least 100,000 values and flags near-uniform ones. Limits are 3.60 (GPTQ int4), 3.97 (AWQ int4 and bitsandbytes 4-bit), 7.70 (GPTQ int8) and 7.20 (FP8), from calibration over 11 quantized models (P3). AWQ is reported as its own format, `awq_int4`, because its clean values run higher than GPTQ's. A payload of about 10% of a 4-bit tensor evades the rule (L04). GPTQ and AWQ tensors are judged only when the repo's quantization config sits next to the weights (T42, L04); a tensor the config declares packed that cannot be unpacked is flagged `unreadable`. The Rust core's default limits are checked against `aegis/thresholds.py`, and `aegis/packedformat.py` is part of the rules fingerprint (#32).
- Backdoor detection evaluation (`benchmarks/backdoor_eval.py`, report in docs/backdoor_eval.md, data in benchmarks/results/backdoor_eval.json): 16 CIFAR-10 models (4 clean twins, plus badnets, blended, wanet and clean_label with 3 seeds each). Of the 6 attacks that implanted (attack success rate of 80% or more), the Aegis fuzzer flagged 5 and ART Neural Cleanse flagged 6. On the 4 clean twins the fuzzer flagged all 4 and Neural Cleanse flagged none, so at the default threshold of 4.0 the fuzzer does not separate clean models from backdoored ones: T15 and T16 are now `limit` in the threat matrix, with claim L05. The benchmark restores the learning rate that ART 1.20.1 on Keras 3 zeroes between classes, without which Neural Cleanse optimised nothing. Runtimes are reported as mean and median, with slow runs listed. Sample sizes are small. No detection rule or threshold changed (#33).
- `aegis.packedformat.detect_packed_formats()` finds the packed tensors of a safetensors file (GPTQ/AWQ `qweight` with the bit width from `quantize_config.json` or `config.json`, bitsandbytes 4-bit from its `quant_state` siblings) by reading only the header and those small config files. `benchmarks/calibrate.py` uses it, downloads the two config files next to the weights, and records the packed statistics per tensor, so the `packed_entropy` limits were chosen from real clean models (#32).
- Packed-value statistics for quantized tensors (#32, PR 1): `unpack_stats(format, data, bits)` and an optional `packed_formats` argument to `scan_safetensors` read GPTQ/AWQ int32 words, bitsandbytes 4-bit bytes and FP8 E4M3 values in place from the memory map and report value entropy, per-lane entropy and per-bit-plane one-fractions on `TensorScanResult.packed`. FP8 tensors are detected from their dtype; the others need the format from the repo's config.
- Design-history banners on six older documents and tests for those banners and README/docs relative links; corrected or removed unverified research citations and figures.
- docs/KNOWN_BYPASSES.md: every known bypass and limit, with its evidence and where a fix is tracked.
- Tests of the disarm guarantee at the default width for float32, float16 and bfloat16, in
  safetensors and GGUF files: the rounded-away bits hold nothing afterwards.
- Quality gates in CI: ruff, mypy, cargo fmt and clippy, a coverage floor, diff coverage on PRs,
  a wheel smoke test, a no-PyTorch test job, Conventional Commit PR titles and a check that code
  changes come with test changes.
- Automated release workflow (.github/workflows/release.yml) building and smoke-testing abi3 wheels
  for Linux x86_64, macOS arm64, macOS x86_64 and sdist on v* tags (#36).
- Negative tests in `tests/test_claims.py` for each check in `scripts/claims.py`: out-of-date
  README claims, claims without tests, unregistered markers, duplicate IDs and execution without
  optional dependencies (#37).
- Full claims and benchmark register validation in the CI `lint` job (#37).
- Remote Hugging Face model inspection via standard-library HTTP range requests (`aegis.hub`): inspect
  safetensors headers and metadata up to a 100 MB ceiling, pin revisions to commit SHAs, refuse pickle
  downloads, and flag repositories requiring `trust_remote_code`.
- Remote GGUF header inspection and CLI command `aegis scan hf://org/repo[@revision]` with dynamic range
  buffer growth (64 MB cap), chat template injection analysis, and credential checks before downloading.
- Remote repository scanning reports formats without range inspection support (ONNX, Keras/HDF5, numpy arrays,
  archives) as uninspected (AEGIS-H008), validates JSON and SARIF 2.1.0 output schemas, and reports
  repository-level requirements (such as `trust_remote_code`) once per repository.

### Changed
- The example GitHub Action pins every action to a commit and installs Aegis-Tensor `v0.2.0` instead of `main`. The package description says what Aegis does. Tests check that the version agrees in `pyproject.toml`, `Cargo.toml`, `Cargo.lock` and `aegis/__init__.py`, that CHANGELOG.md has a dated section for it, and that the example Action stays pinned.
- `import aegis` no longer imports PyTorch: the fuzzer names load on first use (PEP 562) and `TORCH_AVAILABLE` checks only that PyTorch is installed. Importing the CLI drops from 1.13 s and 173 MB to 0.17 s and 28 MB, so every `aegis scan` starts faster. `aegis fuzz` exits `2` with a message when PyTorch is installed but cannot be imported.
- The example GitHub Action (`examples/github-actions/aegis-model-scan.yml`) also triggers on, and scans, `.gguf`, `.onnx`, `.keras` and `.h5` files; before, those were never passed to `aegis scan`. A test checks both the trigger paths and the changed-file filter (#40).
- `Cargo.lock` is committed, so release wheels build from the same pinned Rust dependencies every time, and the CI `rust` job runs with `--locked`, so a stale lockfile fails CI.
- Documentation checked against the code base: the README lists every tensor rule, every module and the current documents (design-history documents labelled); SECURITY.md states what Aegis guarantees while it checks a file; the threat matrix gives the two duplicated IDs (T34, T35 in section E) new IDs T43 and T44 and adds rows for credentials in metadata (T45) and `hf://` checks (T46, T47); RESEARCH_COMPENDIUM.md marks unmeasured performance figures as not measured and describes the bit-plane, entropy and Benford rules as implemented; TEAM_PLAN.md records the sprint outcome; CONTRIBUTING.md, DECISIONS.md and KNOWN_BYPASSES.md are brought up to date.
- `aegis fuzz` exit codes follow the `aegis scan` contract: `0` when no layer spikes, `1` when a trojan is suspected (it used to exit `0`), and `2` when the model cannot be loaded or fuzzed (it used to exit `1`). A CI job can now gate on a fuzzing result and tell an error from a detection; an `--output-json` path that cannot be written is also exit `2`. Claim C32 (#66).
- Calibration re-run from the pinned lock under the `packed_entropy` rule (rules fingerprint `746da4a5e41f8a6a`), with Qwen/Qwen3-0.6B-FP8 added as a second FP8 model: all 55 safetensors models, 14 MLX models and 14 GGUF files resolved (`unresolved: 0`). No clean packed tensor is flagged in any of the five formats (P3). C10 is claimed over 55 safetensors models: 1 of 55 (the accepted DETR tensor), 0 of 14 MLX, 0 of 14 GGUF files (#32).
- Calibration re-run from the pinned lock under the current rules: all 54 safetensors models, 14 MLX models and 14 GGUF files resolved (`unresolved: 0`), including the five that failed to download before. C10 is claimed again over the full set: 1 of 54 safetensors models (the accepted DETR tensor), 0 of 14 MLX, 0 of 14 GGUF files (#48).
- Calibration report counts each failed file separately (two failed files from one repo were collapsed into one) and names the file; `summary()` gains `unresolved_total`, which includes lock-level failures. `scripts/claims.py` now reports a problem for C10 while anything is unresolved, so a failed model can no longer shrink the claimed set unnoticed (#48).
- Calibration (`benchmarks/calibrate.py`): a download or network error now makes a repo unresolved and is shown in the report and in `summary()`; before, it was logged as skipped and the report said `unresolved: 0`. Unresolved repos are retried on every run, and "skipped" now means only that the repo has nothing to scan at the pinned revision (#48).
- float16 tensors use their own exponent-lane threshold, 7.2 (`--exponent-threshold-f16`); float32
  and bfloat16 keep 6.5. This clears the 37 float16 attention-bias false positives found in
  calibration (docs/calibration.md, P1). The low-plane floor stays at 7.5, and the one DETR tensor
  below it is recorded as an accepted false positive (P2).
- `benchmarks/disarm_impact.py` imports `torch` and `transformers` inside functions rather than at
  module level, so `scripts/claims.py` runs without PyTorch (#37).

### Fixed
- `aegis fuzz --hf-config` builds the class named in the config's `architectures` instead of failing
  with "has no attribute 'from_config'" (#58).
- `aegis fuzz` refuses an unsupported file before asking for PyTorch.
- `fuzz_model` raises a clear error when given neither an input shape nor a vocabulary size.
- The `engines` extra installs on every supported Python: Fickling 0.1.12 gets the
  `typing_extensions` it imports on Python 3.10, 3.11+ gets Fickling 0.1.13, and ModelScan is
  skipped on Python 3.13+, where it has no release. The README says which engines install where,
  how to install PyTorch and `transformers` for fuzzing, and that `--hf-config` is broken (#58) (#39).
- Research citations match their sources: EvilModel's "within 1% accuracy loss", StegoNet's
  "no service quality degradation", and a BadNets reference (arXiv:1708.06733) (#39).

### Security
- Zip entries (PyTorch checkpoints, `.npz`, plain zips) are inflated only up to 2 GiB. Before, a small deflate-bombed entry could make `aegis scan` exhaust memory. An entry over the limit is reported (`AEGIS-P014`, `decompression_limit`), and the part read is still scanned. Claim C33.
- `jinja2` must be 3.1.6 or later (was 3.1). Aegis only parses chat templates and never renders them, so the sandbox-escape fixes in 3.1.5 and 3.1.6 do not affect it, but older versions are no longer allowed.
- pyo3 upgraded from 0.23.5 to 0.30.1, past RUSTSEC-2025-0020 (buffer overflow risk in `PyString::from_object`) and RUSTSEC-2026-0177 (missing `Sync` bound on `PyCFunction::new_closure`). Aegis calls neither API directly. rustix moves to 1.1.6 (RUSTSEC-2026-0486, unsound). `cargo audit` now reports no vulnerabilities. No Rust source changed, so the rules fingerprint and claim C10 are unchanged.
- The `fuzzer` extra requires PyTorch 2.6 or later (was 2.0). Before 2.6, `torch.load(weights_only=True)`, which `aegis fuzz` uses on untrusted state dicts, could still run code from the file (CVE-2025-32434). If an older PyTorch is installed anyway, `aegis fuzz` refuses to load a non-safetensors file (exit 2) instead of calling `torch.load` on it.
- Safetensors scans pool small F32, F16 and BF16 tensors by dtype and apply the existing tensor
  rules once each pool reaches 256 elements. Findings name the contributing tensors. Small GGUF
  tensors are not pooled yet: a known limit (L03) with a strict-xfail test (#38).
- The pickle scanner no longer trusts every `torch.*` and `numpy.*` global. A pickle calling
  `torch.hub.load`, `torch.utils.cpp_extension.load_inline`, `torch.jit`, `torch.ops.load_library`,
  a nested `torch.load`, or a `numpy.testing` helper that runs code used to get no finding; these
  are now critical. Only the globals that `torch.save` and numpy files use are allowed, and any
  other `torch`/`numpy` global is reported as unrecognised.
- The pickle scanner tracks calls and their results. Calling a callable that another call built at
  runtime (for example `operator.attrgetter("system")(obj)(...)`), even through the memo, is
  critical (rule AEGIS-P013). Pickles embedded in PyTorch storages (`torch.storage._load_from_bytes`)
  are scanned too, up to a nesting limit.
- Legacy tar checkpoints: every pickle in the `storages` and `tensors` members is scanned, not only
  the first. Members are read record by record as PyTorch reads them, so raw tensor bytes are never
  parsed as opcodes; a member that cannot be read that way is reported and still scanned.
- `aegis disarm` writes its output under a temporary name and renames it only after every tensor
  was treated. Before, a failure part-way through left a file under the "disarmed" name; for GGUF
  it was a full copy in which some tensors were never disarmed, and a failure could also replace an
  earlier good output.

## [0.1.0] - not released

> **Note.** 0.1.0 was never tagged. This section records what was on `main` before the v0.2.0
> sprint started (the first commit is 2026-09-08).

### Added
- Static scanner for model checkpoint files supporting safetensors, GGUF, PyTorch pickle (.pt, .pth,
  .bin, .pkl), Keras HDF5 (.h5), and ONNX.
- Rust core engine with PyO3 bindings for tensor mantissa bit analysis, chunk entropy scanning, and
  Benford's Law distribution analysis.
- GGUF scanner verifying tensor metadata, quantized block alignment, and Jinja chat template AST
  security analysis.
- Disarm treatment (`aegis disarm`) rounding away low-order mantissa bits in safetensors and GGUF
  files to neutralize hidden steganographic payloads without PyTorch.
- Dynamic fuzzer (`aegis fuzz`) comparing activations against clean baselines at matched input
  magnitudes with sandboxed loading.
- Interactive terminal dashboard and report export.
- Standardized findings schema supporting JSON output and SARIF 2.1.0 reports for CI/CD integration.
- Claims register (`scripts/claims.py` and `docs/claims.json`) mechanically linking README claims
  to automated tests and benchmarks.
- Real-world calibration harness on popular Hugging Face models measuring per-rule false-positive
  rates.
- CLI exit-code contract: 0 clean, 1 findings above threshold, 2 unreadable file or usage error.
- Integration with optional scanning engines (Fickling and ModelScan, via `aegis/engines.py`)
  folded into the final verdict.
- Single-line verdict with a recommended next step printed after every scan (`aegis scan`).
- Leaked-credential detection in model metadata (API keys, tokens, private keys).
- `aegis report-bundle`: writes a folder for review (REPORT.md, findings.json, manifest.json with hashes and source); never sends anything and never copies the model file.
- `aegis doctor`: check the runtime environment and report which optional capabilities are available.

### Security
- Static pickle opcode scanner simulating Python pickle stack and memo, detecting dangerous
  globals, and resyncing past malformed bytes without executing code.
- Clamping of disarm low-bit widths to per-dtype safe maximums (float32 16 bits, float16 4 bits,
  bfloat16 2 bits) and strict refusal of exponent bits.
- Automated sandbox enforcement on Linux (`unshare -rn`) and macOS (`sandbox-exec`) for untrusted code execution during fuzzing.
