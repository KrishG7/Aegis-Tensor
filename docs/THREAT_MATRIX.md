# Threat Matrix

What Aegis-Tensor detects, where it points, and what it can treat. Each in-scope row
is backed by a test in `tests/test_threat_matrix.py`. Out-of-scope rows are listed
so their absence is a decision, not an oversight.

## Threat model

**Attacker:** anyone who can publish or modify a model file (uploader, compromised account or
mirror, insider), with full knowledge of Aegis's rules.
**Victim:** a user who downloads and runs open-weight models locally.

Two consequences:

- **The attacker knows the thresholds.** The code is public, so a payload can be tuned to sit
  just under any statistical threshold. Detection is therefore not the safety net. `aegis disarm`
  is the recommended treatment for every file in a format it supports, including files with no
  findings, because it removes low-order-bit payloads whether or not they were detected. "No
  known findings" means only that nothing known was found.
- **Victims mostly run GGUF.** Local runtimes (Ollama, LM Studio, llama.cpp) load GGUF; Mac users
  also pull MLX models, which are safetensors. GGUF metadata carries its own code-execution route
  through Jinja chat templates (T26).

**Scope rule.** Aegis answers one question: is this model file safe to load and run? Checks that
take a model file as input are built in, or run as optional engines inside the Aegis verdict.
Checks that need a running application are out of scope (section F).

**Status key:** `tested` = covered by a passing test · `gap` = a known, strict-xfail
test documents it · `limit` = detected only in part, with the limit stated · `out` = out of scope.

**Treatments:** `disarm` = `aegis disarm` rounds away low mantissa bits · `strip` =
`aegis disarm --strip-metadata` (removes the flagged metadata values, keeps every other key) · `quarantine` = the tensor must come from another source ·
`refuse` = do not load the file.

## A. Model artifact: tensor data

| ID | Threat | Precedent | Detected by | Pinpoints | Treatment | Status |
|---|---|---|---|---|---|---|
| T01 | Structured payload in low mantissa bits (text or code) | [EvilModel](https://doi.org/10.1109/ISCC53001.2021.9631425), [StegoNet](https://doi.org/10.1145/3427228.3427268) (LSB) | Low-bit plane entropy < 7.5 | Tensor name | `disarm` | tested |
| T02 | Random payload in low mantissa bits | MaleficNet-style encrypted payloads | Not statically separable from trained weights | — | `disarm` (removes it) | limit |
| T03 | Whole tensor overwritten with random bytes | Naive encrypted-blob injection | Sign/exponent lane entropy > 6.5 (float32, bfloat16) or > 7.2 (float16), pooled entropy | Tensor name | `quarantine` | tested |
| T04 | Partial overwrite (about 1% of floats) | Targeted tampering | Out-of-range fraction > 0.1% | Tensor name + fraction | `quarantine` | tested |
| T08 | Clean model | — | No finding on any channel | — | — | tested (no false positives) |
| T17 | NaN / Inf injection | Inference-breaking tampering | Out-of-range fraction | Tensor name | `quarantine` | tested |
| T19 | Payload split across small safetensors tensors | Evasion of the sample floor | Per-dtype pooled sign/exponent lane and out-of-range rules at 256 combined elements | Names of all contributing tensors | `quarantine` | tested |
| T19b | Payload split across small GGUF, ONNX or Keras/HDF5 tensors | Evasion of the sample floor | The same per-dtype pooling as T19, after the file is read (`test_t19_payload_split_into_tiny_tensors_of_other_formats_is_flagged`, C22) | Names of all contributing tensors | `quarantine` | tested |
| T37 | Payload replacing a GPTQ or AWQ int4 `qweight` tensor | Random words in packed weights | Entropy of the unpacked 4-bit values above 3.60 (GPTQ) or 3.97 (AWQ) (`packed_entropy`, AEGIS-T007; C31, `test_payload_in_packed_tensor_is_flagged`) | Tensor name | `quarantine` | tested |
| T38 | Payload replacing a GPTQ int8 tensor | Random words in packed weights | Unpacked 8-bit value entropy above 7.70 (C31) | Tensor name | `quarantine` | tested |
| T39 | Payload replacing a bitsandbytes 4-bit weight | Random bytes in packed nibbles | Unpacked 4-bit value entropy above 3.97 (C31) | Tensor name | `quarantine` | tested |
| T40 | Payload replacing an FP8 E4M3 weight | Random bytes in an FP8 tensor | Entropy of the FP8 bytes above 7.20 (C31) | Tensor name | `quarantine` | tested |
| T41 | Small payload (about 10%) in a packed 4-bit tensor | Partial overwrite stays under the threshold | Not detected: the entropy is measured over the whole tensor (L04, `test_t41_small_payload_in_packed_tensor_is_flagged`, strict xfail). A GPTQ int4 tensor is flagged from about 20 to 30% overwritten | — | `quarantine` | gap |
| T42 | Payload in a packed tensor whose format Aegis cannot judge | No `quantize_config.json`/`config.json` next to the weights, or a width without a calibrated limit (2- or 3-bit GPTQ, 2- or 8-bit AWQ) | Not judged by the packed rule; a half-overwritten tensor raises no finding (L04, `test_t42_half_overwritten_packed_tensor_without_a_calibrated_format_is_flagged`, strict xfail). A whole-tensor payload is still caught by the pooled-entropy rule | — | `quarantine` | gap |
| T49 | Payload in an MLX quantized weight | mlx-community 4- and 8-bit models (plain affine, DWQ, AWQ, mixed): `weight` is U32 words of packed values with `scales` and `biases` siblings and `quantization` in config.json | Unpacked as `mlx_int4`/`mlx_int8`. Whole-tensor entropy above 3.92 (4-bit) or 7.85 (8-bit) (AEGIS-T007); any group of values without a level-0 value (`mlx_group_anchor`, AEGIS-T009); for 8-bit, a 4,096-value window above 7.93 (`packed_window_entropy`, AEGIS-T008) (C31, `test_t49_half_overwritten_mlx_quantized_weight_is_flagged`, `test_t49_one_percent_payload_in_an_mlx_int4_weight_is_flagged_by_the_group_anchor_rule`) | Tensor name + measured value | `quarantine` | tested |
| T49b | Small payload (about 1%, one block) in a 4-bit MLX tensor under about 400,000 values | Partial overwrite of a small layer | Not detected: the block covers a few dozen groups, a random group keeps a 0 about 98% of the time, and 4-bit MLX has no window limit (L04, `test_t49_one_percent_payload_in_a_small_mlx_int4_weight_is_flagged`, strict xfail). 122 of 1,822 calibrated 4-bit tensors were in this range | — | `quarantine` | gap |

Known limits: the lane rule and the out-of-range rule assume trained weights stay below
1e4 in magnitude. Tensors with genuinely larger values need a per-model threshold. Partial
overwrites under about 1% of floats can evade the lane rule, but the out-of-range rule
catches them.

## B. Model artifact: container and header

| ID | Threat | Precedent | Detected by | Pinpoints | Treatment | Status |
|---|---|---|---|---|---|---|
| T05 | Payload in `__metadata__` | Container-level smuggling | Metadata value > 1 KiB or total > 4 KiB | Metadata key | `strip` | tested |
| T53 | Python source in a short `__metadata__` value, run by a script that evals it | ModelAudit regression corpus (`malicious_import.safetensors`) | Every value within the T05 size limit is parsed as Python (never run): as written, decoded from base64 or hex (bytes decoded as `exec` decodes them), and each string inside a JSON value. Source that imports a dangerous module, calls or passes a global the pickle scan reports as critical (also through import or assignment aliases), or reaches code through interpreter attributes (`__subclasses__`, `__globals__`, `__builtins__`) or `globals()`/`locals()`/`vars()` is AEGIS-H009; `import torch` and other harmless imports are not. Longer values are already T05 findings. Identical values are read once; past 4,096 distinct values the rest are reported as not read (AEGIS-H010). No finding on real metadata (docs/safetensors_metadata.md) (C39, `test_t53_python_source_in_safetensors_metadata_is_flagged`, tests/test_metadata_source.py) | Metadata key and the start of the source | `strip` | tested |
| T06 | Bit channel in header whitespace | Covert channel | More than 16 bytes of unexplained slack | Header | `strip` | tested |
| T07 | Oversized tensor name | Covert channel | Name > 256 bytes | Tensor name | `quarantine` | tested |
| T09 | Truncated or corrupt file | Parser confusion | Library rejects; scan fails loudly | File | `refuse` | tested |
| T45 | Credential (API key, token or private key) left in safetensors or GGUF metadata | Accidental leak by the publisher | Known credential patterns in metadata values; shown masked (C18, `test_leaked_token_in_metadata_is_reported_masked`) | Metadata key | inspect | tested |

The safetensors library itself rejects trailing bytes and overlapping offsets. Both were
probed and confirmed.

## C. Model artifact: pickle containers (.pt, .pth, .bin, .pkl)

| ID | Threat | Precedent | Detected by | Pinpoints | Treatment | Status |
|---|---|---|---|---|---|---|
| T10 | Code execution via imported `os`/`posix` callable | Pickle RCE; nullifAI (Hugging Face, Feb 2025) | Opcode scan against allowlist | Global name | `refuse` | tested |
| T11 | `builtins.eval` / `exec` / `__import__` | Pickle RCE | Opcode scan | Global name | `refuse` | tested |
| T34 | A torch or numpy function that runs code: `torch.hub.load`, `torch.utils.cpp_extension.load_inline`, `torch.jit`, `torch.ops.load_library`, nested `torch.load`, `numpy.testing` helpers that exec | Allowlist bypass: scanners that trust every `torch.*` or `numpy.*` global | Exact allowlist of the globals checkpoints use; these entry points are critical, any other `torch`/`numpy` global is unrecognised | Global name | `refuse` | tested |
| T12 | Malformed pickle, payload before or after the broken region | nullifAI broken-pickle evasion | Scan resyncs past malformed bytes and reports every global | Entry and byte offset | `refuse` | tested |
| T13 | Loading an unsafe pickle through `aegis fuzz` | Loader-side RCE | `weights_only=True` by default; payload never runs | — | `refuse` | tested |
| T20 | Callable assembled from memoized strings (MEMOIZE/PUT then GET then STACK_GLOBAL) | Scanner evasion | Static stack and memo simulation | Byte offset | `refuse` | tested |
| T35 | Callable built at runtime and then called (the result of one REDUCE called by another), or a payload inside a pickle embedded in a torch storage (`torch.storage._load_from_bytes`) | Scanner evasion: no dangerous name is ever imported | Calls and their results are tracked symbolically, through the memo; embedded storage bytes are scanned as files, up to a nesting limit | Call chain and byte offset | `refuse` | tested |
| T36 | Payload in a later pickle of a legacy tar `storages` or `tensors` member | Scanner evasion: only the first pickle of each member was read | Each member is walked record by record as torch reads it, skipping raw data by its stated size; a member that cannot be walked is reported and still scanned | Member and byte offset | `refuse` | tested |
| T21 | Pickle renamed to another extension | Scanner evasion | Routing by magic bytes, not extension | File | `refuse` | tested |
| T22 | Checkpoint repackaged as 7z | nullifAI | 7z flagged; contents scanned with py7zr | Archive entry and offset | `refuse` | tested |
| T23 | Zip entry with encryption flag set, bad CRC, or damaged central directory | Breaks Python zip readers while PyTorch still loads | Entries read from local headers; tampering reported | Archive entry | `refuse` | tested |
| T48 | Decompression bomb: a small deflated zip entry (`.pt`, `.npz`, zip) that inflates to many gigabytes | Denial of service against the scanner | Each entry inflates to at most 2 GiB; the rest is not read (C33, `test_deflate_bomb_entry_is_capped_reported_and_its_start_still_scanned`) | Archive entry | inspect | tested |
| T58 | Payload in a compressed pickle: zlib, gzip, bz2, xz or lzma (`joblib.dump(..., compress=...)`, `pandas.to_pickle`, `pickle.load(gzip.open(...))`), joblib's legacy `ZF` files, concatenated streams, compression inside compression, compressed tar and zip archives | ModelAudit and the P0 research (a compressed `os.system` pickle was reported only as an unrecognised format) | Recognised by its bytes (header, then a decompression check); decompressed with the per-file budget and scanned like any other pickle; findings name the layer, such as `model.joblib[gzip]@12` (C44, `test_t58_payload_in_a_compressed_pickle_is_critical`, tests/test_pickle_compressed.py) | Compressed layer and byte offset | `refuse` | tested |
| T59 | Compressed pickle that cannot be read whole: a decompression bomb (bz2 expands far more than 1000:1), thousands of concatenated streams, a truncated or damaged stream, trailing bytes, deep nesting, or lz4, which the standard library cannot read | Denial of service against the scanner, and scanner evasion by stopping it early | 2 GiB decompressed per file, shared by every layer, input read in chunks, at most 1,024 streams per layer and 3 layers; each stop is reported (AEGIS-P014 or P011) and the part read is still scanned; lz4 is AEGIS-P022 (C45, `test_t59_compressed_pickle_that_cannot_be_read_whole_is_reported`) | Compressed layer | inspect | tested |
| T60 | numpy arrays in a joblib file: joblib writes each array's raw bytes inside the pickle stream, after the BUILD of a `NumpyArrayWrapper` | Scanner noise and evasion: read as opcodes, array bytes raised malformed, unresolved and copyreg findings on clean files and used up the resync limit before a payload after them | The wrapper's state (shape, dtype, padding) sizes the array, which is skipped as joblib skips it; an object array is scanned as a nested pickle; the skipped bytes are also scanned as `pickle.load` reads them; a state that cannot be read or does not fit the file is not skipped, and the wrapper is then reported (C46, `test_t60_payload_after_a_joblib_array_is_found_and_clean_arrays_are_not_flagged`, tests/test_pickle_joblib_arrays.py) | Array and byte offset | `refuse` | tested |
| T24 | Object-dtype numpy array (`.npy`/`.npz`) carrying a pickle | Pickle smuggling | Header parsed; object payload scanned | Array and offset | `refuse` | tested |
| T25 | Unrecognised container format | Scanner evasion | Unknown format is a finding; leading bytes still opcode-scanned | File | inspect | tested |
| T51 | Python source or a shell command handed as data to an allowed callable (`collections.OrderedDict("import os\nos.system(...)")`, `collections.OrderedDict("ls -la")`), as an argument, BUILD state or added item, plain or encoded (rot13, base64, hex, zlib, `# coding: utf-7`), raw or inside a PyTorch checkpoint | ShadowPickle "Overwritten Module" attack (arXiv 2607.17503): a separate package replaces `OrderedDict` with `exec` or `os.system`; also passes `torch.load(weights_only=True)` | Every value handed to an allowed global is checked: a gate reads every string (NFKC, about 10 ms per MiB) and clears those that name nothing the check acts on; the rest, up to 1 MiB, are parsed: an import or a call to a global the scan reports as critical is AEGIS-P015. Bytes are decoded as `exec` decodes them; allowed codec and conversion calls are computed by the scan with bounded output. A non-empty string or bytes as the first argument of `OrderedDict`, `defaultdict` or `dict` is AEGIS-P016. A value the scan cannot compute, or longer text that names a trigger, is AEGIS-P017 (unverified) (C38, `test_t51_python_source_passed_to_an_allowlisted_callable_is_flagged`, tests/test_pickle_shadowed_callable.py) | Callable, byte offset and the start of the string | `refuse` | tested |
| T52 | A pickle stored as plain data inside a pickle: a bytes value, or a string that holds it as latin-1 text, base64 (standard, URL-safe or line-wrapped) or hex, encoded up to three times, or computed by an allowed codec call; pickles nested in such pickles (multistage) | ModelAudit regression corpus (`nested_pickle_*.pkl`, `decode_exec_chain.pkl`, `malicious_model_realistic.pkl`) | Every string and bytes value the pickle builds is read; one that is, or decodes to, a pickle that imports a global is scanned as a pickle. Its findings are reported at the outer location (a dangerous import is critical) and the nested pickle itself is AEGIS-P018 (medium). A nested pickle that imports nothing is not reported, and one without a PROTO header must also reach STOP or import something critical. A legacy torch.save file stored as data is scanned whole without a finding of its own, and a value handed to `torch.storage._load_from_bytes` is left to T35. Nesting shares T35's cap of 3 pickles; at most 64 MiB is decoded from one string and 256 MiB decoded or read per file, and a value past the budget that starts with a PROTO header is reported, not skipped (C41, `test_t52_pickle_stored_as_data_inside_a_pickle_is_flagged`, tests/test_pickle_nested_data.py) | Byte offset of the value, then of the opcode in the nested pickle | `refuse` | tested |
| T61 | Python function pickled as bytecode (dill, cloudpickle, `types.CodeType`, `marshal.loads`): code that runs once the function is called, such as a pipeline step | dill and cloudpickle pickle functions by value; sklearn pipelines with lambdas | Each code object is read without loading: the names it uses and the strings it holds. AEGIS-P025 is critical when the names include a dangerous module or builtin, an interpreter escape (`__builtins__`, `__subclasses__`) or the parts of a dangerous global (`torch`, `load`), or cannot be read; high otherwise. dill's `_eval_repr` and `_getattr` evaluate strings and are critical; `_import_module` and cloudpickle's `subimport` are critical for a dangerous module, `_get_attr` for a dangerous builtin or attribute (C47, C48, `test_t61_pickled_bytecode_that_names_os_is_critical_and_located`, tests/test_pickle_dill_cloudpickle.py) | Code object, its names and strings | `refuse` | tested |
| T62 | A file opened by name when a pickle loads, created, truncated or overwritten with stored contents | dill `_create_filehandle` (file mode writes the pickled contents) | AEGIS-P026: high for a file opened for reading, critical when it is written (a write mode, dill's file mode, or a mode the scan cannot read) (C48, `test_t62_file_opened_for_writing_when_a_pickle_loads_is_critical`) | File name and mode | `refuse` | tested |

## D. Behavioural backdoors (sleeper and trigger)

| ID | Threat | Precedent | Detected by | Pinpoints | Treatment | Status |
|---|---|---|---|---|---|---|
| T14 | TorchScript model cannot be inspected | Tooling gap | Refused with explanation | — | — | tested |
| T15 | Trigger-activated amplification (magnitude-keyed) | BadNets, trojaning attacks | Magnitude-matched activation ratio | Layer | `inspect` only | limit |
| T16 | Clean network false alarm at any input scale | Tooling risk | Must stay below threshold | — | — | limit |

**Measured limit of T15 and T16 (L05).** The tests behind these rows use small hand-built
networks. On trained CIFAR-10 CNNs ([backdoor_eval.md](backdoor_eval.md)), at the default
threshold of 4.0, the fuzzer flagged 4 of 4 clean models (spike ratios 7.0 to 13.3) and 5 of 6
implanted backdoors (spike ratios 2.4 to 8.2). The two ranges overlap, so a flag is not evidence
of a backdoor, and T16's "no false alarm" holds only for the networks its test builds. On the same
models ART Neural Cleanse flagged 0 of 4 clean models and 6 of 6 implanted backdoors.

Treatment for T15 is detection and localisation only. This tool does not yet prune or
retrain a trojaned layer. Triggers that do not act on activation magnitude, such as
semantic or token-level triggers, are not covered by the fuzzer's trigger families.

## E. Other model formats (GGUF, Keras, ONNX, NeMo and Hydra configs)

Tensor statistics for these formats come from the same Rust rules as safetensors (`scan_tensor_bytes`).

| ID | Threat | Precedent | Detected by | Pinpoints | Treatment | Status |
|---|---|---|---|---|---|---|
| T26 | Jinja template injection in a GGUF chat template | CVE-2024-34359 (llama-cpp-python) | Template parsed with Jinja's parser; every attribute and item lookup must be a harmless literal or user data | Metadata key + line | `refuse` | tested |
| T43 | Template injection written to evade the check: names built at render time, hidden in variables, namespaces or macro arguments, reached through `attr`/`map`/`str.format`, or taken from `eos_token` | Attacker who knows the rules | Lookup keys traced through assignments; names built from template literals or model-supplied variables are flagged | Metadata key + line | `refuse` | tested |
| T44 | Template that loads other templates or does not parse | Analysis evasion | Reported as unverifiable | Metadata key | inspect | tested |
| T27 | Overwritten float tensor in a GGUF file | Weight steganography | Tensor rules on F32/F16/BF16/F64 tensors | Tensor name | `quarantine` | tested |
| T28 | Malformed or truncated GGUF | Parser confusion | Bounds-checked parse; reported as a finding | File | inspect | tested |
| T29 | Keras `Lambda` layer carrying Python bytecode | Keras code execution on load without safe_mode | Config JSON walk | Layer name | `refuse` | tested |
| T30 | Keras custom object from a third-party module | Code execution through imports | `module` / `registered_name` outside Keras | Layer name | inspect | tested |
| T31 | ONNX external data path leaving the model directory | Arbitrary file read by the loader | Absolute, `..` or `~` locations | Initializer | `refuse` | tested |
| T32 | ONNX custom operator domain | Native code via a custom-op library | Node domain outside the standard ONNX domains | Node | inspect | tested |
| T33 | Overwritten tensor in ONNX initializers or Keras/HDF5 weights | Weight steganography | Tensor rules | Tensor name | `quarantine` | tested |
| T63 | Config target that runs code: a Hydra or OmegaConf `_target_` (or NeMo's `cls`/`target` with `params`, or a top-level `target`) naming a dangerous callable, in a `.nemo` archive's `model_config.yaml` or a JSON config | CVE-2025-23304 (NeMo < 2.3.2), CVE-2026-22584 (Uni2TS <= 1.2.0); Unit 42's evasions of Hydra's blocklist (`enum.bltns.eval`, `nemo.core.classes.common.os.system`) | The config is read with the safe YAML reader (K11) or the JSON parser, never built; each target is judged with the pickle scan's tables, attribute walks through a module to a dangerous name, and Hydra helpers (`hydra.utils.instantiate`, `call`, `get_method`, `get_object`): AEGIS-I001. YAML, YML and JSON members of uncompressed and gzipped tars, and standalone JSON files (C49, `test_t63_nemo_config_target_that_runs_code_is_critical`, tests/test_configscan.py) | Archive member and config key | `refuse` | tested |
| T64 | Config target outside the allowlist | Third-party class built at load time | Prefixes NeMo's `safe_instantiate` allows, plus `uni2ts.` and NVIDIA's `nemo_aligner.`: anything else is AEGIS-I002 (C50, `test_t64_config_target_outside_the_allowlist_is_reported`) | Archive member and config key | inspect | tested |
| T65 | Config target the scan cannot judge | Analysis evasion | `${}` interpolation, a target that is not a string or not a dotted name, a duplicate key, a `!!python/` tag, or a config not read whole (unparseable, or past the reader's size, depth or node limits), whose text is searched for target keys: AEGIS-I003 (C50, `test_t65_config_target_the_scan_cannot_resolve_is_reported`) | Archive member and config key | inspect | tested |
| T75 | Real submodule of an allowed package named like a dangerous module, such as Lightning's `lightning.pytorch.strategies.launchers.multiprocessing` or Megatron's `megatron.core.inference.engines.dynamic.requests` | Scanner noise: the T63 rule on a dangerous later part would flag real classes as attacks | An inventory of the published wheels of every package an allowed prefix comes from, read in place without importing anything (`benchmarks/module_inventory.py`, docs/module_inventory.md), lists the classes and functions each such module defines in its own source; each was reviewed. Only those exact names are cleared (REAL_TARGETS); what the module imports (`...multiprocessing.os.system`, `...multiprocessing.Process`), a method of a cleared class, and any path no release has stay AEGIS-I001. NeMo's `PickleArtifact`, which loads a cloudpickle file, is critical with that reason (`test_t75_real_submodule_named_like_a_dangerous_module_is_not_an_attack`, tests/test_configscan.py) | Archive member and config key | none | tested |

Limits:
- Quantized GGUF tensors (Q4/Q5/Q8/K-quants) are packed blocks, so the float rules do not apply to them and they are skipped.
- ONNX files are recognised by the `.onnx` extension plus their protobuf header, because ONNX has no magic number.
- Template checks parse the template and never render it. They are conservative: a lookup key built from template literals is flagged even when the result is harmless. Runtimes that render with their own engine (llama.cpp's C++ Jinja implementation, Ollama's Go templates) are not exposed to Python escapes, but a file is judged by the most permissive loader that might open it.

## G. Before download (`aegis scan hf://`)

Headers, metadata and pickles are read with HTTP range requests. Tensor data is inspected remotely
only with `--weights full` (every byte, judged as a local scan judges it) or `--weights sample`
(slices of each float tensor) (KNOWN_BYPASSES, "Scanning before download").

| ID | Threat | Precedent | Detected by | Pinpoints | Treatment | Status |
|---|---|---|---|---|---|---|
| T46 | Repository that needs `trust_remote_code=True` (custom Python code or `auto_map`) | Code execution when the model is loaded with transformers | Python files in the repository, or `auto_map` in the model config the Hub API reports, checked once per repository (C30, `test_cli_hf_scan_trust_remote_code_once_per_repo`) | Repository | inspect | tested |
| T50 | Code-execution payload in a remote pickle checkpoint, found before download | Malicious `pytorch_model.bin` uploads to model hubs | The local pickle scan reads the remote file in place through range requests; tensor storages are not fetched (C26, `test_payload_in_a_remote_zip_checkpoint_is_found_without_fetching_its_storages`) | Pickle offset | `refuse` | tested |
| T47 | Jinja template injection in a remote GGUF, found before download | CVE-2024-34359 | GGUF header fetched with growing range requests up to 64 MB, then the T26 checks (C27, `test_gguf_template_injection_found_from_header_only`) | Metadata key | `refuse` | tested |
| T70 | Model folder containing hidden directories (`.git`, `.cache`), dotfiles, symlinks leaving the folder, symlink loops, special files, oversized or unreadable entries | Evading scanners via directories, symlinks or silent skips | Iterative symlink-safe walker (`aegis/repofiles.py`) reports every unscanned entry as `AEGIS-X004` (medium); unreadable entries exit `2` even with `--fail-on critical` (C54, `test_t70_folder_scan_reports_unscanned_hidden_and_symlink_entries`) | Relative path | inspect | tested |
| T71 | Small remote repo text files (`config.json`, `tokenizer_config.json`, `tokenizer.json`, `chat_template.jinja`, `additional_chat_templates/*`, `MLmodel`, `*.yaml`) over `hf://`, including files past the fetch cap | Attacks in non-weight repo files; oversized text skipping | Whole-file fetch up to `MAX_REPO_TEXT_BYTES` (16 MiB) routed through `check_repo_text_file`; files past the cap are `AEGIS-X005` (medium), never silently skipped (C55, `test_t71_remote_text_file_past_cap_is_reported_and_yaml_checked`) | File path | inspect | tested |
| T73 | Tampered `tokenizer.json` where a token string is edited without updating merges, `added_tokens` disagrees with `model.vocab`, or a vocab token carries a URL, shell command, or JSON tool-call key | HiddenLayer tokenizer tampering (May 2026) | `aegis/tokenscan.py` via K16's `REPO_FILE_CHECKS`: `AEGIS-V001` (`bpe_merge_inconsistent`, high, quarantine), `AEGIS-V002` (`added_token_mismatch`, medium), `AEGIS-V003` (`token_payload_string`, medium); 0 FP on 22 real HF tokenizers including SentencePiece-converted models (C57, `test_t73_tampered_tokenizer_breaks_bpe_merges_and_flags_mismatches`) | `model.merges` / `added_tokens` / `model.vocab` | `quarantine` | tested |
| T74 | Consistent rewrite of both `model.vocab` and `model.merges` in `tokenizer.json` | Adaptive tokenizer tampering | Not detected by merge membership consistency alone because every merge remains valid against the rewritten vocabulary (C58, strict xfail `test_t74_consistent_merge_rewrite_is_a_documented_gap`) | `tokenizer.json` | inspect / hash check | gap |
| T54 | Payload in the tensor data of a remote safetensors file, found before download | The T01, T03, T04 and packed-tensor payloads in a hub upload | `--weights full`: every tensor byte read with parallel range requests and judged by the local Rust scan (packed rules with the repo's quantization config, small tensors pooled as in T19), so the findings are a local scan's; a byte not read, too little disk to stage it, or a layout a local scan refuses is AEGIS-H007 (C40, `test_full_scan_reads_every_tensor_byte_once_and_matches_the_local_scan`, tests/test_hub_weights.py). `--weights sample`: four 64 KiB slices of every float32, float16 and bfloat16 tensor (the first at its start, the others at random offsets; a small tensor whole) (C40, `test_t54_overwritten_tensor_in_a_remote_file_is_found_by_the_sampled_scan`) | Tensor name + fraction read | `quarantine` | tested |
| T55 | Payload in a remote tensor between the sampled slices | A small block placed away from the start of a large tensor | `--weights full` reads every byte and flags it, as the local scan does (C40, `test_full_scan_finds_a_payload_between_the_sampled_slices`). `--weights sample` does not: 64 KiB of random values in a 4 MiB tensor, outside the slices read, raises no finding, so a partial sample is NO KNOWN FINDINGS IN SAMPLE and the report gives the fraction of each tensor read; packed, quantized and integer tensors are not sampled, and GGUF weights are not read remotely (L07, `test_t55_payload_between_sampled_slices_is_flagged`, strict xfail) | Tensor name | `--weights full`, or download and scan | tested (full); gap (sample) |

## F. Out of scope for a weights-and-container scanner

| Threat | Why out of scope | Where to address it |
|---|---|---|
| Data poisoning | Needs the training data and pipeline | Data provenance and training-pipeline controls |
| Adversarial examples at inference | Needs runtime inputs and a threat model per use case | Adversarial robustness testing against the deployed model |
| Membership inference, model extraction | Needs query access and privacy analysis | Query rate limits, differential privacy |
| Prompt injection, jailbreaks, insecure output handling (LLM apps) | A property of the deployed application, not the weights | Test the running app with a red-teaming tool such as garak or PyRIT |
| Supply-chain identity (who published the model) | Needs signing infrastructure, not file analysis | Model signing and provenance attestation |

## Known gaps, in priority order

Every known bypass and limit, with its evidence, is listed in [KNOWN_BYPASSES.md](KNOWN_BYPASSES.md).

1. **Calibration findings** (docs/calibration.md: 34,353 tensors across 55 safetensors, 23 MLX and 14 GGUF models).
   - At default thresholds, 1 of 55 safetensors models (1.8%) raises a false positive: one DETR weight with structured low bits, recorded as accepted (P2).
   - The float16 bias-vector false positives were fixed with a float16 exponent-lane threshold of 7.2 (P1).
   - Payloads inside **packed quantized tensors** (GPTQ/AWQ int32, bitsandbytes 4-bit uint8, FP8) are covered by the packed-entropy rule (T37 to T40, P3). The AWQ and bitsandbytes 4-bit limits sit only 0.06 and 0.08 bits above clean models (for NF4 this is inherent: its levels are chosen so clean weights fill all 16 evenly). A payload of about 10% of a tensor evades the rule (T41, L04). Without the repo's quantization config, and for 2- or 3-bit GPTQ and 2- or 8-bit AWQ, the rule does not run (T42). MLX 4- and 8-bit weights are judged by the whole-tensor, group-anchor and (8-bit) window rules; a 1% block in a small 4-bit MLX tensor evades them (T49b, L04).
   - Models over 3 GB were not calibrated.
2. **Trojan detection and treatment.** The T15 detector raises false alarms on trained CNNs (L05), and
   there's no fine-prune or retrain step.
3. **Random low-bit payloads** (T02) are not detectable statically. Only the removal treatment works.
   [UNDETECTABLE_PAYLOADS.md](UNDETECTABLE_PAYLOADS.md) covers the other defences against payloads no
   statistic can detect.

## Precedents

EvilModel and StegoNet have been checked against their publication records and abstracts. The
EvilModel preprint is arXiv:2107.08590 (not arXiv:2107.08415); the conference paper is in the
2021 IEEE Symposium on Computers and Communications (ISCC). StegoNet is the ACSAC 2020 paper,
pp. 928–938, DOI 10.1145/3427228.3427268. The specific results cited in the compendium are
limited to those stated in the papers' abstracts. MalDNet (Kim et al., 2022) could not be located
and is no longer cited. BadNets is Gu, Dolan-Gavitt and Garg, arXiv:1708.06733 (2017).

- [EvilModel](https://doi.org/10.1109/ISCC53001.2021.9631425) and
  [StegoNet](https://doi.org/10.1145/3427228.3427268) for LSB embedding in weights.
- MaleficNet (arXiv 2403.03593) for spread-spectrum payloads.
- ReversingLabs report on nullifAI (Feb 2025) for broken-pickle evasion of picklescan.
- [BadNets](https://arxiv.org/abs/1708.06733) (2017) and trojaning attacks for trigger-based backdoors.
- Anthropic, "Sleeper Agents" (2024), and the linear defection probes that followed.
- Goldwasser et al. (FOCS 2022) on undetectable backdoors, and the STOC 2025 oblivious-defense follow-up.

Coverage here is mapped to the public threat categories in MITRE ATLAS and the OWASP LLM
Top 10. Those frameworks list the full threat landscape, including out-of-scope items.

Every finding carries these references (`aegis/findings.py`). ATLAS IDs come from the pinned
release in `aegis/atlas.py`, currently atlas-data v2026.11, and OWASP LLM entries are given in
both the 2025 and the 2026 numbering:

| Findings | MITRE ATLAS | OWASP |
|---|---|---|
| Payload in tensor values or the header (AEGIS-T, H001 to H003) | AML.T0148 Embed Malicious Code in AI Artifacts; AML.T0010.003 Model Repository | ML06:2023; LLM03:2025, LLM04:2026 Supply Chain |
| File that runs code when loaded (AEGIS-P, G, K, X, F, E) | AML.T0011.000 Unsafe AI Artifacts; AML.T0010.003 | ML06:2023; LLM03:2025, LLM04:2026 |
| Repository checks before download (AEGIS-H004 to H008) | AML.T0010.003 | ML06:2023; LLM03:2025, LLM04:2026 |
| Trojaned model found by fuzzing (AEGIS-B001) | AML.T0147 Poison AI Model; AML.T0115.001 Publish Poisoned AI Artifacts: Models | ML10:2023; LLM04:2025, LLM05:2026 Data and Model Poisoning |
