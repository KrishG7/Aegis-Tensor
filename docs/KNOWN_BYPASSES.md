# Known Bypasses and Limits

What Aegis does not catch, stated plainly, so "no known findings" is read correctly. Each entry
names the threat class, what Aegis does about it today, the evidence, and where a fix is tracked.
Rows refer to [docs/THREAT_MATRIX.md](THREAT_MATRIX.md).

This page lists only classes that are already public in this repository. **A new bypass is a
security report: use private vulnerability reporting ([SECURITY.md](../SECURITY.md)), not an issue
or a pull request.** It is added here once a fix or a documented limit is released.

The attacker is assumed to know every rule and threshold. That is why `aegis disarm` is the
recommended treatment for every supported file, including files with no findings.

Some payloads cannot be found by any static test. [UNDETECTABLE_PAYLOADS.md](UNDETECTABLE_PAYLOADS.md)
says what protects you from them: the code that would extract them has to arrive through a route
Aegis checks, file hashes show whether a file is the publisher's, and quantizing the publisher's
float weights yourself removes a third party from the chain.

## Tensor data

| Class | What Aegis does | Evidence | Tracked in |
|---|---|---|---|
| Random-looking payload in the lowest mantissa bits (T02) | Not detectable by any static statistic. `aegis disarm` removes it: at the default width the rounded-away bits are zero afterwards, and the payload can move a kept value by at most one rounding step | `test_t02_random_lsb_payload_is_a_documented_blind_spot_and_disarm_removes_it`, `test_default_width_leaves_nothing_of_a_low_bit_payload`, `test_files_disarmed_at_the_default_width_keep_no_low_bit_payload` (claims L01, C09) | Limit by design |
| Payload in mantissa bits above the disarm width, shaped to stay under every public threshold | Neither detected nor removed. Disarm keeps those bits, because rounding them away costs model quality (docs/disarm_impact.md) | Thresholds in `aegis/thresholds.py`; quality cost per width in docs/disarm_impact.md | Not tracked: how much such a payload can carry has not been measured |
| Payload covering part of a packed quantized tensor (T41) | The `packed_entropy` rule measures the entropy of all unpacked values, so a payload of about 10% of a 4-bit tensor stays under the limit. A GPTQ int4 tensor is flagged from about 20 to 30% overwritten; AWQ and bitsandbytes 4-bit need more, because their clean values sit closer to 4 bits. Without the repo's `quantize_config.json`/`config.json`, and for 2- or 3-bit GPTQ and 2- or 8-bit AWQ, the rule does not run (T42). Disarm leaves quantized tensors unchanged, because their low bits are the weights | docs/calibration.md, P3; strict xfails `test_t41_small_payload_in_packed_tensor_is_flagged` and `test_t42_half_overwritten_packed_tensor_without_a_calibrated_format_is_flagged` (L04) | Limit |
| Small payload in a 4-bit MLX weight (T49b) | MLX weights are unpacked and judged by three rules: whole-tensor entropy, a group without a level-0 value, and (8-bit only) the most random 4,096-value window. In a 4-bit tensor under about 400,000 values, a contiguous 1% payload covers a few dozen groups that usually keep a 0, the whole-tensor entropy barely moves, and 4-bit has no window limit because random windows score within 0.01 bit of clean ones. Disarm leaves quantized weights unchanged | Strict xfail `test_t49_one_percent_payload_in_a_small_mlx_int4_weight_is_flagged` (L04); 122 of 1,822 calibrated 4-bit tensors are in this range (docs/calibration.md, P3) | Limit: inherent to 4-bit values; needs a statistic beyond entropy and the anchor |

## Pickle and containers

| Class | What Aegis does | Evidence | Tracked in |
|---|---|---|---|
| Import whose name cannot be resolved statically (STACK_GLOBAL on computed operands) | Reported as medium (`unresolved_import`), not critical, because the target is unknown. A call chain that starts from such a value is not escalated further | `test_unresolvable_stack_global_is_reported` (C03) | Limit: treat medium pickle findings as "do not load" until checked |
| Behaviour of allowed classes | Globals from `collections`, `copyreg`, `_codecs`, the torch tensor rebuild helpers, `torch.nn.modules` and `torch.nn.functional` are trusted by name. What their constructors or `__setstate__` do with attacker-chosen arguments is not analysed, apart from the argument checks for shadowed callables (T51, below) | `aegis/picklescan.py` (`_checkpoint_global`); `tests/test_pickle_allowlist.py` | Limit |
| A shadowed allowed callable given data it decodes itself (T51) | ShadowPickle's Overwritten Module attack replaces an allowed callable such as `collections.OrderedDict` in an installed package. Aegis reads every value the pickle hands to an allowed callable, decodes what the pickle encodes with allowed calls, and reports what it cannot compute. It cannot see source that the replacing package decodes itself from ordinary-looking data, for example a list of numbers turned into text inside the package: the decoder ships outside the model file, and any data can carry it. Such a file runs nothing unless that package is installed. A shell command handed to a callable other than `OrderedDict`, `defaultdict` or `dict` is not flagged either | C38; `test_strings_that_do_not_import_or_run_code_are_not_flagged`, `test_source_kept_as_plain_data_is_not_a_finding` (tests/test_pickle_shadowed_callable.py) | Limit: inherent to scanning the model file alone |
| Pickled bytecode whose names look harmless (T61) | Every code object dill, cloudpickle, `types.CodeType` or `marshal.loads` builds is reported (AEGIS-P025, refuse); the scan reads the names the code uses, not what it does. Code that reaches a dangerous callable only through values it is given or computes at runtime, without naming a dangerous module, builtin or interpreter escape, is high rather than critical. Neither is loaded or run | C47; `test_bytecode_that_names_nothing_dangerous_is_high_not_critical` (tests/test_pickle_dill_cloudpickle.py) | Limit: inherent to reading code without running it |
| A pickle stored as data in a form Aegis does not read (T52) | A bytes or string value that is a pickle, or holds one as text, base64 or hex (up to three encodings deep), is scanned as a pickle (C41). Not read: other encodings (compression applied before the value was stored, XOR, a custom alphabet, junk characters mixed into base64), a pickle inside a zip or other archive stored as data, and, past the per-file budget of 256 MiB, a value that does not start with a PROTO header. A protocol 0 or 1 pickle without a PROTO header that breaks before its STOP is reported only if it imports something critical, so that text which merely resembles protocol 0 is not flagged. Loading the outer file runs none of this; only code that decodes and loads the value does | `aegis/picklescan.py` (`_readings`, `_scan_nested`); tests/test_pickle_nested_data.py | Limit: the decoder ships outside the model file |
| A pickle compressed with lz4, or past the decompression budget (T59) | lz4 (joblib writes it when the lz4 package is installed) cannot be read with Python's standard library, so the pickle inside is not scanned; it is reported (AEGIS-P022). Past 2 GiB decompressed per file, 1,024 concatenated streams or 3 nested layers the rest is not scanned; that is reported too (AEGIS-P014, P011) | C45; `test_lz4_which_python_cannot_read_is_reported`, `test_a_stream_that_inflates_past_the_budget_is_reported_and_bounded` (tests/test_pickle_compressed.py) | Limit: no new dependency for lz4 without approval |
| A joblib array wrapper the scan cannot size (T60) | When a `NumpyArrayWrapper` state is built at runtime, names a dtype the scan does not read, states an item size its type does not have, or describes more bytes than the file holds, nothing is skipped: every byte is read as opcodes, as before this check existed, and the wrapper is reported (AEGIS-P002). Raw array bytes then raise the same noise as before, and a very large array can still use up the resync limit | C46; `test_a_wrapper_whose_state_cannot_be_read_falls_back_to_reading_every_byte`, `test_a_dtype_whose_size_disagrees_with_its_type_is_not_trusted` (tests/test_pickle_joblib_arrays.py) | Limit: fail closed by design |
| Anything a pickle does once it is unpickled | `aegis fuzz --trust-pickle` unpickles in a sandbox; a malicious file can still forge its own fuzzing report there | docs/FUZZ_SAFETY.md (claims C13, C14) | Limit by design |
| Python source in safetensors metadata that a script decodes in its own way, or that does harm only with harmless names (T53) | A metadata value within the T05 limit is parsed as Python as written, as base64 or hex, and as each string inside a JSON value; source that imports a dangerous module, calls or passes a flagged global (also through aliases), or uses interpreter attributes or `globals()`/`locals()`/`vars()` is AEGIS-H009, and past 4,096 distinct values the rest are reported as not read (AEGIS-H010). Not seen: source a script assembles from several values or decodes with its own scheme (rot13, compression, a key), since the decoder ships outside the model file; and source that imports only modules the scan treats as harmless and uses them to do harm (for example writing a file through `pathlib`), because metadata snippets import such modules all the time. Loading never runs metadata | C39; `test_ordinary_metadata_is_not_flagged`, `test_source_that_does_nothing_dangerous_is_not_flagged`, `test_a_value_over_the_size_limit_stays_a_size_finding` (tests/test_metadata_source.py) | Limit: inherent to scanning the model file alone |

## Scanning before download (`hf://`)

| Class | What Aegis does | Evidence | Tracked in |
|---|---|---|---|
| Anything inside tensor data of a remote file | Without `--weights full` or `--weights sample`, `aegis scan hf://` reads only headers and metadata, so the tensor rules do not run. Use `--weights full`, or download the file and scan it locally. GGUF weights are never read remotely | README "Scanning before you download"; `test_safetensors_header_is_fetched_with_two_range_requests` (C23) | Limit by design |
| A payload between the slices of a sampled weight scan (T55) | `--weights sample` reads four 64 KiB slices of each float tensor, so a block between them is not seen. A partial sample is NO KNOWN FINDINGS IN SAMPLE, never NO KNOWN FINDINGS; packed, quantized and integer tensors are listed as not sampled. `--weights full` reads every byte and finds it | strict xfail `test_t55_payload_between_sampled_slices_is_flagged` (L07); `test_full_scan_finds_a_payload_between_the_sampled_slices` (C40) | Limit of the sample by design (#86) |
| Remote pickles that need more than 64 MiB of reads, or a server that ignores Range | Reported as needing a download (`pickle_needs_download`, `header_unreadable`), never as clean | `test_remote_pickle_needing_more_than_the_budget_is_reported_never_clean` (C26) | Limit by design |
| Tampered CRC of a remote zip checkpoint's tensor storages | The storages are not fetched remotely, so their CRC is not checked; the local scan checks it | `test_payload_in_a_remote_zip_checkpoint_is_found_without_fetching_its_storages` (C26) | Limit by design |
| Formats without range inspection (ONNX, Keras, HDF5, numpy, archives) | Reported as needing a download (`hub_uninspected_format`), never inspected remotely | `test_cli_hf_scan_uninspected_format` (C29) | Limit by design |

## Configs that name code to build (Hydra, OmegaConf, NeMo)

| Class | What Aegis does | Evidence | Tracked in |
|---|---|---|---|
| Allowed targets that build further code | Targets under the prefixes NeMo's own `safe_instantiate` allows (`nemo.collections.`, `torch.nn.`, `torch.optim.`, `lightning.pytorch.` and the rest), plus `uni2ts.` and NVIDIA's `nemo_aligner.`, are trusted by name, as NeMo trusts them. What such a class or function does with its arguments, for example a helper that imports a class named by a string argument, is not followed. A target reached through an attribute named after a dangerous module, a builtin that runs code, or a dunder is critical whatever its prefix | C49, C50; `test_every_allowlisted_prefix_passes` (tests/test_configscan.py) | Limit: same trust as NeMo's allowlist |
| Other ways a framework names code | Only `_target_` in any mapping, `cls` or `target` with `params`, and a top-level `target` are read, as NeMo reads them. A loader with its own keys, or code that evals a config string, is not visible to a static scan. String values elsewhere in the config are not judged | C49; tests/test_configscan.py | Limit |
| Configs not reached yet | YAML and JSON members of uncompressed and gzipped tars and standalone JSON files are checked. A standalone YAML file, an MLflow `MLmodel` (K21) and `hf://` repos (K16) are not | tests/test_configscan.py | K16, K21 |

## Keras and HDF5

| Class | What Aegis does | Evidence | Tracked in |
|---|---|---|---|
| HDF5 external data without `h5py` installed | Reported as `format_unavailable` (`AEGIS-F001`, medium); dataset storage and `model_config` are not inspected until `h5py` is installed | `aegis/modelformats.py` (`_scan_h5_weights`) | Limit: optional dependency |
| `NON_MODELING_APIS` list pinned to one Keras commit | Mirrored from `keras-team/keras@4c2a1da` (`serialization_lib.py` L35-71). APIs added to Keras later are not on the list until updated | C51; `tests/test_model_formats.py` | Maintenance |

## Chat templates

| Class | What Aegis does | Evidence | Tracked in |
|---|---|---|---|
| Templates checked without jinja2 installed | Text matching only, reported as `unverifiable` | `test_without_jinja2_a_text_match_is_used_and_marked_unverifiable` | jinja2 is a required dependency; this is a fallback |

## Behavioural backdoors

| Class | What Aegis does | Evidence | Tracked in |
|---|---|---|---|
| Trigger backdoors (T15) | `aegis fuzz` detects magnitude-keyed triggers in small test networks and points to the layer. On trained CIFAR-10 CNNs it flagged every clean model, so a flag does not separate clean from backdoored, and it missed one of three blended-trigger models. There is no repair step | `test_t15_trigger_backdoor_is_detected_and_pinpointed_to_its_layer`; docs/backdoor_eval.md (claim L05) | Known gaps in THREAT_MATRIX |
| Backdoors that need a running application (prompt injection, jailbreaks) | Out of scope | THREAT_MATRIX section F | Use a red-teaming tool such as garak or PyRIT |
