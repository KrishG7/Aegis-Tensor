# Known Bypasses and Limits

What Aegis does not catch, stated plainly, so "no known findings" is read correctly. Each entry
names the threat class, what Aegis does about it today, the evidence, and where a fix is tracked.
Rows refer to [docs/THREAT_MATRIX.md](THREAT_MATRIX.md).

This page lists only classes that are already public in this repository. **A new bypass is a
security report: use private vulnerability reporting ([SECURITY.md](../SECURITY.md)), not an issue
or a pull request.** It is added here once a fix or a documented limit is released.

The attacker is assumed to know every rule and threshold. That is why `aegis disarm` is the
recommended treatment for every supported file, including files with no findings.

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
| A pickle stored as data inside a pickle (T52) | Not scanned: a bytes value, or a base64 or hex string, that holds a second pickle. Loading the outer file runs nothing; code that loads the inner one runs it. Pickles in torch storages are scanned (T35). 6 of the 32 public-corpus misses | docs/public_corpus.md; strict xfail `test_t52_pickle_stored_as_data_inside_a_pickle_is_flagged` (L06) | #91 |
| Anything a pickle does once it is unpickled | `aegis fuzz --trust-pickle` unpickles in a sandbox; a malicious file can still forge its own fuzzing report there | docs/FUZZ_SAFETY.md (claims C13, C14) | Limit by design |
| Python source in a short safetensors metadata value (T53) | Not flagged when under the 1 KiB metadata limit (T05). Loading never runs metadata; a script that evals it would. 1 of the 32 public-corpus misses | docs/public_corpus.md; strict xfail `test_t53_python_source_in_safetensors_metadata_is_flagged` (L06) | #92 |

## Scanning before download (`hf://`)

| Class | What Aegis does | Evidence | Tracked in |
|---|---|---|---|
| Anything inside tensor data of a remote file | `aegis scan hf://` reads only headers and metadata, so the tensor rules do not run. Download the file and scan it locally | README "Scanning before you download"; `test_safetensors_header_is_fetched_with_two_range_requests` (C23) | Limit by design |
| Remote pickles that need more than 64 MiB of reads, or a server that ignores Range | Reported as needing a download (`pickle_needs_download`, `header_unreadable`), never as clean | `test_remote_pickle_needing_more_than_the_budget_is_reported_never_clean` (C26) | Limit by design |
| Tampered CRC of a remote zip checkpoint's tensor storages | The storages are not fetched remotely, so their CRC is not checked; the local scan checks it | `test_payload_in_a_remote_zip_checkpoint_is_found_without_fetching_its_storages` (C26) | Limit by design |
| Formats without range inspection (ONNX, Keras, HDF5, numpy, archives) | Reported as needing a download (`hub_uninspected_format`), never inspected remotely | `test_cli_hf_scan_uninspected_format` (C29) | Limit by design |

## Configs that name code to build (Hydra, OmegaConf, NeMo)

| Class | What Aegis does | Evidence | Tracked in |
|---|---|---|---|
| Allowed targets that build further code | Targets under the prefixes NeMo's own `safe_instantiate` allows (`nemo.collections.`, `torch.nn.`, `torch.optim.`, `lightning.pytorch.` and the rest), plus `uni2ts.`, are trusted by name, as NeMo trusts them. What such a class or function does with its arguments, for example a helper that imports a class named by a string argument, is not followed. A target reached through an attribute named after a dangerous module, a builtin that runs code, or a dunder is critical whatever its prefix | C49, C50; `test_every_allowlisted_prefix_passes` (tests/test_configscan.py) | Limit: same trust as NeMo's allowlist |
| Other ways a framework names code | Only `_target_` in any mapping, `cls` or `target` with `params`, and a top-level `target` are read, as NeMo reads them. A loader with its own keys, or code that evals a config string, is not visible to a static scan. String values elsewhere in the config are not judged | C49; tests/test_configscan.py | Limit |
| Configs not reached yet | YAML and JSON members of uncompressed and gzipped tars and standalone JSON files are checked. A standalone YAML file, an MLflow `MLmodel` (K21) and `hf://` repos (K16) are not | tests/test_configscan.py | K16, K21 |

## Chat templates

| Class | What Aegis does | Evidence | Tracked in |
|---|---|---|---|
| Templates checked without jinja2 installed | Text matching only, reported as `unverifiable` | `test_without_jinja2_a_text_match_is_used_and_marked_unverifiable` | jinja2 is a required dependency; this is a fallback |

## Behavioural backdoors

| Class | What Aegis does | Evidence | Tracked in |
|---|---|---|---|
| Trigger backdoors (T15) | `aegis fuzz` detects magnitude-keyed triggers in small test networks and points to the layer. On trained CIFAR-10 CNNs it flagged every clean model, so a flag does not separate clean from backdoored, and it missed one of three blended-trigger models. There is no repair step | `test_t15_trigger_backdoor_is_detected_and_pinpointed_to_its_layer`; docs/backdoor_eval.md (claim L05) | Known gaps in THREAT_MATRIX |
| Backdoors that need a running application (prompt injection, jailbreaks) | Out of scope | THREAT_MATRIX section F | Use a red-teaming tool such as garak or PyRIT |
