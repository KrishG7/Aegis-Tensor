# 🛡️ Aegis-Tensor

**Aegis answers one question: is this model file safe to load and run?**

It reads safetensors, GGUF, PyTorch and other pickle checkpoints, numpy, Keras and ONNX files without
loading them. It reports what it finds as one verdict with a next step:

| Verdict | Meaning | Next step |
|---|---|---|
| **CRITICAL: do not load** | A code-execution payload, or a file that loads code | Quarantine it. Report it to the platform, not the uploader ([SECURITY.md](SECURITY.md)) |
| **SUSPICIOUS** | A statistical or structural anomaly | `aegis disarm`, or get the file from another source |
| **NO KNOWN FINDINGS** | Nothing Aegis knows how to detect | `aegis disarm` is still recommended (below) |

**Threat model.** The attacker is anyone who can publish or modify a model file (an uploader, a compromised
account or mirror, an insider) and knows all of Aegis's rules. The victim downloads and runs open-weight
models locally. Because the rules are public, a payload can be tuned to sit just under any threshold, so
detection is not the safety net. `aegis disarm` removes anything hidden in the low-order bits whether or not
it was detected. See [docs/THREAT_MATRIX.md](docs/THREAT_MATRIX.md).

---

## Claims

Every claim below is proved by the tests or the benchmark it links to, and CI fails if one of them fails.
The table is generated from [docs/claims.json](docs/claims.json) by `python scripts/claims.py --write`. A
capability that cannot be tested is not listed.

<!-- claims:start -->

| ID | Claim | Evidence |
|---|---|---|
| C01 | Scanning never runs code from the file being scanned. Every malicious test fixture would create a marker file if executed, and each test checks that the marker is still absent afterwards. | [`test_full_module_pickle_is_refused_without_trust`](tests/test_fuzz_safe_loading.py)<br>[`test_memo_assembled_os_system_is_resolved`](tests/test_pickle_bypasses.py)<br>[`test_renamed_extension_is_routed_by_magic_bytes`](tests/test_pickle_bypasses.py)<br>[`test_7z_wrapped_payload_is_inspected`](tests/test_pickle_bypasses.py)<br>[`test_broken_stream_after_payload`](tests/test_pickle_bypasses.py)<br>[`test_template_analysis_never_renders`](tests/test_template_scan.py)<br>[`test_t13_unsafe_pickle_is_never_executed_without_trust`](tests/test_threat_matrix.py) |
| C02 | Detects pickle imports of code-execution primitives (for example `os.system`, `builtins.eval`, `torch.hub.load`, `torch.utils.cpp_extension.load_inline`) in raw pickles, PyTorch zip and legacy tar checkpoints, numpy object arrays and 7z archives, whatever the file extension. | [`test_torch_and_numpy_entry_points_that_run_code_are_critical`](tests/test_pickle_allowlist.py)<br>[`test_protocol_0_global_is_detected`](tests/test_pickle_bypasses.py)<br>[`test_renamed_extension_is_routed_by_magic_bytes`](tests/test_pickle_bypasses.py)<br>[`test_7z_wrapped_payload_is_inspected`](tests/test_pickle_bypasses.py)<br>[`test_npy_object_array_payload_is_detected`](tests/test_pickle_bypasses.py)<br>[`test_payload_in_legacy_torch_object_pickle_is_found`](tests/test_pickle_bypasses.py)<br>[`test_payload_in_legacy_tar_checkpoint_is_found`](tests/test_pickle_bypasses.py)<br>[`test_payload_in_a_later_storage_descriptor_is_found`](tests/test_pickle_bypasses.py)<br>[`test_payload_in_a_later_tensor_record_is_found`](tests/test_pickle_bypasses.py)<br>[`test_t10_os_system_pickle_is_critical_and_pinpointed`](tests/test_threat_matrix.py)<br>[`test_t11_builtins_eval_pickle_is_critical`](tests/test_threat_matrix.py) |
| C03 | Resolves callables assembled from memoized strings (memo PUT/GET plus STACK_GLOBAL). It keeps scanning past malformed bytes and tampered zip entries, and reports every global it sees. | [`test_memo_assembled_os_system_is_resolved`](tests/test_pickle_bypasses.py)<br>[`test_long_binput_and_get_variants_are_resolved`](tests/test_pickle_bypasses.py)<br>[`test_unresolvable_stack_global_is_reported`](tests/test_pickle_bypasses.py)<br>[`test_payload_behind_junk_prefix_is_found_by_best_effort_scan`](tests/test_pickle_bypasses.py)<br>[`test_broken_stream_after_payload`](tests/test_pickle_bypasses.py)<br>[`test_every_global_is_reported_across_a_malformed_region`](tests/test_pickle_bypasses.py)<br>[`test_zip_with_encryption_flag_set_is_still_scanned`](tests/test_pickle_bypasses.py)<br>[`test_zip_with_bad_crc_is_still_scanned`](tests/test_pickle_bypasses.py)<br>[`test_zip_with_damaged_central_directory_falls_back_to_local_headers`](tests/test_pickle_bypasses.py)<br>[`test_t12_malformed_pickle_is_reported_not_skipped`](tests/test_threat_matrix.py) |
| C04 | Flags Jinja template injection in GGUF chat templates, including the bypasses an attacker who knows the rules would try. These are names built at render time; names hidden in variables, namespaces or macro arguments; names reached through `attr`, `map` or `str.format`; and names taken from `eos_token`. | [`test_gguf_template_injection_is_critical`](tests/test_model_formats.py)<br>[`test_template_injection_bypasses_are_flagged`](tests/test_template_scan.py)<br>[`test_obfuscated_gguf_template_is_critical`](tests/test_template_scan.py) |
| C05 | Flags float tensors whose values were overwritten, either whole or in about 1% of values, and NaN/Inf injection. This covers safetensors, GGUF, ONNX and Keras/HDF5 files. | [`test_gguf_overwritten_float_tensor_gets_tensor_rules`](tests/test_model_formats.py)<br>[`test_legacy_h5_model_config_and_weights_are_checked`](tests/test_model_formats.py)<br>[`test_onnx_external_paths_custom_ops_and_tensor_rules`](tests/test_model_formats.py)<br>[`test_t03_overwritten_tensor_is_flagged_and_quarantined`](tests/test_threat_matrix.py)<br>[`test_t04_partial_overwrite_of_one_percent_is_flagged`](tests/test_threat_matrix.py)<br>[`test_t17_nan_and_inf_injection_is_flagged`](tests/test_threat_matrix.py) |
| C06 | Flags structured data (text or code) hidden in the least significant mantissa bits. | [`test_t01_structured_lsb_payload_is_pinpointed_and_disarmed`](tests/test_threat_matrix.py) |
| C07 | Flags payloads in safetensors `__metadata__`, in header whitespace and in tensor names. | [`test_t05_payload_in_metadata_is_flagged_and_stripped`](tests/test_threat_matrix.py)<br>[`test_t06_whitespace_channel_in_header_is_flagged`](tests/test_threat_matrix.py)<br>[`test_t07_oversized_tensor_name_is_flagged_for_quarantine`](tests/test_threat_matrix.py) |
| C08 | Flags Keras `Lambda` layers and non-Keras custom objects. Flags ONNX external-data paths that leave the model directory, and ONNX custom operators. | [`test_keras_lambda_and_custom_objects_are_flagged`](tests/test_model_formats.py)<br>[`test_legacy_h5_model_config_and_weights_are_checked`](tests/test_model_formats.py)<br>[`test_onnx_external_paths_custom_ops_and_tensor_rules`](tests/test_model_formats.py) |
| C09 | `aegis disarm` removes any payload stored in the rounded-away low mantissa bits, whether or not a scan detected it. It refuses any width that would reach the exponent. | [`test_rounding_every_mantissa_bit_is_refused`](tests/test_disarm.py)<br>[`test_disarm_file_destroys_lsb_payload_and_keeps_metadata`](tests/test_disarm.py)<br>[`test_gguf_float_tensors_are_disarmed_and_everything_else_is_kept`](tests/test_disarm.py)<br>[`test_default_width_leaves_nothing_of_a_low_bit_payload`](tests/test_disarm.py)<br>[`test_files_disarmed_at_the_default_width_keep_no_low_bit_payload`](tests/test_disarm.py)<br>[`test_t02_random_lsb_payload_is_a_documented_blind_spot_and_disarm_removes_it`](tests/test_threat_matrix.py) |
| C10 | False positives at default thresholds on popular public models: 1 of 55 safetensors models, 0 of 23 MLX models and 0 of 14 GGUF files raise a finding. 1 of 34 GGUF files have a flagged chat template. | [calibration.md](docs/calibration.md)<br>[`test_calibration_claim_matches_current_results_and_rules`](tests/test_claims.py) |
| C11 | At its default width, `aegis disarm` changed ViT ImageNet top-1 by +0.00 points, BERT SST-2 accuracy by +0.00 points, GPT-2 WikiText perplexity by +0.00 (float32) and +0.10 (float16), and Qwen2.5-0.5B perplexity by +0.12 (bfloat16). | [disarm_impact.md](docs/disarm_impact.md)<br>[`test_disarm_claim_matches_current_results_and_code`](tests/test_claims.py) |
| C12 | `aegis fuzz` loads weights from safetensors into an architecture you supply, so no pickle runs. A pickled full module is refused unless you pass `--trust-pickle`. | [`test_backdoor_in_safetensors_is_found_without_pickle`](tests/test_fuzz_safe_loading.py)<br>[`test_state_dict_is_not_loaded_on_a_pytorch_with_the_weights_only_bypass`](tests/test_fuzz_safe_loading.py)<br>[`test_full_module_pickle_is_refused_without_trust`](tests/test_fuzz_safe_loading.py)<br>[`test_t13_unsafe_pickle_is_never_executed_without_trust`](tests/test_threat_matrix.py) |
| C13 | With `--trust-pickle`, the module is unpickled in a subprocess with no network access. | [`test_trusted_pickle_is_fuzzed_in_the_sandbox`](tests/test_fuzz_safe_loading.py)<br>[`test_sandbox_blocks_network_at_the_os_level`](tests/test_fuzz_safe_loading.py) |
| C14 | On macOS, a `--trust-pickle` load also cannot write outside a temporary directory or start other programs. _(platform: darwin)_ | [`test_sandbox_confines_writes_and_blocks_shell`](tests/test_fuzz_safe_loading.py)<br>[`test_payload_cannot_act_on_the_host_even_when_trusted`](tests/test_fuzz_safe_loading.py) |
| C15 | `--format json` output validates against `docs/schema/findings-v1.schema.json`, and `--format sarif` output validates against the official SARIF 2.1.0 schema. | [`test_json_output_validates_against_schema`](tests/test_reporting.py)<br>[`test_sarif_output_validates_against_the_official_schema`](tests/test_reporting.py)<br>[`test_fuzz_findings_validate_against_the_finding_definition`](tests/test_reporting.py) |
| C16 | Exit codes: 0 means no finding at or above `--fail-on`, 1 means findings, and 2 means a file could not be scanned. | [`test_clean_model_exits_0`](tests/test_cli_exit_codes.py)<br>[`test_high_finding_exits_1_at_default`](tests/test_cli_exit_codes.py)<br>[`test_critical_pickle_exits_1_even_at_fail_on_critical`](tests/test_cli_exit_codes.py)<br>[`test_missing_file_exits_2`](tests/test_cli_exit_codes.py)<br>[`test_corrupt_safetensors_exits_2`](tests/test_cli_exit_codes.py)<br>[`test_scan_whose_report_cannot_be_written_exits_2_not_a_traceback`](tests/test_cli_exit_codes.py) |
| C17 | Every scanned file gets one verdict with a next step. CRITICAL (do not load) means a code-execution payload or a file that loads code. SUSPICIOUS means an anomaly: disarm, or get the file elsewhere. NO KNOWN FINDINGS still recommends disarm. Each verdict says how to disclose a confirmed problem. | [`test_verdict_levels_and_next_steps`](tests/test_verdict_engines_bundle.py) |
| C18 | Flags credentials (API keys, tokens, private keys) left in safetensors or GGUF metadata, showing only a masked form. | [`test_leaked_token_in_metadata_is_reported_masked`](tests/test_verdict_engines_bundle.py)<br>[`test_leaked_key_in_gguf_metadata_is_reported`](tests/test_verdict_engines_bundle.py) |
| C19 | If Fickling or ModelScan is installed, Aegis runs it on the same file and folds its result into the Aegis verdict. A disagreement between Aegis and an engine is reported as a finding, in either direction. | [`test_engines_fold_into_one_verdict`](tests/test_verdict_engines_bundle.py)<br>[`test_renamed_file_is_still_given_to_modelscan`](tests/test_verdict_engines_bundle.py)<br>[`test_disagreement_is_a_finding_in_both_directions`](tests/test_verdict_engines_bundle.py) |
| C20 | `aegis report-bundle` writes a folder for you to review: findings, SHA-256 hashes, repository URL and revision. It never sends anything and never copies the model file. | [`test_report_bundle_packages_hashes_source_and_findings_without_the_model`](tests/test_verdict_engines_bundle.py) |
| C21 | Flags a pickle that calls a callable built at runtime (the result of another call), even through the memo, and scans pickles embedded in PyTorch storages. | [`test_calling_the_result_of_a_call_is_critical`](tests/test_pickle_bypasses.py)<br>[`test_runtime_callable_stored_in_the_memo_is_still_tracked`](tests/test_pickle_bypasses.py)<br>[`test_payload_inside_an_embedded_storage_pickle_is_found`](tests/test_pickle_bypasses.py) |
| C22 | In safetensors, GGUF, ONNX and Keras/HDF5 files, pools F32, F16 and BF16 tensors under 256 elements by dtype when their combined pool reaches 256 elements, and names the contributing tensors in findings. | [`test_t19_payload_split_into_tiny_tensors_is_flagged`](tests/test_threat_matrix.py)<br>[`test_t19_payload_split_into_tiny_tensors_of_other_formats_is_flagged`](tests/test_threat_matrix.py)<br>[`test_clean_tiny_tensors_of_other_formats_are_not_flagged`](tests/test_threat_matrix.py)<br>[`test_gguf_pools_are_per_dtype`](tests/test_threat_matrix.py)<br>[`test_pooled_finding_names_every_contributing_tensor`](tests/test_threat_matrix.py)<br>[`test_pools_are_per_dtype`](tests/test_threat_matrix.py) |
| C23 | Remote safetensors model inspection fetches only the header using exactly two HTTP range requests (the 8-byte length prefix and the header bytes). | [`test_safetensors_header_is_fetched_with_two_range_requests`](tests/test_hub.py)<br>[`test_without_a_weights_mode_no_tensor_byte_is_fetched`](tests/test_hub_sample.py)<br>[`test_by_default_no_tensor_byte_is_fetched`](tests/test_hub_weights.py) |
| C24 | Remote safetensors files declaring a header length over 100 MB are refused without fetching header bytes. | [`test_oversized_header_length_is_refused_without_fetching`](tests/test_hub.py) |
| C25 | Remote servers that ignore the HTTP Range header (returning status 200) are refused without reading full file content. | [`test_safetensors_server_ignoring_range_is_refused`](tests/test_hub.py) |
| C26 | Remote pickle checkpoints get the full pickle scan through HTTP range requests without downloading their weights: a PyTorch zip checkpoint's tensor storages and a legacy checkpoint's storage tail are never fetched. A file that would need more than 64 MiB, or a server that ignores Range, is reported as needing a download, never as clean. | [`test_payload_in_a_remote_zip_checkpoint_is_found_without_fetching_its_storages`](tests/test_hub_pickle.py)<br>[`test_clean_remote_zip_checkpoint_matches_the_local_scan`](tests/test_hub_pickle.py)<br>[`test_remote_legacy_checkpoint_is_read_only_up_to_its_storages`](tests/test_hub_pickle.py)<br>[`test_remote_pickle_needing_more_than_the_budget_is_reported_never_clean`](tests/test_hub_pickle.py)<br>[`test_remote_zip_with_a_damaged_index_is_not_downloaded_whole`](tests/test_hub_pickle.py)<br>[`test_hf_scan_of_a_malicious_pickle_repo_is_critical`](tests/test_hub_pickle.py)<br>[`test_real_torch_checkpoint_is_scanned_remotely_from_a_fraction_of_its_bytes`](tests/test_hub_pickle.py) |
| C27 | Remote GGUF chat templates and metadata are checked from the header only using growing HTTP range requests up to 64 MB without downloading tensor payloads. | [`test_gguf_template_injection_found_from_header_only`](tests/test_hub.py)<br>[`test_gguf_header_growth_stops_at_cap`](tests/test_hub.py) |
| C28 | Remote repository scanning outputs findings validating against findings-v1.schema.json in JSON and SARIF 2.1.0 formats. | [`test_cli_hf_scan_json_validates_against_schema`](tests/test_hub.py)<br>[`test_cli_hf_scan_text_modes`](tests/test_hub.py)<br>[`test_cli_hf_scan_sarif_output`](tests/test_hub.py) |
| C29 | Remote model files whose formats cannot be inspected via range requests (such as ONNX, Keras, HDF5, numpy arrays, and archives) are reported as uninspected without downloading. | [`test_cli_hf_scan_uninspected_format`](tests/test_hub.py) |
| C30 | Remote repository inspection detects trust_remote_code=True requirements once per repository without downloading weights. | [`test_cli_hf_scan_trust_remote_code_once_per_repo`](tests/test_hub.py) |
| C31 | Random bytes replacing the packed weights of a GPTQ (4- or 8-bit), AWQ 4-bit, bitsandbytes 4-bit, FP8 or MLX 4- or 8-bit tensor of at least 100,000 values are flagged (AEGIS-T007) by the entropy of the unpacked values. In MLX tensors, a group of values without a level-0 value (AEGIS-T009) also catches a 10% scattered payload, and in 8-bit MLX the most random 4,096-value window (AEGIS-T008) catches a 1% block. | [`test_payload_in_packed_tensor_is_flagged`](tests/test_threat_matrix.py)<br>[`test_clean_quantized_tensor_is_not_flagged`](tests/test_threat_matrix.py)<br>[`test_packed_finding_names_the_tensor_and_its_measured_entropy`](tests/test_threat_matrix.py)<br>[`test_t49_one_percent_payload_in_an_mlx_int8_weight_is_flagged_by_the_window_rule`](tests/test_threat_matrix.py)<br>[`test_t49_one_percent_payload_in_an_mlx_int4_weight_is_flagged_by_the_group_anchor_rule`](tests/test_threat_matrix.py)<br>[`test_t49_scattered_payload_in_an_mlx_weight_is_flagged_by_the_group_anchor_rule`](tests/test_threat_matrix.py)<br>[`test_clean_1m_value_mlx_weight_raises_no_finding`](tests/test_threat_matrix.py)<br>[`test_t49_half_overwritten_mlx_quantized_weight_is_flagged`](tests/test_threat_matrix.py)<br>[`test_clean_mlx_quantized_weight_raises_no_finding`](tests/test_threat_matrix.py) |
| C32 | `aegis fuzz` exits 0 when no layer spikes, 1 when a trojan is suspected and 2 when the model cannot be loaded or fuzzed. | [`test_fuzz_clean_model_exits_0`](tests/test_cli_exit_codes.py)<br>[`test_fuzz_suspected_trojan_exits_1_and_still_writes_the_report`](tests/test_cli_exit_codes.py)<br>[`test_fuzz_whose_report_cannot_be_written_exits_2_not_1`](tests/test_cli_exit_codes.py)<br>[`test_fuzz_on_a_file_it_cannot_read_exits_2`](tests/test_cli_exit_codes.py)<br>[`test_fuzz_without_pytorch_exits_2`](tests/test_cli_exit_codes.py)<br>[`test_fuzz_with_a_pytorch_that_cannot_be_imported_exits_2`](tests/test_cli_exit_codes.py)<br>[`test_fuzz_that_cannot_load_or_run_the_model_exits_2`](tests/test_cli_exit_codes.py)<br>[`test_fuzz_torchscript_is_refused_with_exit_2`](tests/test_cli_exit_codes.py)<br>[`test_fuzz_that_crashes_partway_exits_2`](tests/test_cli_exit_codes.py)<br>[`test_fuzz_whose_sandbox_fails_exits_2`](tests/test_cli_exit_codes.py) |
| C33 | A zip entry (PyTorch checkpoint, `.npz` or plain zip) that inflates beyond 2 GiB is reported as a possible decompression bomb, read only up to that limit, and the part read is still scanned. | [`test_deflate_bomb_entry_is_capped_reported_and_its_start_still_scanned`](tests/test_pickle_bypasses.py)<br>[`test_deflate_bomb_is_capped_on_the_local_header_fallback_too`](tests/test_pickle_bypasses.py) |
| C34 | On an Apple M3 (8 cores, 16 GiB), `aegis scan` read safetensors files from 0.27 to 4.3 GB using between 654 and 919 MB of memory, scanned the 1.61 GB whisper-large-v3-turbo model (587 tensors) in 1.7 s, and checked the 15.2 GB Qwen2.5-7B-Instruct and 145 GB Qwen2.5-72B-Instruct repositories over `hf://` by downloading 47 KB and 122 KB. The Rust core ran 5.8x faster on 8 cores than on one, and a scan of a small file takes 0.27 s from start to finish. | [performance.md](docs/performance.md)<br>[`test_performance_claim_matches_current_results_and_rules`](tests/test_claims.py) |
| C35 | On the benign attack samples of its test suite, Aegis flagged 30 of 30. On the pickle-based ones, the like-for-like comparison, Aegis flagged 23 of 23, picklescan 15 of 23, ModelScan 9 of 23 and Fickling 18 of 23. Aegis flagged 0 of 7 clean files. | [comparison.md](docs/comparison.md)<br>[`test_committed_aegis_results_match_a_fresh_run`](tests/test_comparison_benchmark.py) |
| C36 | `aegis disarm` exits 0 when it wrote the disarmed copy and 2 when it could not (missing or unreadable input, a destination equal to the input or that cannot be written, or a width that reaches the exponent), without a traceback and without leaving a file at the destination. | [`test_disarm_into_its_own_input_is_refused`](tests/test_cli_exit_codes.py)<br>[`test_disarm_width_reaching_the_exponent_is_refused_even_with_allow_unsafe`](tests/test_cli_exit_codes.py)<br>[`test_disarm_writes_the_copy_and_exits_0`](tests/test_cli_exit_codes.py)<br>[`test_disarm_that_cannot_write_a_copy_exits_2_without_a_traceback`](tests/test_cli_exit_codes.py) |
| C37 | On 250 labelled files from public corpora the Aegis team did not write (picklescan's and ModelAudit's test samples, the ShadowPickle payloads) and 16 rebuilds of Fickling's published bypasses, each tool scored on the formats it checks: Aegis flagged 230 of 230 malicious files, picklescan 114 of 228, ModelScan 50 of 230 and Fickling 193 of 228. Aegis flagged 3 of 21 benign files. | [public_corpus.md](docs/public_corpus.md)<br>[`test_aegis_flags_every_rebuild_and_no_payload_runs`](tests/test_public_corpus.py)<br>[`test_committed_results_match_the_manifest_and_the_current_detection_code`](tests/test_public_corpus.py)<br>[`test_every_aegis_miss_is_a_known_gap_with_a_strict_xfail`](tests/test_public_corpus.py)<br>[`test_every_benign_file_aegis_flags_has_a_stated_reason`](tests/test_public_corpus.py) |
| C38 | Flags a pickle that hands a callable it allows a value no checkpoint passes: Python source that imports a module or calls a global the scan reports as critical, such as `collections.OrderedDict("import os\nos.system(...)")` (AEGIS-P015), or a string or bytes value where only a mapping fits, such as `collections.OrderedDict("ls -la")` (AEGIS-P016). This is ShadowPickle's Overwritten Module attack: the value runs only where an installed package has replaced the callable, and the file passes `torch.load(weights_only=True)`. Call arguments, BUILD state and items added to the object are checked, including strings inside tuples, lists and dicts; bytes are decoded by their coding line as `exec` decodes them; names are read in NFKC form, as Python reads them; and source encoded with an allowed codec or conversion (rot13, base64, hex, zlib, `bytes(s, enc)`) is decoded by the scan and checked. No string is skipped: a value the scan cannot compute, or text over 1 MiB that names an import or a flagged global, is reported as unverified (AEGIS-P017). | [`test_python_source_passed_to_ordereddict_is_critical`](tests/test_pickle_shadowed_callable.py)<br>[`test_python_source_passed_to_any_allowed_callable_is_critical`](tests/test_pickle_shadowed_callable.py)<br>[`test_source_from_the_memo_is_checked`](tests/test_pickle_shadowed_callable.py)<br>[`test_source_in_a_protocol_0_inst_call_is_checked`](tests/test_pickle_shadowed_callable.py)<br>[`test_source_in_a_newobj_call_is_checked`](tests/test_pickle_shadowed_callable.py)<br>[`test_a_string_where_only_a_mapping_fits_is_critical`](tests/test_pickle_shadowed_callable.py)<br>[`test_source_over_the_parse_limit_is_reported_not_skipped`](tests/test_pickle_shadowed_callable.py)<br>[`test_unicode_lookalike_names_are_read_as_python_reads_them`](tests/test_pickle_shadowed_callable.py)<br>[`test_bytes_are_decoded_as_python_decodes_source`](tests/test_pickle_shadowed_callable.py)<br>[`test_source_encoded_with_a_codec_is_decoded_and_checked`](tests/test_pickle_shadowed_callable.py)<br>[`test_bytes_and_str_conversions_are_computed_and_checked`](tests/test_pickle_shadowed_callable.py)<br>[`test_a_string_built_from_values_the_scan_cannot_read_is_reported`](tests/test_pickle_shadowed_callable.py)<br>[`test_an_unknown_codec_makes_the_result_unverified`](tests/test_pickle_shadowed_callable.py)<br>[`test_source_given_as_build_state_of_an_allowed_object_is_critical`](tests/test_pickle_shadowed_callable.py)<br>[`test_source_inside_a_dict_given_as_build_state_is_critical`](tests/test_pickle_shadowed_callable.py)<br>[`test_source_added_to_an_allowed_object_is_critical`](tests/test_pickle_shadowed_callable.py)<br>[`test_source_inside_a_list_argument_is_critical`](tests/test_pickle_shadowed_callable.py)<br>[`test_t51_python_source_passed_to_an_allowlisted_callable_is_flagged`](tests/test_threat_matrix.py) |
| C39 | Flags Python source in a safetensors `__metadata__` value that does something dangerous when a script evals it (AEGIS-H009): it imports a dangerous module, calls or passes a global the scan reports as critical, such as `import os; os.system(...)` or `t.load(...)` after `import torch as t`, or reaches code through interpreter attributes such as `__subclasses__` or through `globals()`. The value is read as written, as base64 or hex, and as each string inside a JSON value. Source that imports only harmless modules, such as `import torch`, is not flagged. Past 4,096 distinct values the rest are reported as not read (AEGIS-H010), never passed. Loading the file never runs metadata. `aegis disarm --strip-metadata` removes only the flagged values and keeps every other key. On the real metadata of popular Hugging Face repositories (transformers, diffusers, kohya-ss LoRAs, MLX, quantized and merged models) it raised no such finding. | [safetensors_metadata.md](docs/safetensors_metadata.md)<br>[`test_python_source_in_a_short_metadata_value_is_flagged`](tests/test_metadata_source.py)<br>[`test_encoded_python_source_is_decoded_and_flagged`](tests/test_metadata_source.py)<br>[`test_decoded_bytes_are_read_by_their_coding_line_as_exec_reads_them`](tests/test_metadata_source.py)<br>[`test_source_in_a_string_inside_a_json_value_is_flagged`](tests/test_metadata_source.py)<br>[`test_values_past_the_check_limit_are_reported_as_not_read`](tests/test_metadata_source.py)<br>[`test_ordinary_metadata_is_not_flagged`](tests/test_metadata_source.py)<br>[`test_finding_names_the_key_and_the_cli_verdict_is_suspicious`](tests/test_metadata_source.py)<br>[`test_source_that_does_nothing_dangerous_is_not_flagged`](tests/test_metadata_source.py)<br>[`test_source_that_does_something_dangerous_is_flagged`](tests/test_metadata_source.py)<br>[`test_strip_metadata_removes_only_flagged_values_and_keeps_every_other_key`](tests/test_metadata_source.py)<br>[`test_t53_python_source_in_safetensors_metadata_is_flagged`](tests/test_threat_matrix.py) |
| C40 | With `--weights full`, `aegis scan hf://` reads every tensor byte of each remote safetensors file with parallel HTTP range requests, with no byte or request cap, and judges it with the local Rust scan, including the packed rules with the repository's quantization config and the pooling of small tensors: on float, pooled, GPTQ, AWQ, bitsandbytes 4-bit, FP8 and MLX test files its findings are those of a local scan of the same file, and it finds a payload a sample misses (T55). A range that cannot be read, too little disk to stage the bytes, or a layout a local scan refuses is a finding, never skipped. With `--weights sample`, four 64 KiB slices of every float32, float16 and bfloat16 tensor are judged instead, the first at the tensor's start and the others at random offsets, and the report states the fraction of each tensor read; a tensor whose sample raises a finding is then read whole and judged again; a sample with no findings is labelled NO KNOWN FINDINGS IN SAMPLE, never as a full scan. | [`test_sampled_scan_finds_an_overwritten_tensor_from_a_fraction_of_the_file`](tests/test_hub_sample.py)<br>[`test_a_sampled_finding_the_whole_tensor_does_not_raise_is_dropped`](tests/test_hub_sample.py)<br>[`test_sampled_scan_finds_structured_low_bits_in_a_large_tensor`](tests/test_hub_sample.py)<br>[`test_sampled_scan_has_no_byte_or_request_cap`](tests/test_hub_sample.py)<br>[`test_small_remote_file_is_read_whole_and_matches_the_local_scan`](tests/test_hub_sample.py)<br>[`test_sample_windows_are_random_reproducible_and_start_at_the_tensor`](tests/test_hub_sample.py)<br>[`test_a_slice_that_cannot_be_read_is_reported_never_clean`](tests/test_hub_sample.py)<br>[`test_clean_sample_is_reported_as_a_sample_never_as_a_full_scan`](tests/test_hub_sample.py)<br>[`test_text_report_states_the_fraction_read_and_what_was_not`](tests/test_hub_sample.py)<br>[`test_full_scan_reads_every_tensor_byte_once_and_matches_the_local_scan`](tests/test_hub_weights.py)<br>[`test_full_scan_finds_a_payload_between_the_sampled_slices`](tests/test_hub_weights.py)<br>[`test_packed_tensors_get_the_packed_rule_with_the_repo_config`](tests/test_hub_weights.py)<br>[`test_mlx_weights_are_judged_with_their_scales_even_when_staged_apart`](tests/test_hub_weights.py)<br>[`test_a_file_over_the_old_64_mib_cap_is_read_whole`](tests/test_hub_weights.py)<br>[`test_a_range_that_cannot_be_read_is_a_finding_never_clean`](tests/test_hub_weights.py)<br>[`test_cli_full_scan_of_a_clean_file_says_every_byte_was_read`](tests/test_hub_weights.py)<br>[`test_full_scan_over_a_real_http_server_follows_the_redirect_and_reuses_connections`](tests/test_hub_weights.py)<br>[`test_t54_overwritten_tensor_in_a_remote_file_is_found_by_the_sampled_scan`](tests/test_threat_matrix.py) |
| C41 | Flags a pickle stored as data inside a pickle, as in ModelAudit's nested-pickle samples: a bytes value, or a string that holds it as text, base64 or hex (also encoded more than once), is scanned as a pickle when it imports a global. Its findings carry the outer location, so a hidden `os.system` call is critical, and the nested pickle itself is reported (AEGIS-P018). Nesting is capped at three pickles, and decoding at 64 MiB per string and 256 MiB per file; a value past the budget that starts with a PROTO header is reported, not skipped. A nested pickle that imports nothing, ordinary strings, random bytes and pickled tensors are not flagged. | [`test_a_dangerous_pickle_stored_as_data_is_critical_and_located`](tests/test_pickle_nested_data.py)<br>[`test_urlsafe_base64_is_decoded`](tests/test_pickle_nested_data.py)<br>[`test_a_pickle_the_outer_pickle_computes_with_a_codec_is_found`](tests/test_pickle_nested_data.py)<br>[`test_every_pickle_protocol_is_found_inside_data`](tests/test_pickle_nested_data.py)<br>[`test_a_nested_pickle_that_calls_only_an_allowed_global_is_suspicious`](tests/test_pickle_nested_data.py)<br>[`test_a_multistage_nested_pickle_is_followed`](tests/test_pickle_nested_data.py)<br>[`test_nesting_is_capped_and_reported`](tests/test_pickle_nested_data.py)<br>[`test_a_nested_pickle_inside_a_pytorch_zip_is_found`](tests/test_pickle_nested_data.py)<br>[`test_a_payload_that_runs_before_a_broken_tail_is_found`](tests/test_pickle_nested_data.py)<br>[`test_a_payload_stored_before_the_outer_pickle_breaks_is_found`](tests/test_pickle_nested_data.py)<br>[`test_a_protocol_0_payload_without_stop_is_found`](tests/test_pickle_nested_data.py)<br>[`test_a_nested_pickle_shadowed_callable_is_found`](tests/test_pickle_nested_data.py)<br>[`test_a_legacy_torch_file_stored_as_data_is_scanned`](tests/test_pickle_nested_data.py)<br>[`test_a_payload_given_to_load_from_bytes_is_reported_once`](tests/test_pickle_nested_data.py)<br>[`test_embedded_checkpoints_and_pickles_stored_as_data_share_one_nesting_cap`](tests/test_pickle_nested_data.py)<br>[`test_a_nested_pickle_of_plain_data_is_not_flagged`](tests/test_pickle_nested_data.py)<br>[`test_ordinary_strings_are_not_flagged`](tests/test_pickle_nested_data.py)<br>[`test_random_binary_values_are_not_flagged`](tests/test_pickle_nested_data.py)<br>[`test_plainly_pickled_tensors_and_saved_checkpoints_are_not_flagged`](tests/test_pickle_nested_data.py)<br>[`test_values_past_the_per_file_budget_are_reported_not_skipped`](tests/test_pickle_nested_data.py)<br>[`test_a_spent_budget_is_reported_only_for_values_that_start_like_a_pickle`](tests/test_pickle_nested_data.py)<br>[`test_a_string_past_the_decode_limit_is_decoded_in_part_and_still_checked`](tests/test_pickle_nested_data.py)<br>[`test_random_bytes_do_not_spend_the_budget`](tests/test_pickle_nested_data.py)<br>[`test_t52_pickle_stored_as_data_inside_a_pickle_is_flagged`](tests/test_threat_matrix.py) |
| C44 | Scans pickles compressed with zlib, gzip, bz2, xz or lzma, as `joblib.dump(..., compress=...)`, `pandas.to_pickle` and `gzip.open` write them, and joblib's legacy `ZF` files: the format is read from the bytes, never the name, the pickle inside is decompressed and scanned like any other, concatenated streams are read as the loaders read them, compression inside compression and compressed tar or zip archives are followed, and findings name the compressed layer, so a compressed `os.system` call is critical. | [`test_a_payload_in_a_compressed_pickle_is_critical_and_located`](tests/test_pickle_compressed.py)<br>[`test_a_compressed_pickle_of_plain_data_is_not_flagged`](tests/test_pickle_compressed.py)<br>[`test_the_format_is_read_from_the_bytes_not_the_name`](tests/test_pickle_compressed.py)<br>[`test_every_concatenated_stream_is_read_as_the_loader_reads_it`](tests/test_pickle_compressed.py)<br>[`test_compression_inside_compression_is_followed`](tests/test_pickle_compressed.py)<br>[`test_a_compressed_tar_or_zip_is_scanned_inside`](tests/test_pickle_compressed.py)<br>[`test_the_cli_verdict_on_a_compressed_payload_is_critical`](tests/test_pickle_compressed.py)<br>[`test_t58_payload_in_a_compressed_pickle_is_critical`](tests/test_threat_matrix.py) |
| C45 | Decompresses with a budget of 2 GiB per file, shared by every compressed layer, reading input in chunks: a stream that inflates past it (a decompression bomb), more than 1,024 concatenated streams, a truncated or damaged stream, bytes after the stream that start no other, and compression nested more than 3 layers deep are each reported, and the part read is still scanned. lz4, which joblib writes with the lz4 package and Python's standard library cannot read, is reported as not scanned (AEGIS-P022). | [`test_a_stream_that_inflates_past_the_budget_is_reported_and_bounded`](tests/test_pickle_compressed.py)<br>[`test_the_budget_is_shared_by_every_layer_of_a_file`](tests/test_pickle_compressed.py)<br>[`test_a_decompression_bomb_is_stopped_quickly`](tests/test_pickle_compressed.py)<br>[`test_too_many_concatenated_streams_are_reported`](tests/test_pickle_compressed.py)<br>[`test_a_truncated_stream_is_scanned_as_far_as_it_goes_and_reported`](tests/test_pickle_compressed.py)<br>[`test_compression_nested_past_the_limit_is_reported_not_skipped`](tests/test_pickle_compressed.py)<br>[`test_lz4_which_python_cannot_read_is_reported`](tests/test_pickle_compressed.py)<br>[`test_t59_compressed_pickle_that_cannot_be_read_whole_is_reported`](tests/test_threat_matrix.py) |
| C46 | Reads numpy arrays in joblib files as joblib reads them: on the BUILD of a `joblib.numpy_pickle.NumpyArrayWrapper` the shape, dtype and padding are read from its state, the array bytes are skipped exactly, an object array is scanned as the nested pickle joblib loads, and the scan goes on after the array. Files joblib 1.6 writes (float, integer, boolean, text, bytes, structured, datetime, 0-d, empty, Fortran-order and object arrays, protocols 2 to 5, compressed or not) get no finding from their arrays. The skipped bytes are also scanned as `pickle.load` would read them, up to its first refused opcode; a wrapper whose state cannot be read, whose dtype states a size its type does not have, or whose array runs past the end of the file is not skipped and is reported (AEGIS-P002), so a payload is found after an array, inside an object array and inside the skipped bytes. | [`test_arrays_joblib_writes_get_no_finding`](tests/test_pickle_joblib_arrays.py)<br>[`test_an_sklearn_model_saved_with_joblib_gets_only_its_class_finding`](tests/test_pickle_joblib_arrays.py)<br>[`test_arrays_of_every_protocol_and_both_layouts_get_no_finding`](tests/test_pickle_joblib_arrays.py)<br>[`test_a_payload_after_a_large_array_is_found`](tests/test_pickle_joblib_arrays.py)<br>[`test_a_payload_in_an_object_array_is_found`](tests/test_pickle_joblib_arrays.py)<br>[`test_a_payload_pickle_load_would_read_in_the_skipped_bytes_is_found`](tests/test_pickle_joblib_arrays.py)<br>[`test_a_wrapper_whose_state_cannot_be_read_falls_back_to_reading_every_byte`](tests/test_pickle_joblib_arrays.py)<br>[`test_an_array_that_claims_more_bytes_than_the_file_holds_is_not_skipped`](tests/test_pickle_joblib_arrays.py)<br>[`test_a_dtype_whose_size_disagrees_with_its_type_is_not_trusted`](tests/test_pickle_joblib_arrays.py)<br>[`test_t60_payload_after_a_joblib_array_is_found_and_clean_arrays_are_not_flagged`](tests/test_threat_matrix.py) |
| C47 | Flags a pickle that carries a Python function as bytecode, as dill and cloudpickle write it (AEGIS-P025): calls to `dill._dill._create_code`, cloudpickle's `_builtin_type('CodeType')`, `types.CodeType`, `types.FunctionType` and `marshal.loads` are read without loading the file, and the finding lists the names the code uses and the strings it holds. It is critical when those names include a dangerous module or builtin such as `os` or `eval`, a name that reaches into the interpreter such as `__builtins__` or `__subclasses__`, or the parts of a dangerous global such as `torch` and `load`, or when they cannot be read statically; any other pickled bytecode is high. Code objects nested inside constants are each reported. | [`test_a_dill_function_whose_bytecode_names_os_is_critical`](tests/test_pickle_dill_cloudpickle.py)<br>[`test_a_cloudpickle_function_whose_bytecode_names_os_is_critical_and_keeps_its_runtime_call`](tests/test_pickle_dill_cloudpickle.py)<br>[`test_bytecode_naming_any_dangerous_module_builtin_or_global_is_critical`](tests/test_pickle_dill_cloudpickle.py)<br>[`test_bytecode_that_names_nothing_dangerous_is_high_not_critical`](tests/test_pickle_dill_cloudpickle.py)<br>[`test_a_function_gets_one_finding_for_its_code`](tests/test_pickle_dill_cloudpickle.py)<br>[`test_names_kept_in_the_memo_are_read`](tests/test_pickle_dill_cloudpickle.py)<br>[`test_names_the_scan_cannot_read_are_critical`](tests/test_pickle_dill_cloudpickle.py)<br>[`test_a_function_built_from_code_the_scan_cannot_read_is_critical`](tests/test_pickle_dill_cloudpickle.py)<br>[`test_nested_code_objects_are_each_reported`](tests/test_pickle_dill_cloudpickle.py)<br>[`test_code_built_with_types_codetype_and_dill_load_type_is_reported`](tests/test_pickle_dill_cloudpickle.py)<br>[`test_a_function_built_with_types_functiontype_from_unreadable_code_is_reported`](tests/test_pickle_dill_cloudpickle.py)<br>[`test_the_python_3_8_layout_is_read`](tests/test_pickle_dill_cloudpickle.py)<br>[`test_marshalled_bytecode_is_read_without_unmarshalling`](tests/test_pickle_dill_cloudpickle.py)<br>[`test_the_cli_verdict_on_a_dill_function_that_names_os_is_critical`](tests/test_pickle_dill_cloudpickle.py)<br>[`test_t61_pickled_bytecode_that_names_os_is_critical_and_located`](tests/test_threat_matrix.py) |
| C48 | Flags dill and cloudpickle helpers that act when the file loads: `dill._dill._eval_repr` and `dill._dill._getattr`, which evaluate strings, are critical; `dill._dill._import_module` and cloudpickle's `subimport` are critical when they import a dangerous module by name, such as `os`, and `dill._dill._get_attr` when it reaches a dangerous builtin or attribute. A file that dill opens by name at load (`_create_filehandle`, AEGIS-P026) is high, and critical when it is written: a write mode, dill's file mode, which writes the stored contents, or a mode the scan cannot read. | [`test_dill_helpers_that_evaluate_strings_are_critical`](tests/test_pickle_dill_cloudpickle.py)<br>[`test_a_helper_that_imports_a_dangerous_module_by_name_is_critical`](tests/test_pickle_dill_cloudpickle.py)<br>[`test_dill_get_attr_on_an_imported_module_is_judged_by_what_it_returns`](tests/test_pickle_dill_cloudpickle.py)<br>[`test_a_file_opened_for_reading_at_load_is_high`](tests/test_pickle_dill_cloudpickle.py)<br>[`test_a_file_written_at_load_is_critical`](tests/test_pickle_dill_cloudpickle.py)<br>[`test_t62_file_opened_for_writing_when_a_pickle_loads_is_critical`](tests/test_threat_matrix.py) |
| C49 | Flags a Hydra or OmegaConf target that runs code when a NeMo `.nemo` archive is loaded (its `model_config.yaml`, in an uncompressed or gzipped tar) or a JSON config such as Uni2TS's `config.json` is built (CVE-2025-23304, CVE-2026-22584). A `_target_`, a NeMo `cls` or `target` with `params`, or a top-level `target` is critical (AEGIS-I001) when it names what the pickle scan treats as dangerous, such as `os.system`, `builtins.exec` or `torch.load`, reaches such a name as an attribute of another module, as in Unit 42's `nemo.core.classes.common.os.system` and `enum.bltns.eval`, or is a Hydra helper such as `hydra.utils.instantiate`. A `!!python/` tag that names such a callable is critical too. Nothing is imported or built. | [`test_a_nemo_config_whose_target_runs_a_command_is_critical`](tests/test_configscan.py)<br>[`test_every_form_of_a_dangerous_target_is_critical`](tests/test_configscan.py)<br>[`test_a_python_tag_naming_a_dangerous_callable_is_critical`](tests/test_configscan.py)<br>[`test_a_dangerous_target_in_a_json_config_is_critical`](tests/test_configscan.py)<br>[`test_a_nemo_aligner_target_that_reaches_code_is_still_critical`](tests/test_configscan.py)<br>[`test_the_cli_verdict_on_a_crafted_nemo_is_critical`](tests/test_configscan.py)<br>[`test_t63_nemo_config_target_that_runs_code_is_critical`](tests/test_threat_matrix.py) |
| C50 | Reports a config target outside the prefixes NeMo's own `safe_instantiate` allows, plus Uni2TS and NVIDIA's NeMo-Aligner (AEGIS-I002, medium), and a target the scan cannot judge (AEGIS-I003, medium): built by interpolation, not a string or not a dotted name, a duplicate key, a `!!python/` tag, or a config not read whole, whose text is then searched for target keys. A NeMo ASR config whose targets are all `nemo.collections`, `torch.optim`, `lightning.pytorch`, `torchmetrics` or `omegaconf` classes is not flagged, nor are ordinary keys such as `alsd_max_target_len`. | [`test_a_target_outside_the_allowlist_is_reported_for_inspection`](tests/test_configscan.py)<br>[`test_a_target_the_scan_cannot_resolve_is_reported`](tests/test_configscan.py)<br>[`test_a_config_not_read_whole_is_reported`](tests/test_configscan.py)<br>[`test_a_benign_nemo_config_is_not_flagged`](tests/test_configscan.py)<br>[`test_nvidia_nemo_aligner_targets_from_real_configs_are_not_reported`](tests/test_configscan.py)<br>[`test_a_json_file_with_no_target_is_read_without_a_finding`](tests/test_configscan.py)<br>[`test_t64_config_target_outside_the_allowlist_is_reported`](tests/test_threat_matrix.py)<br>[`test_t65_config_target_the_scan_cannot_resolve_is_reported`](tests/test_threat_matrix.py) |
| C54 | `aegis scan <folder>` walks directories iteratively without following symlinks outside the folder or looping, scans every regular file with the existing per-file scanners and repo-file hooks, reports hidden directories (including `.git`), hidden files, symlinks, special files, oversized files and unreadable entries as `AEGIS-X004`, and never exits 0 when any entry could not be read. | [`test_t70_folder_scan_reports_unscanned_hidden_and_symlink_entries`](tests/test_threat_matrix.py) |
| C55 | `aegis scan hf://` fetches small repository text files (`config.json`, `tokenizer_config.json`, `tokenizer.json`, `chat_template.jinja`, `additional_chat_templates/*`, `MLmodel`, `*.yaml`) whole up to 16 MiB and routes them through `aegis.repofiles.check_repo_text_file`, reporting any file past the cap as `AEGIS-X005` instead of skipping it. | [`test_t71_remote_text_file_past_cap_is_reported_and_yaml_checked`](tests/test_threat_matrix.py) |
| C57 | Detects `tokenizer.json` tampering via `aegis/tokenscan.py` plugged into `REPO_FILE_CHECKS`: BPE merge membership inconsistencies against `model.vocab` (`AEGIS-V001`, high, quarantine; both string and list merge formats, without assuming ID ordering so SentencePiece-converted tokenizers stay clean), `added_tokens` mismatches or conflicts (`AEGIS-V002`, medium), and URL, shell-command or JSON tool-call payload strings after normalizing `Ġ`/`▁` space markers (`AEGIS-V003`, medium). | [`test_t73_tampered_tokenizer_breaks_bpe_merges_and_flags_mismatches`](tests/test_threat_matrix.py)<br>[`test_tampered_token_breaks_bpe_merges_and_reports_count`](tests/test_tokenscan.py) |
| C58 | **Known limit:** A consistent rewrite of both `model.vocab` and `model.merges` in `tokenizer.json` evades BPE merge consistency checking because every merge remains valid against the rewritten vocabulary (T74). | [`test_t74_consistent_merge_rewrite_is_a_documented_gap`](tests/test_threat_matrix.py) |
| L01 | **Known limit:** Random bits hidden in the low mantissa bits cannot be detected by any static statistic. Only `aegis disarm` removes them. | [`test_t02_random_lsb_payload_is_a_documented_blind_spot_and_disarm_removes_it`](tests/test_threat_matrix.py) |
| L04 | **Known limit:** A payload covering about 10% of a packed 4-bit tensor stays under the packed-entropy threshold and is not detected, because the entropy is measured over the whole tensor. The AWQ and bitsandbytes 4-bit limits sit 0.06 and 0.08 bits above clean models; for bitsandbytes NF4 this is inherent, because its levels are chosen so that clean weights fill them evenly. GPTQ and AWQ tensors are judged only when the repo's quantize_config.json or config.json sits next to the weights and gives a calibrated width; without it, and for 2- or 3-bit GPTQ and 2- or 8-bit AWQ, the packed rule does not run. In a 4-bit MLX tensor under about 400,000 values, a 1% block of random values is caught by none of the MLX rules, and 3- and 6-bit MLX layers are not judged. | [`test_t42_half_overwritten_packed_tensor_without_a_calibrated_format_is_flagged`](tests/test_threat_matrix.py)<br>[`test_without_the_repo_config_a_gptq_tensor_is_not_assumed_packed`](tests/test_threat_matrix.py)<br>[`test_t41_small_payload_in_packed_tensor_is_flagged`](tests/test_threat_matrix.py)<br>[`test_t49_one_percent_payload_in_a_small_mlx_int4_weight_is_flagged`](tests/test_threat_matrix.py) |
| L05 | **Known limit:** An `aegis fuzz` flag does not separate backdoored models from clean ones in the CIFAR-10 benchmark ([backdoor_eval.md](docs/backdoor_eval.md)): at the default threshold of 4.0 it flagged 4 of 4 clean models (spike ratios 7.0 to 13.3) and 5 of 6 implanted backdoors (spike ratios 2.4 to 8.2). | [`test_fuzzer_false_alarm_limit_matches_the_benchmark_results`](tests/test_backdoor_eval.py) |
| L07 | **Known limit:** A sampled weight scan (`--weights sample`) reads only part of each large tensor, so a payload between the slices it reads is not seen: 64 KiB of random values in a 4 MiB tensor, outside the sampled slices, raises no finding, although `--weights full` and a local scan flag it (T55). Packed, quantized and integer tensors are not sampled, and GGUF weights are not read remotely in any mode. | [`test_tensors_the_float_rules_do_not_cover_are_listed_as_not_sampled`](tests/test_hub_sample.py)<br>[`test_gguf_weights_are_not_sampled`](tests/test_hub_sample.py)<br>[`test_t55_fixture_is_flagged_by_the_local_scan`](tests/test_threat_matrix.py)<br>[`test_t55_payload_between_sampled_slices_is_flagged`](tests/test_threat_matrix.py) |

<!-- claims:end -->

---

## Quick start

Requirements: Python 3.10+, [Rust](https://rustup.rs/) and [maturin](https://github.com/PyO3/maturin).

```bash
git clone https://github.com/KrishG7/Aegis-Tensor.git
cd Aegis-Tensor
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip maturin
maturin develop --release          # builds the Rust core
pip install -e ".[engines]"        # optional: Fickling and ModelScan as extra engines
aegis doctor
```

Both engines install on Python 3.10–3.12. ModelScan has no release for Python 3.13 or newer, so
there the `engines` extra installs Fickling only.

Prebuilt wheels, attached to each GitHub release, need no Rust. Every one is built and tested on
its own platform on every pull request: Linux (glibc and musl/Alpine) and Windows on x86-64 and
ARM64, and macOS on Apple silicon and Intel. On Windows, `--trust-pickle` is refused, because no
sandbox is available there; every other command works.

## Scanning

```bash
aegis scan model.gguf                                  # text report and verdict
aegis scan a.safetensors b.pt --format json            # findings document (docs/schema/findings-v1.schema.json)
aegis scan model.safetensors --format sarif > aegis.sarif   # SARIF 2.1.0 for GitHub code scanning
```

### Scanning before you download

Inspect Hugging Face repositories before downloading checkpoints over the network:

```bash
aegis scan hf://org/repo
aegis scan hf://org/repo@revision
```

Aegis resolves the revision to a pinned commit SHA and inspects files using HTTP range requests:
- **safetensors**: reads only the header length and header bytes (capped at 100 MB).
- **GGUF**: incrementally fetches and parses metadata and chat templates (capped at 64 MB).
- **Pickle files** (`.bin`, `.pt`, `.pth`, `.pkl`, `.ckpt`): the same pickle scan as a local file, read in place through range requests. A PyTorch zip checkpoint is read from its zip index and non-tensor entries (`data.pkl`), never its tensor storages; a legacy checkpoint only up to its storages. A file that would need more than 64 MiB is reported as needing a download.
- **Repository checks**: flags repositories requiring `trust_remote_code=True` (containing custom Python code or `auto_map`).

**Limits:** tensor statistics are not computed remotely; they require local weight bytes. Remotely, the CRC of a zip checkpoint's tensor storages is not checked, because the storages are not fetched. Model formats without remote range inspection support (such as ONNX, Keras, HDF5, numpy arrays, and archives) are not inspected remotely and are reported with a warning to download before scanning.

The scanner is chosen from each file's leading bytes, never its extension. What each format gets:

- **safetensors**: tensor rules on every float tensor, the packed-value rule on quantized tensors
  (GPTQ, AWQ, bitsandbytes 4-bit and FP8), plus header checks (oversized `__metadata__`, whitespace
  in the header, oversized tensor names, credentials).
- **GGUF**: chat templates are parsed with Jinja's parser, never rendered, and every attribute and item
  lookup is traced. F32/F16/BF16 tensors get the tensor rules. Metadata is checked for credentials.
- **PyTorch and other pickles** (raw, zip, legacy tar, numpy, 7z): the pickle stack and memo are simulated
  statically, and every imported global is checked against an allowlist. Nothing is unpickled.
- **Keras** (`.keras`, HDF5) and **ONNX**: `Lambda` layers, custom objects, external-data paths and custom
  operators are flagged, and unquantized tensors get the tensor rules.

The tensor rules flag:
- float values that were overwritten (a near-uniform sign/exponent byte lane, non-finite or implausibly
  large values);
- structured data in the least significant mantissa bits;
- whole-tensor entropy above `--entropy-threshold`;
- packed quantized weights whose unpacked values are near-uniform (GPTQ and AWQ need the repo's
  `quantize_config.json` or `config.json` next to the weights; see L04);
- a payload split across float tensors of fewer than 256 elements, which are pooled by dtype and
  checked together, in every format with tensor statistics (C22);
- optionally, a Benford's-law deviation (`--benford-threshold`, off by default).

Each finding has a rule ID (`AEGIS-T002` and so on); the full list is `RULES` in
[`aegis/findings.py`](aegis/findings.py).

The thresholds are in [`aegis/thresholds.py`](aegis/thresholds.py), and their false-positive rates on
public models are in [docs/calibration.md](docs/calibration.md).

**Optional engines.** If Fickling or ModelScan is installed, `aegis scan` runs it on the same file and folds
the result into the verdict. A disagreement with Aegis is itself a finding. Choose engines with
`--engines auto|none|fickling,modelscan`.

**Exit codes:**
- `0`: no finding at or above `--fail-on` (default `medium`);
- `1`: there are findings;
- `2`: a file could not be scanned.

A ready-to-copy pull-request workflow is in
[`examples/github-actions/aegis-model-scan.yml`](examples/github-actions/aegis-model-scan.yml).

## Disarming

```bash
aegis disarm model.safetensors              # writes model.disarmed.safetensors
aegis disarm model.gguf                     # F32/F16/BF16 tensors; quantized blocks are reported
```

Disarm rounds away the lowest mantissa bits of every F32, F16 and BF16 tensor. That destroys payloads hidden
there without needing to find them. It does not need PyTorch.

- **Widths:** `--low-bits` is clamped per dtype to a safe maximum (float32 16, float16 4, bfloat16 2), and a
  width that would reach the exponent is always refused.
- **safetensors:** the header is rewritten compactly, which removes any whitespace channel.
- **GGUF:** quantized tensors are left unchanged and reported, because their low-order bits *are* the
  weights.
- **Quality cost:** measured in [docs/disarm_impact.md](docs/disarm_impact.md).

## Reporting what you find

```bash
aegis report-bundle model.pkl     # writes ./aegis-report-model-<timestamp>/ for you to review
```

Aegis never reports anything itself. The bundle holds three files:
- a draft `REPORT.md` that says where the report should go;
- `manifest.json`, with file hashes, the repository URL and the revision;
- `findings.json`.

Clearly malicious files go to the platform first. Accidental problems, such as an insecure pickle format or
a leaked key, go privately to the owner. [SECURITY.md](SECURITY.md) has the full process.

## Backdoor fuzzing

Fuzzing needs PyTorch, and `--hf-config` also needs Hugging Face `transformers`:

```bash
pip install -e ".[fuzzer]"         # PyTorch
pip install transformers           # only for --hf-config
```

```bash
aegis fuzz model.safetensors --hf-config bert-base-uncased                    # architecture from a HF config
aegis fuzz model.safetensors --arch mypkg.models:Net --input-shape 1,3,32,32    # your own class
aegis fuzz untrusted.pt --trust-pickle --input-shape 1,10                     # pickled module, sandboxed
```

Weights are loaded from safetensors into an architecture you trust, so no code from the file runs.
`--trust-pickle` unpickles inside a sandboxed subprocess. Residual risk is in
[docs/FUZZ_SAFETY.md](docs/FUZZ_SAFETY.md).

**Exit codes:**
- `0`: no layer spiked above `--spike-threshold`;
- `1`: a trojan is suspected (read it with L05 below);
- `2`: the model could not be loaded or fuzzed (missing file or a directory, unsupported format, no
  PyTorch, bad arguments, a model that cannot be built, a refused pickle or TorchScript file, a
  sandbox failure, a crash during fuzzing, or a `--output-json` path that cannot be written).

Because of L05, gating CI on exit `1` will fail on many clean models. Treat it as a prompt to look
closer, not as proof of a backdoor.

**Known limit (L05):** a flag from `aegis fuzz` is not evidence of a backdoor. In the CIFAR-10
benchmark ([docs/backdoor_eval.md](docs/backdoor_eval.md)), at the default threshold of 4.0 it
flagged 4 of 4 clean models (spike ratios 7.0 to 13.3) and 5 of 6 implanted backdoors (spike
ratios 2.4 to 8.2).

## Known limits

The rows marked **Known limit** in the claims table, and every entry in
[docs/KNOWN_BYPASSES.md](docs/KNOWN_BYPASSES.md), are what a scan does not see. Some payloads, such as
random bits in the low mantissa bits (L01), cannot be found by any static test.
[docs/UNDETECTABLE_PAYLOADS.md](docs/UNDETECTABLE_PAYLOADS.md) explains why such a payload needs code
to extract and run it, which routes that code can take and which of them Aegis checks, and what
protects you instead: `aegis disarm`, comparing the hashes from `aegis report-bundle` with the
publisher's, and quantizing the publisher's float weights yourself.

## Out of scope

Aegis checks files. Jailbreaks, prompt injection and other behaviour of a *running* chatbot or agent need a
red-teaming tool such as garak or PyRIT. Data poisoning needs the training pipeline.

---

## Architecture

| Part | What it does |
|---|---|
| Rust core (`src/lib.rs`, `aegis_core`) | Memory-maps safetensors files and computes the tensor statistics in parallel (rayon), including unpacking quantized tensors. Exposed to Python with PyO3 |
| `aegis/cli.py` | The `aegis` command: `scan`, `disarm`, `fuzz`, `report-bundle`, `doctor` |
| `aegis/formatscan.py`, `aegis/secrets.py`, `aegis/packedformat.py` | safetensors header checks, credential detection, and which tensors are packed (from the repo config) |
| `aegis/picklescan.py` | Static pickle and container analysis |
| `aegis/modelformats.py`, `aegis/templatescan.py` | GGUF, Keras, ONNX scanners and chat-template analysis |
| `aegis/hub.py` | `hf://` scanning with HTTP range requests, before download |
| `aegis/disarm.py` | Bit rounding for safetensors and GGUF |
| `aegis/thresholds.py`, `aegis/severity.py` | Default thresholds, rule severities and exit codes |
| `aegis/findings.py`, `aegis/verdict.py`, `aegis/atlas.py` | Findings schema, SARIF, verdicts, ATLAS and OWASP references |
| `aegis/engines.py`, `aegis/bundle.py` | Optional engines and report bundles |
| `aegis/fuzzer.py`, `aegis/modelload.py`, `aegis/sandbox.py`, `aegis/sandbox_worker.py` | Backdoor fuzzing and safe model loading |
| `benchmarks/` | Calibration on public models, disarm quality impact, backdoor detection, and the rules fingerprint that ties results to the code |
| `scripts/claims.py` | Checks the claims register against the README, the tests and the benchmark results |

Further documents:
- [Threat matrix](docs/THREAT_MATRIX.md): every threat, how it is detected, and its test
- [Known bypasses and limits](docs/KNOWN_BYPASSES.md)
- [Payloads no statistic can detect](docs/UNDETECTABLE_PAYLOADS.md), and what protects you from them
- [Design decisions](docs/DECISIONS.md)
- Benchmarks: [calibration](docs/calibration.md), [disarm quality impact](docs/disarm_impact.md),
  [backdoor detection](docs/backdoor_eval.md), [performance](docs/performance.md),
  [detection compared with picklescan, ModelScan and Fickling](docs/comparison.md),
  [pickle scan on popular PyTorch checkpoints](docs/pickle_checkpoints.md)
- [Fuzzing safety](docs/FUZZ_SAFETY.md)
- [Research compendium](docs/RESEARCH_COMPENDIUM.md) and
  [research v3: extending Aegis across the AI supply chain](docs/RESEARCH_V3.md)
- [Contributing](CONTRIBUTING.md) and [security policy](SECURITY.md)
- Design history (earlier plans, kept for the record): [requirements](docs/REQUIREMENTS.md),
  [architecture](docs/ARCHITECTURE.md), [tech stack](docs/TECH_STACK.md), [phases](docs/PHASES.md),
  [team allocation](docs/TEAM_ALLOCATION.md), [team plan](docs/TEAM_PLAN.md)

## 👥 Engineering team

| Contributor | Focus Area | GitHub |
| :--- | :--- | :--- |
| **Krish Gupta** | Lead Architect, Rust Core & FFI Bridge | [@KrishG7](https://github.com/KrishG7) |
| **Himanshu Chhillar** | Cryptanalysis, Shannon Entropy & Benford's Law | [@HimanshuChhillar](https://github.com/HimanshuChhillar) |
| **Daksh Dahiya** | Dynamic Activation Fuzzing & Hook Instrumentation | [@7dxksh7](https://github.com/7dxksh7) |
| **Amandeep Singh** | CLI UX, Reporting, Benchmarking & CI/CD | [@Amandeep-bajwa](https://github.com/Amandeep-bajwa) |
| **Mukul Chauhan** | Project Presentation & Documentation Support | [@Mukul09800](https://github.com/Mukul09800) |

## 📄 License

Licensed under the [Apache License, Version 2.0](LICENSE).
