# Payloads No Statistic Can Detect

Some payloads hidden in model weights cannot be found by Aegis, or by any other test that reads
the file. This page says which ones, why that does not leave you without a defence, and what to do
instead. Each statement names the test, the measurement or the outside reference behind it. Claim
IDs (C.., L..) refer to the claims table in the [README](../README.md), and T.. to rows of
[THREAT_MATRIX.md](THREAT_MATRIX.md).

## What cannot be detected

The rules are public, and the attacker is assumed to know every one of them
([DECISIONS.md](DECISIONS.md), D2). A payload shaped to look like real weights is then out of reach
of any rule:

- **Random bits in the low mantissa bits (T02, L01).** Encrypted or compressed data looks random,
  and so do the lowest mantissa bits of trained weights. In
  `test_t02_random_lsb_payload_is_a_documented_blind_spot_and_disarm_removes_it`, random bits
  replace the lowest 4 bits of every float32 value of a tensor, and the scan reports nothing.
- **Bits above the disarm width,** shaped to stay under every public threshold. They are neither
  detected nor removed ([KNOWN_BYPASSES.md](KNOWN_BYPASSES.md), "Tensor data").
- **Part of a packed quantized tensor (T41, T49b, L04).** A payload covering about 10% of a 4-bit
  tensor stays under the packed-entropy limit, and a 1% block in a 4-bit MLX tensor under about
  400,000 values is caught by none of the MLX rules. Both are strict xfail tests
  (`test_t41_small_payload_in_packed_tensor_is_flagged`,
  `test_t49_one_percent_payload_in_a_small_mlx_int4_weight_is_flagged`).

For these payloads a verdict of NO KNOWN FINDINGS tells you nothing. The defences below work
whether or not such a payload is in the file.

## A payload in the weights does nothing on its own

Weights are numbers. Running a model does arithmetic on them; it does not execute bytes hidden
among them. A hidden payload acts only when some code reads it back out of the tensors, decodes it
and runs it, and that code has to reach your machine by some route. MaleficNet 2.0 is an example:
its decoder recovers the payload from the weights, and the decoder itself is injected into the
architecture description of a PyTorch archive, which `torch.load` deserializes (Hitaj et al.,
[arXiv 2403.03593](https://arxiv.org/abs/2403.03593), section IV-C). A file built to crash or
exploit the loader's parser is a different attack (T09, T28).

So the place to stop such a payload is the route its decoder takes. Aegis checks the routes that
travel with model files:

| Route for the decoder | What Aegis does | Evidence |
|---|---|---|
| A pickle in the model file: PyTorch zip and legacy tar checkpoints, raw pickles, numpy object arrays, 7z archives | Simulates the pickle without unpickling it and checks every imported global against an allowlist. Code-execution primitives are CRITICAL; callables assembled from the memo or built at runtime are resolved; a torch or numpy global outside the allowlist is reported, not allowed | C01, C02, C03, C21, C38; `test_unlisted_torch_and_numpy_globals_are_reported_not_silently_allowed` |
| A GGUF chat template | Parsed with Jinja's parser and never rendered. Template injection, including the evasions an attacker who knows the rules would try, is CRITICAL | C04 |
| A Keras `Lambda` layer or custom object, an ONNX custom operator | Flagged | C08 |
| Python code in the repository, run by `trust_remote_code=True` (`.py` files, or `auto_map` in the config) | `aegis scan hf://org/repo` flags the repository once, before anything is downloaded. A scan of a local file reads that file, not the Python files next to it, so scan the repository as well | C30 (T46) |

Two routes are outside any model file, and Aegis does not check them:

- **A package you have installed.** A decoder can ship in a Python package and read its payload
  from ordinary-looking data. The model file then runs nothing unless that package is installed
  ([KNOWN_BYPASSES.md](KNOWN_BYPASSES.md), the T51 row). Install only packages you have reason to
  trust.
- **Code you run yourself,** such as a loading script from the same source as the model. Read it
  before you run it, or do not run it.

Independently of all routes, `aegis disarm` removes whatever is stored in the low mantissa bits of
F32, F16 and BF16 tensors, found or not (C09). At its default width it changed ViT ImageNet top-1
by +0.00 points, BERT SST-2 accuracy by +0.00 points, GPT-2 WikiText perplexity by +0.00 (float32)
and +0.10 (float16), and Qwen2.5-0.5B perplexity by +0.12 (bfloat16) (C11,
[disarm_impact.md](disarm_impact.md)). It does not touch the bits above its width or quantized
tensors.

## Check that the file is the publisher's

A payload shaped like weights cannot be told apart from the original weights by inspection, but a
changed file can be told apart from the original file by its hash. If the SHA-256 of your copy
matches the publisher's, no mirror, re-upload or download path changed it on the way.

`aegis report-bundle` writes `manifest.json` with the SHA-256 and size of each file, and the
repository URL and revision it came from. For a file in the Hugging Face cache, the repository and
revision are read from the cache path. It does this for a file with no findings too, and it sends
nothing (C20; `test_report_bundle_packages_hashes_source_and_findings_without_the_model`,
`test_report_bundle_of_a_file_with_no_findings_records_its_hash_for_comparison`).

```bash
aegis report-bundle ~/.cache/huggingface/hub/models--<org>--<name>/snapshots/<revision>/model.safetensors
```

Compare the `sha256` in `manifest.json` with a hash from the publisher. Where the publisher's
repository stores the file with Git LFS, the pointer file holds it: its `oid sha256:` line is the
SHA-256 of the file's content
([Git LFS specification](https://github.com/git-lfs/git-lfs/blob/main/docs/spec.md)). Take it from
the publisher's own repository at the revision in the manifest, never from the copy you are
checking.

What the result means:

- **A match** shows that you have the publisher's file. It does not show that the publisher is
  honest: the attacker may be the publisher ([DECISIONS.md](DECISIONS.md), D2). Aegis does not
  verify who published a file (THREAT_MATRIX section F, "Supply-chain identity"). If the publisher
  signs its models, for example with OpenSSF Model Signing, verify the signature with the signer's
  tool ([RESEARCH_V3.md](RESEARCH_V3.md), "Signatures and BOMs can be verified offline, but they prove
  origin, not intent").
- **A mismatch** means the file is not the one the publisher released. Treat it as a file from an
  unknown source, and get the publisher's file instead.

## Quantize locally from the publisher's float weights

The defences above are weakest for quantized files:

- `aegis disarm` leaves quantized tensors unchanged, because their low-order bits are the weights
  ([DECISIONS.md](DECISIONS.md), D6; `test_gguf_float_tensors_are_disarmed_and_everything_else_is_kept`).
- The packed-value rules miss partial payloads (L04, above).
- A quantization published by someone other than the model's publisher has no publisher's hash to
  compare with.

If the publisher releases float weights, start from those instead:

1. Download the float weights (safetensors) at a pinned revision and compare their hashes with the
   publisher's (above).
2. Run `aegis scan` on them, then `aegis disarm` (C09, C11).
3. Quantize the disarmed copy yourself, with the converter of the runtime you use, for example
   [llama.cpp](https://github.com/ggml-org/llama.cpp) for GGUF or
   [mlx-lm](https://github.com/ml-explore/mlx-lm) for MLX.
4. Run `aegis scan` on the result. A GGUF file carries a chat template, and Aegis checks it (C04).

This takes the third party out of the chain. It does not protect against a publisher who crafts
the float weights so that the model misbehaves only after it is quantized: Egashira et al. publish
such a full-precision model, which looks benign, and the harm appears in its quantized version
([arXiv 2405.18137](https://arxiv.org/abs/2405.18137)). NIST AI 100-2e2025, section 4.2.4, describes
the same class of attack, and no scan of either file is known to detect it
([RESEARCH_V3.md](RESEARCH_V3.md), "Model-level threats: what no file scan can settle").

## In short

1. Read NO KNOWN FINDINGS as "nothing known was found", never as a clearance.
2. Scan the repository with `aegis scan hf://` before download, so pickles, chat templates and
   `trust_remote_code` are checked before anything runs.
3. Compare the hashes from `aegis report-bundle` with the publisher's.
4. Run `aegis disarm` on every file in a format it supports.
5. Prefer the publisher's float weights, and quantize them yourself.
