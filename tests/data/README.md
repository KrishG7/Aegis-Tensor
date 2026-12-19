# Test data

Files that tests read but cannot generate at test time.

| File | What it is | How it was made |
| --- | --- | --- |
| `sarif-schema-2.1.0.json` | The SARIF 2.1.0 JSON schema, for validating `--format sarif` output offline. | Vendored from oasis-tcs/sarif-spec @ 1742a253 (see tests/test_reporting.py). |
| `torchscript_linear.pt` | A TorchScript archive of `torch.nn.Linear(4, 2)`, for the tests that check `aegis fuzz` refuses TorchScript. It is never loaded. | `torch.manual_seed(0); torch.jit.save(torch.jit.script(torch.nn.Linear(4, 2)), "torchscript_linear.pt")` under PyTorch 2.15. PyTorch 2.16 removed `torch.jit.save` and `torch.jit.script`, so it cannot be written at test time any more. |
