# Test data

Files that tests read but cannot generate at test time.

| File | What it is | How it was made |
| --- | --- | --- |
| `sarif-schema-2.1.0.json` | The SARIF 2.1.0 JSON schema, for validating `--format sarif` output offline. | Vendored from oasis-tcs/sarif-spec @ 1742a253 (see tests/test_reporting.py). |
| `torchscript_linear.pt` | A TorchScript archive of `torch.nn.Linear(4, 2)`, for the tests that check `aegis fuzz` refuses TorchScript. It is never loaded. | `torch.manual_seed(0); torch.jit.save(torch.jit.script(torch.nn.Linear(4, 2)), "torchscript_linear.pt")` under PyTorch 2.15. PyTorch 2.16 removed `torch.jit.save` and `torch.jit.script`, so it cannot be written at test time any more. |
| `joblib/arrays.joblib`, `joblib/arrays_protocol2.joblib`, `joblib/arrays_zlib.joblib` | A dict of numpy arrays (float64, Fortran-order float32, int16, bool, `U10`, `S8`, structured with a subarray field, datetime64, 0-d, empty, object) as `joblib.dump` writes it: default protocol, protocol 2, and `compress=3` (zlib). For the joblib array tests (T60); joblib is not a test dependency. | joblib 1.6.0, numpy 2.4.6: `joblib.dump(arrays, path)`, with `protocol=2` and with `compress=3` (rng `default_rng(0)`). |
| `joblib/logistic_regression.joblib` | A fitted scikit-learn `LogisticRegression` as `joblib.dump` writes it. | scikit-learn 1.9.1, joblib 1.6.0: `joblib.dump(LogisticRegression().fit(X, y), path)` on 40 random rows. |
