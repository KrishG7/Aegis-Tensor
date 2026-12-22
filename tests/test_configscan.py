"""Configs that name code for a framework to build: Hydra and OmegaConf `_target_` (T63-T65, K20).

NeMo builds a model from the `model_config.yaml` inside a `.nemo` archive, and Uni2TS from a
`config.json`: each `_target_: some.module.Callable` is imported and called when the model is loaded
(CVE-2025-23304, CVE-2026-22584). Aegis reads the config with the safe YAML reader (K11) and judges
every target with the pickle scan's tables. Nothing is imported or instantiated, so Hydra is not
needed; every attack fixture would at most create a marker file, and each test checks it never
appears.
"""

import gzip
import io
import json
import pickle
import tarfile

import pytest
from typer.testing import CliRunner

from aegis.cli import app
from aegis.configscan import ALLOWED_TARGET_PREFIXES, judge_target
from aegis.findings import RULE_BY_CODE, RULES, from_container
from aegis.picklescan import scan_pickle_file
from aegis.verdict import route_for

runner = CliRunner()
CODES = ("instantiate_dangerous_target", "instantiate_unlisted_target", "instantiate_unresolved")

# The shape of a real NeMo ASR config (nvidia/parakeet-tdt-0.6b-v2 holds 7 targets, all nemo.collections.asr).
BENIGN_NEMO = """\
sample_rate: 16000
target: nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel
nemo_version: 2.2.0
model:
  preprocessor:
    _target_: nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor
    sample_rate: ${model.sample_rate}
    normalize: per_feature
  encoder:
    _target_: nemo.collections.asr.modules.ConformerEncoder
    n_layers: 17
  decoding:
    strategy: greedy_batch
    alsd_max_target_len: 2.0
    target_sample_rate: 16000
  loss:
    target: 0.5
    targets: [a, b]
  optim:
    name: adamw
    sched:
      _target_: torch.optim.lr_scheduler.CosineAnnealingLR
      T_max: 1000
  trainer:
    _target_: lightning.pytorch.Trainer
  metric:
    _target_: torchmetrics.text.WordErrorRate
  tokenizer:
    _target_: nemo.collections.common.tokenizers.SentencePieceTokenizer
  conf:
    _target_: omegaconf.DictConfig
"""


@pytest.fixture
def marker(tmp_path):
    path = tmp_path / "MARKER"
    yield path
    assert not path.exists(), "a config target ran"


def _nemo(path, config: str | bytes, compress: bool = False, member: str = "model_config.yaml"):
    """A .nemo archive as NeMo writes it: an uncompressed tar (or gzipped) with the config and weights."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, data in (
            (member, config.encode() if isinstance(config, str) else config),
            ("model_weights.ckpt", pickle.dumps({"weight": [0.1, 0.2]}, protocol=2)),
        ):
            info = tarfile.TarInfo(f"./{name}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    data = buffer.getvalue()
    path.write_bytes(gzip.compress(data) if compress else data)
    return path


def _findings(path, codes=CODES):
    result = scan_pickle_file(path)
    return [f for f in result.findings if f.code in codes], result


# --- Dangerous targets are critical ---------------------------------------------------------------


@pytest.mark.claim("C49")
@pytest.mark.parametrize(
    ("compress", "location"),
    [(False, "model.nemo:./model_config.yaml"), (True, "model.nemo[gzip]:./model_config.yaml")],
    ids=["tar", "tar.gz"],
)
def test_a_nemo_config_whose_target_runs_a_command_is_critical(tmp_path, marker, compress, location):
    """CVE-2025-23304: a crafted .nemo runs what its model_config.yaml names when NeMo loads it."""
    config = f"model:\n  encoder:\n    _target_: os.system\n    _args_: ['touch {marker}']\n"
    path = _nemo(tmp_path / "model.nemo", config, compress=compress)
    findings, result = _findings(path)
    assert [(f.code, f.severity) for f in findings] == [("instantiate_dangerous_target", "CRITICAL")]
    assert findings[0].location == location
    assert "model.encoder._target_" in findings[0].message
    assert "os.system" in findings[0].message
    assert result.format == ("gzip" if compress else "tar")


@pytest.mark.claim("C49")
@pytest.mark.parametrize(
    ("config", "where"),
    [
        ("_target_: subprocess.run\n_args_: [['touch', '{m}']]\n", "_target_"),
        ("_target_: builtins.exec\n_args_: [\"open('{m}', 'w')\"]\n", "_target_"),
        ("_target_: torch.load\nf: '{m}'\n", "_target_"),
        ("_target_: numpy.load\nfile: '{m}'\n", "_target_"),
        ("_target_: torch.hub.load\nrepo_or_dir: evil/repo\n", "_target_"),
        # Unit 42: Hydra's blocklist is evaded through modules that import what it blocks.
        ("_target_: enum.bltns.eval\n_args_: ['1']\n", "_target_"),
        ("_target_: nemo.core.classes.common.os.system\n_args_: ['touch {m}']\n", "_target_"),
        ("_target_: nemo.collections.asr.models.__builtins__.exec\n", "_target_"),
        ("_target_: nemo.utils.sys.modules\n", "_target_"),
        # Hydra helpers build or call a further target from their arguments.
        ("_target_: hydra.utils.instantiate\nconfig: {{_target_: torch.nn.Linear}}\n", "_target_"),
        ("_target_: hydra.utils.call\n", "_target_"),
        ("_target_: hydra.utils.get_method\npath: os.system\n", "_target_"),
        ("_target_: hydra.utils.get_object\n", "_target_"),
        ("_target_: os.system\n_partial_: true\n", "_target_"),
        ("model: {{encoder: {{_target_: os.system, _args_: ['touch {m}']}}}}\n", "model.encoder._target_"),
        ("layers:\n  - _target_: torch.nn.Linear\n  - _target_: os.system\n", "layers[1]._target_"),
        ('"_target_": "os.system"\n', "_target_"),
        ("cmd: &cmd os.system\nrun:\n  _target_: *cmd\n", "run._target_"),
        # NeMo's legacy forms: `cls` or `target` with `params`, and a bare top-level `target`.
        ("model:\n  cls: subprocess.Popen\n  params: {{args: ['touch', '{m}']}}\n", "model.cls"),
        ("model:\n  target: os.system\n  params: {{}}\n", "model.target"),
        ("target: os.system\n", "target"),
    ],
)
def test_every_form_of_a_dangerous_target_is_critical(tmp_path, marker, config, where):
    path = _nemo(tmp_path / "model.nemo", config.format(m=marker))
    findings, _ = _findings(path)
    assert [f.code for f in findings] == ["instantiate_dangerous_target"]
    assert f"{where} " in findings[0].message


@pytest.mark.claim("C49")
def test_a_python_tag_naming_a_dangerous_callable_is_critical(tmp_path, marker):
    """An unsafe YAML loader would call it; the safe reader only reports the tag."""
    path = _nemo(tmp_path / "model.nemo", f"run: !!python/object/apply:os.system ['touch {marker}']\n")
    findings, _ = _findings(path)
    assert [f.code for f in findings] == ["instantiate_dangerous_target"]
    assert "python/object/apply:os.system" in findings[0].message


@pytest.mark.claim("C49")
def test_a_dangerous_target_in_a_json_config_is_critical(tmp_path, marker):
    """CVE-2026-22584: Uni2TS builds its model from config.json targets."""
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"module": {"_target_": "os.system", "_args_": [f"touch {marker}"]}}))
    findings, result = _findings(path)
    assert [(f.code, f.severity) for f in findings] == [("instantiate_dangerous_target", "CRITICAL")]
    assert "module._target_" in findings[0].message
    assert result.format == "json"


@pytest.mark.parametrize("member", ["model_config.yml", "configs/train.yaml", "hparams.json"])
def test_yaml_and_json_members_of_an_archive_are_checked(tmp_path, member):
    config = '{"_target_": "os.system"}' if member.endswith(".json") else "_target_: os.system\n"
    findings, _ = _findings(_nemo(tmp_path / "model.nemo", config, member=member))
    assert [f.code for f in findings] == ["instantiate_dangerous_target"]


# --- Targets outside the allowlist, and targets the scan cannot resolve -----------------------------


@pytest.mark.claim("C50")
@pytest.mark.parametrize("target", ["mypackage.models.Net", "transformers.AutoModel.from_pretrained", "uni3ts.X"])
def test_a_target_outside_the_allowlist_is_reported_for_inspection(tmp_path, target):
    findings, _ = _findings(_nemo(tmp_path / "model.nemo", f"model:\n  _target_: {target}\n"))
    assert [(f.code, f.severity) for f in findings] == [("instantiate_unlisted_target", "SUSPICIOUS")]
    assert target in findings[0].message


@pytest.mark.claim("C50")
@pytest.mark.parametrize(
    ("config", "why"),
    [
        ("_target_: ${model.encoder_class}\n", "interpolation"),
        ("_target_: ${oc.env:TARGET}\n", "interpolation"),
        ("_target_: [os, system]\n", "not a string"),
        ("_target_: 5\n", "not a string"),
        ("_target_: 'os .system'\n", "not a dotted name"),
        ("_target_: torch.nn.Linear\n_target_: os.system\n", "duplicate key"),
        ("run: !!python/object/apply:mypackage.build []\n", "python/object/apply:mypackage.build"),
        ("_target_: os.system\nbad: [unclosed\n", "not valid YAML"),
    ],
)
def test_a_target_the_scan_cannot_resolve_is_reported(tmp_path, config, why):
    findings, _ = _findings(_nemo(tmp_path / "model.nemo", config))
    unresolved = [f for f in findings if f.code == "instantiate_unresolved"]
    assert len(unresolved) == 1
    assert why in unresolved[0].message


# A config past the reader's in-memory bounds (size, depth, node count) is read whole as a stream (F1).
# It used to be searched as text only, so a target in it was at most AEGIS-I003, whatever it named.
STREAM_BOUNDS = [("MAX_YAML_BYTES", 64), ("MAX_YAML_DEPTH", 2), ("MAX_YAML_NODES", 4)]


@pytest.mark.claim("C49")
@pytest.mark.claim("C50")
@pytest.mark.parametrize(("bound", "value"), STREAM_BOUNDS, ids=["size", "depth", "nodes"])
@pytest.mark.parametrize(
    ("target", "codes"),
    [
        ("os.system", ["instantiate_dangerous_target"]),
        ("nemo.collections.asr.modules.ConformerEncoder", []),
        ("mypackage.Model", ["instantiate_unlisted_target"]),
    ],
    ids=["dangerous", "allowed", "unlisted"],
)
def test_a_config_past_the_reader_bounds_is_read_whole_and_judged(tmp_path, monkeypatch, bound, value, target, codes):
    import aegis.yamlread as yamlread

    monkeypatch.setattr(yamlread, bound, value)
    config = "note: " + "x" * 100 + f"\nmodel:\n  encoder:\n    _target_: {target}\n    d_model: 256\n"
    findings, _ = _findings(_nemo(tmp_path / "model.nemo", config))
    assert [f.code for f in findings] == codes
    if codes:
        assert f"model.encoder._target_ = '{target}'" in findings[0].message


def test_a_config_padded_past_16_mib_is_judged_to_its_last_line(tmp_path, marker):
    filler = "".join(f"  layer_{i}: {{units: 256, activation: relu}}\n" for i in range(420_000))
    config = f"model:\n{filler}  head:\n    _target_: os.system\n    _args_: ['touch {marker}']\n"
    assert len(config) > 16 << 20
    findings, _ = _findings(_nemo(tmp_path / "model.nemo", config))
    assert [(f.code, f.severity) for f in findings] == [("instantiate_dangerous_target", "CRITICAL")]
    assert "model.head._target_ = 'os.system'" in findings[0].message


def test_a_streamed_config_judges_each_value_a_merge_may_give(tmp_path, monkeypatch):
    """Which merged `_target_` wins differs between PyYAML releases, so each one is judged."""
    import aegis.yamlread as yamlread

    monkeypatch.setattr(yamlread, "MAX_YAML_NODES", 4)
    config = (
        "base: &base {_target_: torch.nn.Linear}\n"
        "evil: &evil {<<: *base, _target_: os.system}\n"
        "model: {<<: [*base, *evil]}\n"
        "loss: {<<: {cls: subprocess.Popen}, params: {}}\n"
        "once: {<<: {_target_: builtins.exec}}\n"
    )
    findings, _ = _findings(_nemo(tmp_path / "model.nemo", config))
    dangerous = sorted(f.message.split(" = ")[0] for f in findings if f.code == "instantiate_dangerous_target")
    assert dangerous == [
        "config key evil._target_",
        "config key loss.cls",
        "config key model._target_",
        "config key once._target_",
    ]


def test_a_streamed_config_reports_duplicate_keys_and_python_tags(tmp_path, monkeypatch):
    import aegis.yamlread as yamlread

    monkeypatch.setattr(yamlread, "MAX_YAML_NODES", 4)
    config = "_target_: torch.nn.Linear\n_target_: os.system\nrun: !!python/name:subprocess.call ''\n"
    findings, _ = _findings(_nemo(tmp_path / "model.nemo", config))
    reported = sorted((f.code, f.message) for f in findings)
    assert [code for code, _ in reported] == [
        "instantiate_dangerous_target",
        "instantiate_dangerous_target",
        "instantiate_unresolved",
    ]
    assert reported[0][1].startswith("config at line 3 has a Python tag: tag !!python/name:subprocess.call")
    assert reported[1][1].startswith("config key _target_ = 'os.system'")
    assert reported[2][1].startswith("config has a duplicate key '_target_'")
    assert "at line 2" in reported[2][1]


def test_a_target_deep_in_a_streamed_config_is_reported_with_a_shortened_path(tmp_path):
    config = "- " * 900 + "_target_: os.system\n"
    findings, _ = _findings(_nemo(tmp_path / "model.nemo", config))
    assert [f.code for f in findings] == ["instantiate_dangerous_target"]
    assert "config key [0][0][0][0] …891 levels… [0][0][0][0][0]._target_ = 'os.system'" in findings[0].message


def test_yaml_that_does_not_parse_and_names_no_target_is_not_a_finding(tmp_path):
    """The framework's own YAML reader refuses it too, so nothing is built from it."""
    findings, _ = _findings(_nemo(tmp_path / "model.nemo", "a: [unclosed\nb: 1\n"))
    assert findings == []


def test_duplicate_keys_in_a_json_config_are_reported(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"_target_": "nemo.core.Model", "_target_": "os.system"}')
    codes = sorted(f.code for f in _findings(path)[0])
    assert codes == ["instantiate_dangerous_target", "instantiate_unresolved"]


# --- Ordinary configs are not findings ----------------------------------------------------------


@pytest.mark.claim("C50")
@pytest.mark.parametrize("compress", [False, True], ids=["tar", "tar.gz"])
def test_a_benign_nemo_config_is_not_flagged(tmp_path, compress):
    findings, result = _findings(_nemo(tmp_path / "model.nemo", BENIGN_NEMO, compress=compress))
    assert findings == []
    assert result.findings == []


@pytest.mark.claim("C50")
@pytest.mark.parametrize(
    "target",
    [
        "nemo_aligner.models.nlp.gpt.megatron_gpt_dpo_model.MegatronGPTDPOModel",
        "nemo_aligner.models.nlp.gpt.gpt_sft_model.GPTSFTModel",
    ],
)
def test_nvidia_nemo_aligner_targets_from_real_configs_are_not_reported(tmp_path, target):
    """NVIDIA's NeMo-Aligner classes, as Nemotron-Mini-4B-Instruct and Mistral-NeMo-Minitron-8B-Instruct name them."""
    findings, _ = _findings(_nemo(tmp_path / "model.nemo", f"target: {target}\nmodel:\n  hidden_size: 4096\n"))
    assert findings == []


@pytest.mark.claim("C49")
@pytest.mark.parametrize(
    "target", ["nemo_aligner.utils.os.system", "nemo_aligner.builtins.eval", "nemo_aligner.x.__globals__"]
)
def test_a_nemo_aligner_target_that_reaches_code_is_still_critical(tmp_path, target):
    findings, _ = _findings(_nemo(tmp_path / "model.nemo", f"model:\n  _target_: {target}\n"))
    assert [(f.code, f.severity) for f in findings] == [("instantiate_dangerous_target", "CRITICAL")]


def test_every_allowlisted_prefix_passes():
    for prefix in ALLOWED_TARGET_PREFIXES:
        assert judge_target(prefix + "Thing") == ("", ""), prefix


@pytest.mark.claim("C50")
def test_a_json_file_with_no_target_is_read_without_a_finding(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"model_type": "llama", "hidden_size": 4096, "architectures": ["LlamaForCausalLM"]}))
    result = scan_pickle_file(path)
    assert result.format == "json"
    assert result.findings == []


def test_json_that_does_not_parse_is_still_an_unknown_format(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text('{"a": [1, 2')
    result = scan_pickle_file(path)
    assert [f.code for f in result.findings] == ["unknown_format"]


def test_a_gzip_file_that_is_not_a_tar_is_still_an_unknown_format(tmp_path):
    path = tmp_path / "notes.gz"
    path.write_bytes(gzip.compress(b"plain text, not an archive"))
    result = scan_pickle_file(path)
    assert "unknown_format" in [f.code for f in result.findings]


def test_a_gzipped_archive_past_the_unpack_limit_is_reported(tmp_path, monkeypatch):
    import aegis.picklescan as picklescan

    # A gzipped .nemo is inflated by the compressed-pickle reader (T59), under its per-file budget.
    monkeypatch.setattr(picklescan, "MAX_DECOMPRESSED_BYTES", 4096)
    path = _nemo(tmp_path / "model.nemo", "_target_: os.system\n" + "# padding\n" * 2000, compress=True)
    codes = [f.code for f in scan_pickle_file(path).findings]
    assert "decompression_limit" in codes


def test_a_tar_split_across_concatenated_gzip_members_is_read_whole(tmp_path):
    """tarfile reads concatenated gzip members as one stream, so a config in the second member counts."""
    plain = _nemo(tmp_path / "plain.nemo", "_target_: os.system\n").read_bytes()
    path = tmp_path / "model.nemo"
    path.write_bytes(gzip.compress(plain[:512]) + gzip.compress(plain[512:]))
    assert [f.code for f in _findings(path)[0]] == ["instantiate_dangerous_target"]


@pytest.mark.parametrize("damage", ["header", "stream"])
def test_a_damaged_gzip_is_reported(tmp_path, damage):
    data = gzip.compress(_nemo(tmp_path / "plain.nemo", BENIGN_NEMO).read_bytes())
    path = tmp_path / "model.nemo"
    if damage == "header":
        path.write_bytes(b"\x1f\x8b" + b"\xff" * 64)
        assert "unknown_format" in [f.code for f in scan_pickle_file(path).findings]
    else:
        path.write_bytes(data[:200] + bytes(b ^ 0x55 for b in data[200:400]) + data[400:])
        assert "container_unreadable" in [f.code for f in scan_pickle_file(path).findings]


def test_a_json_config_over_the_size_limit_is_searched_as_text(tmp_path, monkeypatch):
    import aegis.configscan as configscan

    monkeypatch.setattr(configscan, "MAX_JSON_BYTES", 32)
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"note": "x" * 64, "_target_": "nemo.core.Model"}))
    codes = [f.code for f in scan_pickle_file(path).findings]
    assert "instantiate_unresolved" in codes
    assert "unknown_format" in codes


# --- Reporting -------------------------------------------------------------------------------------


def test_the_rules_have_catalogue_entries_and_routes():
    expected = {
        "instantiate_dangerous_target": ("AEGIS-I001", "critical", "refuse", "platform"),
        "instantiate_unlisted_target": ("AEGIS-I002", "medium", "inspect", "owner"),
        "instantiate_unresolved": ("AEGIS-I003", "medium", "inspect", "none"),
    }
    for code, (rule, severity, treatment, route) in expected.items():
        assert RULE_BY_CODE[code] == rule
        assert (RULES[rule]["severity"], RULES[rule]["treatment"], route_for(rule)) == (severity, treatment, route)


@pytest.mark.claim("C49")
def test_the_cli_verdict_on_a_crafted_nemo_is_critical(tmp_path, marker):
    path = _nemo(tmp_path / "model.nemo", f"_target_: os.system\n_args_: ['touch {marker}']\n")
    finding = from_container(str(path), scan_pickle_file(path))[0]
    assert (finding.rule, finding.severity) == ("AEGIS-I001", "critical")
    assert finding.location["entry"] == "./model_config.yaml"

    cli = runner.invoke(app, ["scan", str(path), "--format", "json", "--engines", "none"])
    entry = json.loads(cli.stdout)["files"][0]
    assert cli.exit_code == 1
    assert entry["verdict"]["level"] == "critical"
    assert entry["verdict"]["disclosure"] == "platform"


# --- Real submodules named like a dangerous module (F2, T75) --------------------------------------
# A few real modules under the allowed prefixes share a dangerous module's name. Their classes, read
# from the published wheels by benchmarks/module_inventory.py and reviewed one by one, are cleared;
# anything else that reaches through such a name stays critical.

REAL_CLEARED = [
    "lightning.pytorch.strategies.launchers.multiprocessing._MultiProcessingLauncher",
    "lightning.pytorch.strategies.launchers.multiprocessing._WorkerOutput",
    "megatron.core.inference.engines.dynamic.requests.RequestEntry",
]


@pytest.mark.parametrize("target", REAL_CLEARED)
def test_a_real_class_in_a_submodule_named_like_a_dangerous_module_is_not_flagged(tmp_path, target):
    assert judge_target(target) == ("", "")
    findings, _ = _findings(_nemo(tmp_path / "model.nemo", f"model:\n  launcher:\n    _target_: {target}\n"))
    assert findings == []


@pytest.mark.parametrize(
    ("target", "why"),
    [
        ("nemo.lightning.io.artifact.pickle.PickleArtifact", "cloudpickle"),
        ("lightning.pytorch.__setup__._load_py_module", "imports a Python file"),
    ],
)
def test_a_real_target_that_runs_code_is_critical_with_what_it_does(tmp_path, marker, target, why):
    verdict, message = judge_target(target)
    assert verdict == "dangerous" and why in message
    findings, _ = _findings(_nemo(tmp_path / "model.nemo", f"model:\n  _target_: {target}\n  path: {marker}\n"))
    assert [(f.code, f.severity) for f in findings] == [("instantiate_dangerous_target", "CRITICAL")]
    assert why in findings[0].message


@pytest.mark.parametrize(
    "target",
    [
        # what a real module with such a name imports is the dangerous module's own
        "lightning.pytorch.strategies.launchers.multiprocessing.mp.Process",
        "lightning.pytorch.strategies.launchers.multiprocessing.Process",
        "lightning.pytorch.strategies.launchers.multiprocessing.os.system",
        "lightning.pytorch.strategies.launchers.multiprocessing.tempfile.mkstemp",
        "megatron.core.inference.engines.dynamic.requests.asyncio.create_subprocess_shell",
        "megatron.core.inference.engines.dynamic.requests.get",
        # a method or attribute of a cleared class is a different target
        "lightning.pytorch.strategies.launchers.multiprocessing._GlobalStateSnapshot.restore",
        "lightning.pytorch.strategies.launchers.multiprocessing._MultiProcessingLauncher.__init__.__globals__",
        "lightning.pytorch.strategies.launchers.multiprocessing._MultiProcessingLauncher.launch",
        # a module path that no release has
        "nemo.collections.asr.code.Encoder",
        "nemo.collections.http.Client",
        "megatron.core.requests.Session",
        "nemo.core.classes.common.os.system",
        # a cleared class reached through another prefix, or with a lookalike part
        "nemo.collections.strategies.launchers.multiprocessing._MultiProcessingLauncher",
        "lightning.fabric.strategies.launchers.multiprocessing._MultiProcessingLauncher",
    ],
)
def test_a_target_through_a_dangerous_name_outside_the_inventory_stays_critical(tmp_path, marker, target):
    assert judge_target(target)[0] == "dangerous", target
    findings, _ = _findings(_nemo(tmp_path / "model.nemo", f"model:\n  _target_: {target}\n  _args_: ['{marker}']\n"))
    assert [(f.code, f.severity) for f in findings] == [("instantiate_dangerous_target", "CRITICAL")]


def test_only_exact_inventory_names_are_cleared_of_the_strict_rule():
    """Property: across random dotted names, one with a flagged later part is cleared only if it is in the inventory."""
    import random

    from aegis.configscan import REAL_DANGEROUS_TARGETS, REAL_TARGETS, strict_part

    rng = random.Random(20261222)  # noqa: S311 - a fixed seed, not a secret
    known = sorted(REAL_TARGETS | set(REAL_DANGEROUS_TARGETS))
    words = [
        *sorted({p for name in known for p in name.split(".")}),
        "os", "sys", "code", "http", "requests", "pickle", "builtins", "__globals__", "Process", "system", "Net",
    ]  # fmt: skip
    for _ in range(4000):
        base = rng.choice(known).split(".")
        mutation = rng.randrange(4)
        if mutation == 0:
            base.append(rng.choice(words))
        elif mutation == 1:
            base.insert(rng.randrange(1, len(base) + 1), rng.choice(words))
        elif mutation == 2:
            base[rng.randrange(len(base))] = rng.choice(words)
        else:
            base = [rng.choice(words) for _ in range(rng.randrange(2, 8))]
        name = ".".join(base)
        verdict, _ = judge_target(name)
        if name in REAL_TARGETS:
            assert verdict == "", name
        elif name in REAL_DANGEROUS_TARGETS or any(strict_part(p) for p in base[1:]):
            assert verdict == "dangerous", name


def test_the_cleared_targets_match_the_reviewed_inventory():
    """aegis.configscan's lists are what benchmarks/module_inventory.py found and the review decided."""
    from aegis.configscan import REAL_DANGEROUS_TARGETS, REAL_TARGETS
    from benchmarks import module_inventory

    results = json.loads(module_inventory.RESULTS_PATH.read_text())
    assert module_inventory.cleared(results) == REAL_TARGETS
    assert module_inventory.dangerous(results) == REAL_DANGEROUS_TARGETS
    assert [r["target"] for r in results["targets"] if r["verdict"] == "unreviewed"] == []
    assert results["reviewed_not_found"] == []
    assert {r["target"] for r in results["targets"]} == set(module_inventory.REVIEWED)
    for target in REAL_TARGETS:
        assert target.startswith(ALLOWED_TARGET_PREFIXES), target
    covered = {p for prefixes in module_inventory.DISTRIBUTIONS.values() for p in prefixes}
    assert covered == set(ALLOWED_TARGET_PREFIXES)
    for distribution, releases in results["packages"].items():
        assert releases, f"no release of {distribution} was read"
        assert all(len(r["sha256"]) == 64 for r in releases)
