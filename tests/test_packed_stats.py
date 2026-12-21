"""Packed-value statistics (issue #32, PR 1): unpacking only, no new findings.

The Rust unit tests cover each unpacker on hand-built words. These tests check the Python
surface: `unpack_stats`, and `scan_safetensors(packed_formats=...)` attaching `packed` to a
tensor without changing which rules fire.
"""

import struct

import numpy as np
import pytest

aegis_core = pytest.importorskip("aegis.aegis_core")


def _write_safetensors(path, tensors):
    """Minimal safetensors writer: {name: (dtype_str, shape, bytes)}."""
    import json

    header, offset, blobs = {}, 0, []
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
        blobs.append(raw)
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    path.write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))


def test_unpack_stats_reports_values_lanes_and_planes():
    words = np.array([0x76543210] * 4, dtype="<u4").tobytes()
    stats = aegis_core.unpack_stats("gptq", words, 4)
    assert stats.format == "gptq_int4"
    assert stats.num_values == 32
    assert len(stats.lane_entropies) == 8
    assert len(stats.plane_one_fractions) == 4


def test_awq_words_are_reported_as_their_own_format():
    """AWQ packs int32 words like GPTQ, but its clean values run higher, so it has its own limit (P3)."""
    words = np.array([0x76543210] * 4, dtype="<u4").tobytes()
    gptq = aegis_core.unpack_stats("gptq", words, 4)
    awq = aegis_core.unpack_stats("awq", words, 4)
    assert awq.format == "awq_int4"
    assert (awq.num_values, awq.value_entropy) == (gptq.num_values, gptq.value_entropy)


def test_mlx_words_are_unpacked_lowest_bits_first_as_their_own_format():
    """MLX packs 32 / bits affine integers per uint32, lowest bits first, like GPTQ."""
    words = np.array([0x76543210] * 4, dtype="<u4").tobytes()
    gptq = aegis_core.unpack_stats("gptq", words, 4)
    mlx = aegis_core.unpack_stats("mlx", words, 4)
    assert mlx.format == "mlx_int4"
    assert (mlx.num_values, mlx.value_entropy, mlx.lane_entropies) == (
        gptq.num_values,
        gptq.value_entropy,
        gptq.lane_entropies,
    )
    assert aegis_core.unpack_stats("mlx", words, 8).format == "mlx_int8"
    with pytest.raises(ValueError, match="only 2, 4 and 8"):
        aegis_core.unpack_stats("mlx", words, 3)


def test_rust_default_packed_limits_match_the_python_defaults():
    """The core applies its own defaults when no limits are passed; they must not drift from thresholds.py."""
    from aegis.thresholds import DEFAULT_THRESHOLDS

    assert aegis_core.default_packed_entropy_thresholds() == DEFAULT_THRESHOLDS["packed_entropy"]


def test_a_declared_packed_tensor_that_cannot_be_unpacked_is_flagged_not_skipped(tmp_path):
    """A `qweight` the config calls GPTQ but whose bytes are not whole int32 words must not slip past."""
    path = tmp_path / "m.safetensors"
    _write_safetensors(path, {"layer.qweight": ("U8", [6], bytes(6))})
    [result] = aegis_core.scan_safetensors(str(path), packed_formats={"layer.qweight": ("gptq", 4)})
    assert result.packed is None
    assert result.rules == ["unreadable"]
    assert "packed" in result.anomaly_reasons[0]


def test_unpack_stats_rejects_unknown_format_and_width():
    with pytest.raises(ValueError, match="unknown packed format"):
        aegis_core.unpack_stats("nope", b"\0" * 8, 4)
    with pytest.raises(ValueError, match="only 2, 4 and 8"):
        aegis_core.unpack_stats("gptq", b"\0" * 8, 3)


def test_scan_attaches_packed_stats_only_where_the_format_is_given(tmp_path):
    rng = np.random.default_rng(0)
    qweight = rng.integers(0, 2**32, size=4096, dtype=np.uint64).astype("<u4").tobytes()
    other = rng.standard_normal(4096).astype("<f4").tobytes()
    path = tmp_path / "m.safetensors"
    _write_safetensors(
        path,
        {"layer.qweight": ("I32", [4096], qweight), "layer.norm": ("F32", [4096], other)},
    )

    plain = {t.name: t for t in aegis_core.scan_safetensors(str(path))}
    hinted = {t.name: t for t in aegis_core.scan_safetensors(str(path), packed_formats={"layer.qweight": ("gptq", 4)})}

    assert plain["layer.qweight"].packed is None
    assert hinted["layer.qweight"].packed.format == "gptq_int4"
    assert hinted["layer.qweight"].packed.num_values == 4096 * 8
    assert hinted["layer.norm"].packed is None
    # Statistics only: the findings are identical with and without the hint.
    for name in plain:
        assert plain[name].rules == hinted[name].rules


def test_scan_rejects_an_unknown_packed_format(tmp_path):
    path = tmp_path / "m.safetensors"
    _write_safetensors(path, {"w": ("U8", [8], bytes(8))})
    with pytest.raises(ValueError, match="unknown packed format"):
        aegis_core.scan_safetensors(str(path), packed_formats={"w": ("zip", 4)})


def test_rust_default_window_and_anchor_limits_match_the_python_defaults():
    from aegis.thresholds import DEFAULT_THRESHOLDS

    assert aegis_core.default_packed_window_entropy_thresholds() == DEFAULT_THRESHOLDS["packed_window_entropy"]
    assert aegis_core.default_mlx_group_anchor_limit() == DEFAULT_THRESHOLDS["mlx_group_anchor"]


def _anchored_levels(rows: int, cols: int, group: int = 64) -> np.ndarray:
    """4-bit levels around the middle with a 0 in every group, as MLX writes them."""
    levels = (7 + np.arange(rows * cols) % 3).astype(np.uint32).reshape(rows, cols)
    levels[:, ::group] = 0
    return levels


def _words(levels: np.ndarray, bits: int = 4) -> np.ndarray:
    per_word = 32 // bits
    v = levels.reshape(levels.shape[0], -1, per_word)
    return sum((v[..., lane] << (bits * lane) for lane in range(per_word)), np.zeros(v.shape[:2], np.uint32)).astype(
        "<u4"
    )


def test_unpack_stats_counts_mlx_groups_and_the_most_random_window():
    levels = _anchored_levels(64, 4096)
    levels[3, 64] = 9  # one group loses its anchor
    words = _words(levels).tobytes()
    stats = aegis_core.unpack_stats("mlx", words, 4, group_size=64)
    assert (stats.groups, stats.groups_without_zero) == (64 * 4096 // 64, 1)
    assert 1.0 < stats.max_window_entropy < 2.0
    assert aegis_core.unpack_stats("mlx", words, 4).groups is None
    with pytest.raises(ValueError, match="groups of 48"):
        aegis_core.unpack_stats("mlx", words, 4, group_size=48)


def _mlx_file(tmp_path, levels: np.ndarray, scales_cols: int | None = None):
    words = _words(levels)
    rows = levels.shape[0]
    cols = scales_cols if scales_cols is not None else levels.shape[1] // 64
    side = np.full((rows, cols), 0.01, dtype="<f2").tobytes()
    path = tmp_path / "m.safetensors"
    _write_safetensors(
        path,
        {
            "layer.weight": ("U32", list(words.shape), words.tobytes()),
            "layer.scales": ("F16", [rows, cols], side),
            "layer.biases": ("F16", [rows, cols], side),
        },
    )
    return path


def _scan_mlx(path, **limits):
    results = aegis_core.scan_safetensors(str(path), packed_formats={"layer.weight": ("mlx", 4)}, **limits)
    return next(r for r in results if r.name == "layer.weight")


def test_scan_takes_the_mlx_group_size_from_the_scales_tensor(tmp_path):
    result = _scan_mlx(_mlx_file(tmp_path, _anchored_levels(64, 4096)))
    assert result.packed.groups == 64 * 4096 // 64
    assert result.packed.groups_without_zero == 0
    assert result.rules == []


def test_mlx_scales_that_do_not_fit_the_weight_are_flagged_not_skipped(tmp_path):
    """Without a group size the anchor rule cannot run, so a scales shape MLX itself would refuse is a finding."""
    result = _scan_mlx(_mlx_file(tmp_path, _anchored_levels(64, 4096), scales_cols=63))
    assert result.packed is None
    assert result.rules == ["unreadable"]
    assert "scales" in result.anomaly_reasons[0]


def test_mlx_group_anchor_rule_flags_scattered_values_the_quantizer_did_not_write(tmp_path):
    levels = _anchored_levels(64, 4096)
    rng = np.random.default_rng(5)
    mask = rng.random(levels.shape) < 0.10  # 10% of the values, scattered over the whole tensor
    levels[mask] = rng.integers(1, 16, int(mask.sum()))
    path = _mlx_file(tmp_path, levels)
    result = _scan_mlx(path)  # on by default, with a limit of 0
    assert result.rules == ["mlx_group_anchor"]
    assert f"of {64 * 4096 // 64}" in result.anomaly_reasons[0]
    assert _scan_mlx(path, mlx_group_anchor_limit=64 * 4096 // 64).rules == []  # an override replaces it


def test_packed_window_rule_flags_a_payload_over_one_percent_of_a_tensor(tmp_path):
    """One percent of 1M values spans more than two windows, so one window is all payload."""
    levels = _anchored_levels(256, 4096)
    rng = np.random.default_rng(6)
    flat = levels.reshape(-1)
    start = 3 * 4096 + 100  # one percent of the values, not aligned to a window
    flat[start : start + len(flat) // 100] = rng.integers(0, 16, len(flat) // 100)
    path = _mlx_file(tmp_path, levels)
    limits = {"mlx_int4": 3.95}
    no_anchor = 256 * 4096 // 64  # the payload also removes anchors; keep that rule out of this test
    result = _scan_mlx(path, packed_window_entropy_thresholds=limits, mlx_group_anchor_limit=no_anchor)
    assert result.rules == ["packed_window_entropy"]
    assert "mlx_int4" in result.anomaly_reasons[0]
    clean = _scan_mlx(_mlx_file(tmp_path, _anchored_levels(256, 4096)), packed_window_entropy_thresholds=limits)
    assert clean.rules == []


def test_window_and_anchor_findings_carry_their_measurements(tmp_path):
    """Both rules are high severity and name the number that fired, so a reviewer can check it."""
    from aegis.findings import from_safetensors
    from aegis.severity import TENSOR_RULE_SEVERITY

    assert TENSOR_RULE_SEVERITY["packed_window_entropy"] == TENSOR_RULE_SEVERITY["mlx_group_anchor"] == "high"
    levels = _anchored_levels(256, 4096)
    levels[:, ::64] = 5  # every anchor gone, and the values are no longer random-looking either
    path = _mlx_file(tmp_path, levels)
    results = aegis_core.scan_safetensors(
        str(path),
        packed_formats={"layer.weight": ("mlx", 4)},
        packed_window_entropy_thresholds={"mlx_int4": 1.0},
        mlx_group_anchor_limit=0,
    )
    found = {f.rule: f for f in from_safetensors(str(path), results, None)}
    window, anchor = found["AEGIS-T008"], found["AEGIS-T009"]
    assert window.severity == anchor.severity == "high"
    assert window.evidence["packed_format"] == "mlx_int4"
    assert window.evidence["packed_max_window_entropy"] > 1.0
    assert anchor.evidence["groups"] == 256 * 4096 // 64
    assert anchor.evidence["groups_without_zero"] == 256 * 4096 // 64
