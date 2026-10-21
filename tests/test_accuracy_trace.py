"""Archive #34/#36/#111/#126/#148/#157: real CPU fixtures for diagnostic bounds.

No model, NPU, graph replay, or quality acceptance is claimed by these tests.
"""
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from oscar_ascend import accuracy_trace as trace
from tools.accuracy_trace_report import analyze, report
from tools.aligned_reference import pack_kv, rotate_bf16
from tools.collect_accuracy_evidence import collect


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setenv(trace.ENV, str(tmp_path / "traces"))
    trace._writers.clear()
    root = tmp_path / "traces"
    root.mkdir()
    (root / "ARMED").touch()
    gen = torch.Generator().manual_seed(20261021)
    n, h, hk, d, blocks, block_tokens, prefix = 12, 6, 2, 256, 3, 128, 96
    q, k, v = [torch.randn((n, heads, d), generator=gen).bfloat16() for heads in (h, hk, hk)]
    rk = torch.linalg.qr(torch.randn((d, d), generator=gen)).Q.bfloat16()
    rv = torch.linalg.qr(torch.randn((d, d), generator=gen)).Q.bfloat16()
    kr, vr = rotate_bf16(k, rk), rotate_bf16(v, rv)
    qr = rotate_bf16(q, rk)
    slots = torch.arange(block_tokens + 7, block_tokens + 7 + n)
    slots[0] = -1
    positions = torch.arange(16384, 16384 + n)
    packed = pack_kv(kr, vr)
    stride = block_tokens * hk * 144 + 64
    raw = torch.full((prefix + blocks * stride,), 173, dtype=torch.uint8)
    for i, slot in enumerate(slots.tolist()):
        if slot >= 0:
            start = prefix + slot//block_tokens*stride + slot%block_tokens*hk*144
            raw[start:start+hk*144] = packed[i].flatten()
    names = [f"model.layers.{i}.self_attn.attn" for i in range(3, 64, 4)]
    names.append("model.mtp.layers.0.self_attn.attn")
    provider = NS(layers=dict.fromkeys(names), config={"model": "/test/model", "quantization": None})
    state = NS(cache_format="striped_fp32_v2", raw=raw, num_blocks=blocks,
               spec=NS(block_size=block_tokens, num_kv_heads=hk, head_size=d,
                       conv_bytes=prefix//blocks, ssm_bytes=stride),
               workspace=NS(geometry=NS(query_heads=h), key_rot_bf16=kr, value_rot_bf16=vr),
               rotation_k_bf16=rk, rotation_v_bf16=rv)
    metadata = NS(capture_origin=False, dummy_origin=False, num_actual_tokens=n,
                  num_reqs=2, max_seq_len=20000, max_query_len=6, draft_index=0,
                  is_draft=False, mixed_split_segment=None,
                  attn_state=NS(name="ChunkedPrefill"),
                  query_start_loc=torch.tensor([0, 6, 12]), seq_lens=torch.tensor([18000, 20000]))
    output = (q.float() * .5).bfloat16()
    partial = torch.zeros((n, h, 3, d)); partial[:, :, 0] = output.float()
    lse = torch.full((n, h, 3), -torch.inf); lse[:, :, 0] = 0
    args = (provider, state, names[0], metadata, q, k, v, output, slots, positions)
    options = dict(route="test_aligned", mode=0, partial=partial, partial_lse=lse,
                   query_rotated=qr, testing=True)
    return NS(root=root, args=args, options=options, packed=packed, provider=provider,
              state=state, metadata=metadata, q=q, output=output, partial=partial)


def test_physical_page_bytes_private_copies_and_report(case):
    before = case.state.raw.clone()
    trace.snapshot(*case.args, **case.options)
    path, = case.root.glob("worker-*/sample-*.pt")
    saved = torch.load(path, weights_only=True)
    t = saved["tensors"]
    assert len(t["q"]) <= 8 and bool((t["slots"] >= 0).all())
    assert torch.equal(t["packed"], case.packed[t["row_indices"]])
    assert torch.equal(t["request_indices"], (t["row_indices"] >= 6).long())
    assert torch.equal(case.state.raw, before)
    result = analyze(path)
    assert result["store_comparison"]["code_bytes_different"] == 0
    assert result["last_query_merge_vs_output"]["max_abs"] == 0
    assert result["last_query_source_weights_per_head"]["history_int2"] == [[1.] * 6]
    case.q.zero_(); case.partial.zero_(); case.state.workspace.key_rot_bf16.zero_()
    again = torch.load(path, weights_only=True)["tensors"]
    assert torch.equal(again["q"], t["q"]) and bool(again["q"].any())
    assert report(case.root, case.root / "report.json") == 0


@pytest.mark.parametrize("reason", ["disabled", "unarmed", "capture", "dummy", "compiling"])
def test_exclusion_before_device_read_or_file_creation(case, monkeypatch, reason):
    if reason == "disabled": monkeypatch.delenv(trace.ENV)
    if reason == "unarmed": (case.root / "ARMED").unlink()
    if reason == "capture": case.metadata.capture_origin = True
    if reason == "dummy": case.metadata.dummy_origin = True
    if reason == "compiling": monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(trace, "_private_cpu", lambda _: pytest.fail("excluded path read tensors"))
    trace.snapshot(*case.args, **case.options)
    assert not list(case.root.glob("worker-*"))


@pytest.mark.parametrize("api", [None, lambda: True])
def test_npu_stream_capture_or_unknown_state_never_reads(case, monkeypatch, api):
    monkeypatch.setattr(torch, "npu", NS(is_current_stream_capturing=api), raising=False)
    args = list(case.args); args[4] = NS(device=NS(type="npu"))
    monkeypatch.setattr(trace, "_private_cpu", lambda _: pytest.fail("capturing stream was read"))
    trace.snapshot(*args, **case.options)
    assert not list(case.root.glob("worker-*"))


def test_selects_representative_layers_and_bounds_events(case, monkeypatch):
    assert trace.selected_layers(case.provider.layers) == {
        "model.layers.3.self_attn.attn", "model.layers.35.self_attn.attn",
        "model.layers.63.self_attn.attn", "model.mtp.layers.0.self_attn.attn"}
    monkeypatch.setattr(trace, "MAX_EVENTS", 2)
    trace.snapshot(*case.args, **case.options)
    trace.snapshot(*case.args, **case.options)
    assert len(list(case.root.glob("worker-*/sample-*.pt"))) == 1
    for route in ("second", "third"):
        trace.snapshot(*case.args, **{**case.options, "route": route})
    assert len(list(case.root.glob("worker-*/sample-*.pt"))) == 2
    events = next(case.root.glob("worker-*/events.jsonl")).read_text()
    assert '"event": "trace_limit"' in events


def test_byte_limit_and_missing_report_are_not_passes(case, monkeypatch):
    monkeypatch.setattr(trace, "MAX_BYTES", 10)
    trace.snapshot(*case.args, **case.options)
    assert not list(case.root.glob("worker-*/sample-*.pt"))
    assert report(case.root, case.root / "report.json") == 1
    assert json.loads((case.root / "report.json").read_text())["status"] == "no_snapshots"


def test_report_detects_real_packed_byte_corruption(case):
    trace.snapshot(*case.args, **case.options)
    path, = case.root.glob("worker-*/sample-*.pt")
    payload = torch.load(path, weights_only=True)
    payload["tensors"]["packed"][0, 0, 0] ^= 1
    torch.save(payload, path)
    result = analyze(path)
    assert result["store_comparison"]["code_bytes_different"] == 1


def test_real_fresh_suffix_hook_observes_original_query_after_guard(monkeypatch):
    from test_current_only_dispatch import test_current_suffix_keeps_prefix_and_checks_gpu_context_before_fia
    monkeypatch.setenv(trace.ENV, "/unused-spy-only")
    captured = []
    def spy(provider, state, layer, metadata, query, key, value, output, slots, positions, **options):
        # The dispatcher has overwritten its query workspace with the native
        # output (all 3s in this ABI fixture). The trace must use original Q.
        assert bool(state.workspace.query_input[:10].eq(3).all())
        assert not bool(query.eq(3).all())
        assert bool(output.eq(3).all())
        assert options["token_offset"] == 4 and options["active_rows"] == 10
        assert not bool(state.workspace.store_status[:10].any())
        captured.append(options["route"])
    monkeypatch.setattr(trace, "snapshot", spy)
    test_current_suffix_keeps_prefix_and_checks_gpu_context_before_fia(
        monkeypatch, False, False, False, torch.float32, False)
    assert captured == ["native_current_suffix"]


def test_real_aligned_forward_passes_selected_route_and_partials(monkeypatch):
    from test_runtime import test_forward_dispatches_native_draft_strides_and_int32_slots_in_order
    monkeypatch.setenv(trace.ENV, "/unused-spy-only")
    captured = []
    def spy(provider, state, layer, metadata, query, key, value, output, slots, positions, **options):
        assert options["route"] == "attention_cv_aligned_decode_out"
        assert options["mode"] in (0, 1)
        assert options["query_rotated"].dtype == torch.bfloat16
        assert options["partial"].shape == (8, 6, 3, 256)
        assert not bool(state.workspace.store_status[:8].any())
        captured.append(options)
    monkeypatch.setattr(trace, "snapshot", spy)
    test_forward_dispatches_native_draft_strides_and_int32_slots_in_order(
        8, 1, 1, 8, 16, False, True, True, True, _member_pipeline=True,
        _c16_l1=True, _bf16_expected="attention_cv_aligned_decode_out", _aligned=True)
    assert len(captured) == 1


def test_collector_keeps_cached_sidecars_and_nested_predictions(tmp_path):
    work, bundle, outputs, install = [tmp_path / name for name in ("work", "bundle", "outputs", "install")]
    work.mkdir(); install.mkdir(); (work / "accuracy-traces").mkdir()
    cache = tmp_path / "old-cache"; cache.mkdir()
    capture = cache / "capture-old"; capture.mkdir()
    (cache / "clip-impact.json").write_text('{"old": true}')
    (cache / ".oscar.complete.json").write_text('{}')
    (capture / "capture-manifest.json").write_text('{"prompt_sha256": "prompt"}')
    (install / "effective-target.json").write_text('{"experimental_aligned_math": true}')
    (work / "service.log").write_text(
        f"[oscar] install → build → rotations → serve (no tests, no probes); logs={install}\n" +
        "[oscar] ROTATION_ARTIFACT " + json.dumps({"artifact": str(cache / "calibrated.pt"),
                                                 "prompt_sha256": "prompt"}) + "\n")
    run = outputs / "default" / "run1"
    predictions = run / "predictions" / "model"; predictions.mkdir(parents=True)
    (predictions / "LongBenchv2.json").write_text('{"prediction": "Answer: A"}')
    (work / "bench.log").write_text("Current exp folder: outputs/default/run1\n")
    for name in ("accuracy-report.json", "accuracy-report.log"):
        (work / name).write_text('{}')
    evidence = collect(work, bundle, outputs)
    assert evidence["status"] == "complete"
    assert list((bundle / "rotations").glob("*/clip-impact.json"))
    assert list((bundle / "rotations").glob("*/capture-old/capture-manifest.json"))
    assert (bundle / "ais_bench/default/run1/predictions/model/LongBenchv2.json").is_file()
    assert not list(bundle.rglob("calibrated.pt"))
