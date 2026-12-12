from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch

from oscar_ascend.integration.deferred_scheduler import DeferredRange, DeferredRequest, DeferredStep
from oscar_ascend.integration.deferred_worker import DeferredWorker, bind_step_rows
from oscar_ascend.integration.metadata import OscarMetadata
from oscar_ascend.layout import HybridPageLayout, SlotLayout
from oscar_ascend.lifecycle import SnapshotLayout
from oscar_ascend.integration.runtime_api import OscarReadinessError


@dataclass
class Layer:
    spec: object
    snapshots: SnapshotLayout
    raw: torch.Tensor
    num_blocks: int = 20
    deferred_kv: object = None
    deferred_tracking: object = None


def worker():
    runner = SimpleNamespace(device=torch.device("cpu"), input_batch=SimpleNamespace(req_ids=["b","d","a"]))
    spec = SimpleNamespace(num_kv_heads=1, head_size=4)
    layout = HybridPageLayout(SlotLayout(4), 512, 2048, 128, native_page_size_bytes=5120)
    snapshots = SnapshotLayout(layout, 1, 4, 3).for_staging()
    layers = {name: Layer(spec, snapshots, torch.zeros(20 * layout.page_size_bytes, dtype=torch.uint8))
              for name in ("target", "draft")}
    return DeferredWorker(runner, layers, 1024, ["draft"])


def plan(requests, ranges=(), new=(), copies=()):
    return DeferredStep(256, requests, ranges, copies, 1, new)


def metadata(starts, draft=False):
    q = torch.tensor(starts, dtype=torch.int32)
    m = OscarMetadata(q, q, q, q, len(starts)-1, starts[-1], max(starts), 1000, is_draft=draft)
    return SimpleNamespace(query_start_loc_cpu=q), m


def test_reordered_first_finisher_and_private_suffix_ranges():
    # Each row uses its scheduler-selected logical-to-physical translation.
    a = DeferredRequest(2,128,132,180,{0:2,1:3},False,(4,))
    b = DeferredRequest(1,128,136,136,{0:2,1:4},True,(8,))
    request_plan = plan({"a":a, "b":b}, (DeferredRange(2,8*256,128,0,"b"),
                                           DeferredRange(4,8*256+128,8,0,"b")))
    w = worker()
    w.publish(SimpleNamespace(oscar_deferred=request_plan))
    c, m = metadata([0,8,12,16,16])
    got = w.bind(c,m,["target"]).deferred_rows
    assert [x.req_id if x else None for x in got] == ["b",None,"a",None]
    assert [len(got[i].flush) for i in (0,2)] == [2,0]
    assert got[2].history[0].staging_slot == got[0].history[0].staging_slot == 2*128
    assert (got[2].query_begin, got[2].query_end) == (12,16)
    assert w.bind(c,m,["target"]).deferred_rows is got
    assert w.bind(c,replace(m,capture_origin=True),["target"]).deferred_rows is None
    assert w.bind(c,replace(m,is_draft=True,draft_index=1),["draft"]).deferred_rows is None
    assert all(layer.deferred_kv[:,0].is_contiguous() for layer in w.layers.values())


def test_packed_prefix_and_real_prompt_with_padded_mtp_tail():
    request = DeferredRequest(1,256,257,257,{2:2},True,(9,10))
    (row,) = bind_step_rows(plan({"x":request}, (DeferredRange(2,2560,1,0,"x"),)),
                            ("x",), (0,4), 8, 20)
    assert all(s.staging_slot is None for s in row.history)
    assert row.query_end == 1 and row.writes[0].count == 1
    with pytest.raises(OscarReadinessError, match="BF16 lease"):
        bind_step_rows(plan({"x":replace(request,stages={})}), ("x",), (0,4),8,20)
    with pytest.raises(OscarReadinessError, match="omitted"):
        bind_step_rows(plan({"x":request}), ("y",), (0,4),8,20)


def test_native_skip_reports_damaged_block_and_never_reads_unwritten_draft():
    w = worker()
    w.runner.input_batch.req_ids = ["a"]
    r = DeferredRequest(1,0,4,6,{0:3},False,(6,))
    w.publish(SimpleNamespace(oscar_deferred=plan({"a":r},new=(3,))))
    c,m = metadata([0,4])
    rows = w.bind(c,m,["target"]).deferred_rows
    w.written("target", rows)
    # This native sample skipped the MTP layer.
    out = SimpleNamespace(_model_runner_output=SimpleNamespace())
    w.note_draft_skip()
    w.finish(None, out)
    assert out._model_runner_output.oscar_deferred_draft_skipped_requests == ("a",)
    assert out._model_runner_output.oscar_deferred_incomplete_draft == (6,)
    w.publish(SimpleNamespace(oscar_deferred=plan({"a":replace(r,start=4,end=5)})))
    c,m = metadata([0,1], draft=True)
    with pytest.raises(OscarReadinessError, match="skipped KV"):
        w.bind(c,m,["draft"])


def test_cow_copies_only_valid_rows_and_clears_prior_generation():
    w = worker()
    w.runner.input_batch.req_ids = ["a"]
    r = DeferredRequest(1,0,5,8,{0:2},False,(6,))
    w.publish(SimpleNamespace(oscar_deferred=plan({"a":r},new=(2,))))
    c,m = metadata([0,5])
    rows = w.bind(c,m,["target"]).deferred_rows
    w.written("target",rows)
    draft_rows = w.bind(c,replace(m,is_draft=True),["draft"]).deferred_rows
    w.written("draft",draft_rows)
    w.finish(None,SimpleNamespace())
    for layer in w.layers.values():
        layer.deferred_kv[256:261].fill_(12)
        layer.deferred_kv[384:390].zero_()
    w.draft_written["draft"][3] = (1<<128)-1
    w.publish(SimpleNamespace(oscar_deferred=plan({},new=(3,),copies=((2,3,5),))))
    for layer in w.layers.values():
        assert layer.deferred_kv[384:389].eq(12).all()
        assert layer.deferred_kv[389].eq(0).all()
    assert w.draft_written["draft"][3] == 31
    w.publish(SimpleNamespace(total_num_scheduled_tokens=0))
    assert not w.runner._oscar_deferred_prefill_active


def test_skip_cohort_across_pure_decode_resets_on_native_recompute():
    w = worker()
    w.runner.input_batch.req_ids = ["a","d"]
    w.publish(SimpleNamespace(oscar_deferred=plan({})))
    w.note_draft_skip()
    out = SimpleNamespace()
    w.finish(None, out)
    assert out.oscar_deferred_draft_skipped_requests == ("a","d")
    w.runner.input_batch.req_ids = ["d"]
    w.publish(SimpleNamespace(oscar_deferred=plan({}), finished_req_ids={"a"}))
    assert w.runner._oscar_deferred_skip_draft
    w.note_draft_skip()
    w.finish(None, SimpleNamespace())
    w.publish(SimpleNamespace(oscar_deferred=plan({}),
                              scheduled_cached_reqs=SimpleNamespace(resumed_req_ids={"d"})))
    assert not w.runner._oscar_deferred_skip_draft


def test_two_finishers_share_a_canonical_page_and_one_partial_stays_raw():
    def request(end, suffix, stage, finishing):
        return DeferredRequest(3,128,end,end if finishing else end+1,
                               {0:2,1:stage},finishing,(4,suffix))
    batch = DeferredStep(128,{"a":request(132,8,3,True), "b":request(136,9,4,True),
                               "c":request(130,10,5,False)},
                         (DeferredRange(2,512,128,0,"b"), DeferredRange(4,1152,8,0,"b"),
                          DeferredRange(3,1024,4,0,"a")),(),1,())
    b, decode, c, a = bind_step_rows(batch,["b","d","c","a"],[0,8,12,14,18],8,20)
    assert decode is None and not c.flush
    assert b.history[0] == c.history[0] == a.history[0]
    assert sum(span.count for row in (a,b,c) for span in row.flush) == 140
    assert (a.query_begin,a.query_end) == (14,18)


@pytest.mark.parametrize("async_copy", [False, True])
def test_skipped_final_proposer_flushes_only_previously_written_rows(monkeypatch, async_copy):
    from oscar_ascend.integration import deferred_attention

    w = worker()
    w.runner.input_batch.req_ids = ["a"]
    req = DeferredRequest(1,0,4,8,{0:2},False,(6,))
    w.publish(SimpleNamespace(oscar_deferred=plan({"a":req},new=(2,))))
    c,m = metadata([0,4])
    for name in ("target","draft"):
        rows = w.bind(c,replace(m,is_draft=name=="draft"),[name]).deferred_rows
        w.written(name,rows)
    w.finish(None,SimpleNamespace())

    final = replace(req,start=4,end=8,finishing=True)
    packet = plan({"a":final},(DeferredRange(2,1536,8,0,"a"),))
    w.publish(SimpleNamespace(oscar_deferred=packet))
    w.written("target",w.bind(c,m,["target"]).deferred_rows)
    w.note_draft_skip()
    seen = []
    events = []

    def pack(state, spans, provider):
        seen.extend(spans)
        events.append("pack")

    monkeypatch.setattr(deferred_attention, "flush_deferred_spans", pack)
    out = SimpleNamespace()
    result = out
    if async_copy:
        w.runner.device = SimpleNamespace(type="npu")
        monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda device: "compute"), raising=False)
        stream = SimpleNamespace(wait_stream=lambda source: events.append(("wait", source)))
        w.runner.async_output_copy_stream = stream
        event = SimpleNamespace(record=lambda destination: events.append(("record", destination)))
        result = SimpleNamespace(_model_runner_output=out, async_copy_ready_event=event)
    w.finish(None, result)
    if async_copy:
        assert events == ["pack", ("wait", "compute"), ("record", stream)]
    assert [(span.staging_slot,span.canonical_slot,span.count) for span in seen] == [(256,1536,4)]
    assert out.oscar_deferred_incomplete_draft == (6,)


def test_v030_runner_dispatch_keeps_decode_and_capture_graphs(monkeypatch):
    """Drive the tagged Ascend dispatch implementation through the installed hooks."""
    from oscar_ascend import plugin
    from oscar_ascend.integration.dummy_context import native_dummy_run
    from test_plugin import Provider, runner_module
    from test_prefill_state_contract_hooks import Descriptor, Mode, _runner, _invoke
    from test_runtime_native import definitions

    monkeypatch.setattr(plugin, "_patches", [])
    monkeypatch.setenv("OSCAR_PREFILL_KV_QUANT", "deferred")
    path = "references/vllm-ascend-v0.30.0/vllm_ascend/worker/model_runner_v1.py"
    native = definitions(path, "deferred_runner_030", set(), {
        "np": SimpleNamespace(all=lambda values: bool(values.all())),
        "is_pd_decode_recompute_scheduler_enabled": lambda _: False,
        "CUDAGraphMode": Mode, "BatchDescriptor": Descriptor, "enable_sp": lambda _: False,
    }, monkeypatch, methods=[("NPUModelRunner", "_determine_batch_execution_and_padding"),
                              ("NPUModelRunner", "_input_fits_in_drafter"),
                              ("NPUModelRunner", "_reshape_kv_cache_tensors")])
    module = runner_module()
    cls = module.NPUModelRunner
    cls._determine_batch_execution_and_padding = native._determine_batch_execution_and_padding
    cls._input_fits_in_drafter = native._input_fits_in_drafter
    cls._reshape_kv_cache_tensors = native._reshape_kv_cache_tensors
    cls.sample_tokens = lambda runner: "sampled"
    calls = []
    provider = Provider()
    provider.deferred_worker = object()

    @dataclass
    class Output:
        kv_cache_block_copies: list | None

    step = Output([(3, 4)])
    step.oscar_deferred = plan({})
    updates = []
    correction = lambda: None
    def update(runner, copied):
        assert copied.kv_cache_block_copies is None and not hasattr(copied, "oscar_deferred")
        updates.append("update")
        return correction

    from oscar_ascend.integration import cache_release
    monkeypatch.setattr(cache_release, "prepare_cache_block_copies",
                        lambda runner, original: replace(original, kv_cache_block_copies=None))
    cls._update_states = update
    provider.publish_deferred_step = lambda runner, original: updates.append(original.oscar_deferred)
    provider.finish_deferred_step = lambda runner, value: calls.append(value)
    provider.note_deferred_draft_skip = lambda runner: calls.append("skipped")
    monkeypatch.setattr(plugin, "require_runtime", lambda: provider)
    plugin._patch_runner(module)
    runner, _ = _runner(cls, computed=(32768,32768))
    runner.use_dcp = False
    assert runner._update_states(step) is correction
    assert updates == ["update", step.oscar_deferred]
    assert _invoke(runner)[0] is Mode.FULL
    runner._oscar_deferred_prefill_active = True
    assert _invoke(runner)[0] is Mode.NONE
    with native_dummy_run():
        assert _invoke(runner, force_uniform_decode=True)[0] is Mode.FULL
    assert runner.sample_tokens() == "sampled" and calls == ["sampled"]
    runner.drafter = object()
    runner._num_drafter_query_tokens = lambda: 3
    runner.effective_drafter_max_model_len = 100
    assert runner._input_fits_in_drafter(SimpleNamespace(max_seq_len=90))
    assert not runner._input_fits_in_drafter(SimpleNamespace(max_seq_len=98))
    assert calls == ["sampled","skipped"]


def test_immediate_borrower_never_stages_its_suffix_or_counts_it_as_draft():
    w = worker()
    w.runner.input_batch.req_ids = ["b"]
    # Partial last stage page: first 31 rows remain BF16, then 3 already
    # committed rows plus this step's fresh rows live in canonical INT2.
    req = DeferredRequest(1, 34, 39, 39, {0: 2}, True, (6,), immediate=True, borrowed_until=31)
    flush = DeferredRange(2, 1536, 31, 0, "b")
    w.publish(SimpleNamespace(oscar_deferred=plan({"b": req}, (flush,))))
    w.draft_written["draft"][2] = (1 << 31) - 1
    for layer in ("target", "draft"):
        state = w.layers[layer]
        assert state.raw.untyped_storage().data_ptr() == state.deferred_kv.untyped_storage().data_ptr()
        common, meta = metadata([0, 5], draft=layer == "draft")
        rows = w.bind(common, meta, [layer]).deferred_rows
        (row,) = rows
        assert row.immediate
        assert [(s.count, s.staging_slot) for s in row.history] == [(31, 256), (3, None)]
        assert [(s.count, s.staging_slot) for s in row.writes] == [(5, None)]
        assert row.flush == (row.history[0],)
        w.written(layer, rows)
    assert w.draft_written["draft"][2] == (1 << 31) - 1
    w.finish(None, SimpleNamespace())
    bad = replace(flush, count=32)
    with pytest.raises(OscarReadinessError, match="invalid deferred flush"):
        bind_step_rows(plan({"b": req}, (bad,)), ("b",), (0, 5), 8, 20)


def test_unavailable_staging_keeps_original_runner_and_rejects_active_leases():
    from oscar_ascend.runtime import AscendRuntimeProvider

    provider = object.__new__(AscendRuntimeProvider)
    runner = SimpleNamespace(_oscar_staging_token_capacity=0)
    provider.initialize_deferred_arena(runner)
    provider.publish_deferred_step(runner, SimpleNamespace())
    assert not hasattr(provider, "deferred_worker")
    with pytest.raises(OscarReadinessError, match="without staging space"):
        provider.publish_deferred_step(runner, SimpleNamespace(oscar_deferred=plan({"bad": object()})))
