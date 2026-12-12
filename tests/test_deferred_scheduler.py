"""Typed scheduler/worker handoff for actual BF16 page ownership, not step estimates."""
from types import SimpleNamespace as NS

from oscar_ascend.integration.deferred_scheduler import DeferredLedger, bind_scheduler


def new_ledger(cap=12, block=256):
    evicted = []
    return DeferredLedger(cap, block, evicted.append), evicted


def admit(ledger, rid, length, hit=0, blocks=()):
    proposal = ledger.admission(length, hit, blocks)
    assert proposal is not None
    ledger.admit(rid, length, proposal, hit)


def test_earliest_finisher_packs_shared_prefix_once_then_original_reader_keeps_bf16():
    ledger, evicted = new_ledger()
    admit(ledger, "long", 600)
    first = ledger.step([("long", 0, 256, [5])])
    assert ledger.admission(270, 256, [5]) is None  # engine output still in flight
    ledger.acknowledge(first.sequence)

    admit(ledger, "short", 270, 256, [5])
    both = ledger.step([("short", 256, 270, [5, 9]), ("long", 256, 384, [5, 7])])
    # The single-chunk reader borrows BF16 but writes its 14 new rows
    # directly into INT2. Only the shared prefix needs a deferred flush.
    assert sum(r.count for r in both.flush) == 256
    assert {r.request_id for r in both.flush} == {"short"}
    assert both.requests["short"].immediate and both.requests["short"].borrowed_until == 256
    assert both.requests["long"].stages[0] == both.requests["short"].stages[0]
    assert both.requests["short"].canonical_pages == (5, 9)
    ledger.acknowledge(both.sequence)
    admit(ledger, "packed", 260, 256, [5])
    done = ledger.step([("long", 384, 600, [5, 7, 8]), ("packed", 256, 260, [5, 10])])
    assert 0 in done.requests["long"].stages
    assert "packed" not in done.requests
    assert sum(r.count for r in done.flush) == 344
    ledger.acknowledge(done.sequence)
    assert len(ledger.free) == ledger.capacity and ledger.reserved == 0
    assert not evicted


def test_credit_is_reserved_for_whole_suffix_and_no_leak_on_abort_or_stale_ack():
    ledger, evicted = new_ledger(4)
    admit(ledger, "a", 512)
    st = ledger.step([("a", 0, 130, [2])])
    assert ledger.reserved == 2 and len(ledger.free) == 2
    assert ledger.admission(5, 0, ()) is not None
    ledger.release("a")
    assert set(evicted) == {2}
    assert len(ledger.free) == 2 and ledger.reserved == 0
    admit(ledger, "a", 130)
    new_epoch = ledger.leases["a"].epoch
    st2 = ledger.step([("a", 0, 128, [2])])
    assert st2.new_stage_pages
    assert not set(st2.new_stage_pages) & set(st.new_stage_pages)
    ledger.acknowledge(st.sequence)
    assert ledger.leases["a"].epoch == new_epoch
    ledger.acknowledge(st2.sequence)
    end = ledger.step([("a", 128, 130, [2])])
    ledger.acknowledge(end.sequence)
    assert len(ledger.free) == 4

    admit(ledger, "a", 4)
    stale = ledger.step([("a", 0, 4, [3])])
    ledger.release("a")
    admit(ledger, "a", 128)
    active_epoch = ledger.leases["a"].epoch
    ledger.acknowledge(stale.sequence)
    assert ledger.leases["a"].epoch == active_epoch


def test_cow_copies_only_valid_prefix_rows_and_charges_new_destination():
    ledger, evicted = new_ledger(8)
    admit(ledger, "a", 385)
    init = ledger.step([("a", 0, 160, [3])])
    ledger.acknowledge(init.sequence)
    admit(ledger, "b", 220, 160, [3])
    cloned = ledger.step([("b", 160, 170, [4])], [(3, 4)])
    assert [n for _, _, n in cloned.copies] == [128, 32]
    assert tuple(dst for _, dst, _ in cloned.copies) == cloned.new_stage_pages
    assert not cloned.flush
    ledger.acknowledge(cloned.sequence)
    done = ledger.step([("b", 170, 220, [4])])
    assert {(x.slot, x.count) for x in done.flush} == {(4 * 256, 128), (4 * 256 + 128, 92)}
    ledger.acknowledge(done.sequence)
    assert ledger.leases["a"].pages[1].length == 32
    ledger.release("a")
    assert set(evicted) == {3}
    assert len(ledger.free) == 8


def test_cow_and_first_shared_pack_in_same_batch_writes_both_destinations():
    ledger, _ = new_ledger(8)
    admit(ledger, "a", 192)
    step = ledger.step([("a", 0, 160, [3])])
    ledger.acknowledge(step.sequence)
    admit(ledger, "b", 176, 160, [3])
    final = ledger.step([("a", 160, 192, [3]), ("b", 160, 176, [4])], [(3, 4)])
    assert [r.count for r in final.flush if r.request_id == "a"] == [128, 64]
    assert [r.count for r in final.flush if r.request_id == "b"] == [128, 32]
    assert final.requests["b"].immediate
    assert not final.copies
    ledger.acknowledge(final.sequence)
    assert len(ledger.free) == ledger.capacity


def test_capacity_pressure_is_sticky_and_uses_no_staging_or_canonical_evictions():
    ledger, evicted = new_ledger(4)
    admit(ledger, "first", 512)
    first = ledger.step([("first", 0, 256, [1])])
    ledger.acknowledge(first.sequence)
    admit(ledger, "spill", 512)
    mixed = ledger.step([("spill", 0, 128, [2]), ("first", 256, 512, [1, 3])])
    assert set(mixed.requests) == {"first"}
    assert ledger.immediate_capacity == 1
    assert ledger.reservation_peak == ledger.high_water == ledger.capacity
    ledger.acknowledge(mixed.sequence)
    assert len(ledger.free) == 4
    # The original producer has freed enough space. No mid-prompt switch.
    end = ledger.step([("spill", 128, 512, [2, 4])])
    assert not end.requests and not end.flush and not end.new_stage_pages
    ledger.acknowledge(end.sequence)
    assert not ledger.leases and not ledger.reserved and not evicted


def test_borrower_without_credit_keeps_shared_pages_after_producer_cancel():
    ledger, evicted = new_ledger(4)
    admit(ledger, "producer", 512)
    first = ledger.step([("producer", 0, 256, [1])])
    ledger.acknowledge(first.sequence)
    admit(ledger, "borrower", 640, 256, [1])
    run = ledger.step([("borrower", 256, 512, [1, 2])])
    view = run.requests["borrower"]
    assert view.immediate and view.stages == first.requests["producer"].stages
    assert view.borrowed_until == 256 and not run.new_stage_pages
    assert ledger.immediate_capacity == 1 and ledger.shared_rows == 256
    assert ledger.reserved == 2
    ledger.release("producer")
    assert ledger.reserved == 0 and len(ledger.free) == 2 and not evicted
    ledger.acknowledge(run.sequence)
    end = ledger.step([("borrower", 512, 640, [1, 2, 3])])
    assert end.requests["borrower"].stages == view.stages
    assert sum(r.count for r in end.flush) == 256
    assert all(r.request_id == "borrower" for r in end.flush)
    ledger.acknowledge(end.sequence)
    assert not ledger.leases and len(ledger.free) == ledger.capacity and not evicted


def test_multiple_finishes_pack_shared_prefix_once_and_keep_other_prefill_running():
    from oscar_ascend.integration.deferred_worker import bind_step_rows

    ledger, evicted = new_ledger(10)
    admit(ledger, "producer", 512)
    admit(ledger, "other", 768)
    first = ledger.step([("producer", 0, 256, [1]), ("other", 0, 256, [3])])
    ledger.acknowledge(first.sequence)
    for rid in ("b", "c"):
        admit(ledger, rid, 384, 256, [1])
    end = ledger.step([("b", 256, 384, [1, 6]), ("other", 256, 512, [3, 4]),
                       ("producer", 256, 512, [1, 2]), ("c", 256, 384, [1, 7])])
    assert len(end.flush) == 4 and len({span.slot for span in end.flush}) == 4
    assert ledger.packed_rows == 512 and ledger.shared_rows == 512
    rows = bind_step_rows(end, ["c", "decode", "producer", "b", "other"],
                          [0, 128, 132, 388, 516, 772], 10, 8)
    assert rows[1] is None and not rows[4].flush
    assert rows[0].immediate and rows[3].immediate
    assert not rows[0].flush and len(rows[3].flush) == 2
    assert all(span.staging_slot is None for row in (rows[0], rows[3]) for span in row.writes)
    ledger.acknowledge(end.sequence)
    assert set(ledger.leases) == {"other"} and ledger.reserved == 2
    done = ledger.step([("other", 512, 768, [3, 4, 5])])
    ledger.acknowledge(done.sequence)
    assert len(ledger.free) == ledger.capacity and not evicted


def test_immediate_partial_cow_borrows_only_through_hit_and_packs_private_prefix():
    from oscar_ascend.integration.deferred_worker import bind_step_rows

    ledger, evicted = new_ledger(4)
    admit(ledger, "a", 512)
    first = ledger.step([("a", 0, 160, [3])])
    ledger.acknowledge(first.sequence)
    admit(ledger, "b", 256, 160, [3])
    copy = ledger.step([("b", 160, 192, [4])], [(3, 4)])
    assert not copy.new_stage_pages and not copy.copies and ledger.reserved == 2
    row, = bind_step_rows(copy, ["b"], [0, 32], 4, 10)
    assert row.immediate and sum(s.count for s in row.history) == 160
    assert all(s.staging_slot is None for s in row.writes)
    assert [(s.canonical_slot, s.count) for s in row.flush] == [(1024, 128), (1152, 32)]
    ledger.acknowledge(copy.sequence)
    end = ledger.step([("b", 192, 256, [4]), ("a", 160, 512, [3, 5])])
    assert set(end.requests) == {"a"}
    assert sum(r.count for r in end.flush) == 512
    ledger.acknowledge(end.sequence)
    assert len(ledger.free) == ledger.capacity and not evicted


def test_cold_first_only_changes_grant_order_and_does_not_block_small_candidates():
    ledger, _ = new_ledger(6)
    admit(ledger, "provider", 384)
    step = ledger.step([("provider", 0, 256, [2])])
    ledger.acknowledge(step.sequence)
    admit(ledger, "shared", 640, 256, [2])
    admit(ledger, "oversized", 4096)
    admit(ledger, "cold", 384)
    out = ledger.step([("shared", 256, 512, [2, 3]), ("oversized", 0, 256, [4]),
                       ("cold", 0, 256, [5])])
    assert list(out.requests) == ["shared", "cold"]
    assert out.requests["shared"].immediate and not out.requests["cold"].immediate
    assert ledger.deferred == ledger.immediate_capacity == 2
    assert ledger.reserved == 2 and len(ledger.free) == 2


def test_32k_cold_and_committed_hit_tail_use_distinct_paths():
    ledger, evicted = new_ledger(44928 // 128, block=2304)
    blocks = list(range(1, 16))
    admit(ledger, "warm", 32768, 25344, list(range(20, 31)))
    start = ledger.step([("warm", 25344, 32256, list(range(20, 34)))])
    assert not start.requests and ledger.immediate_packed_history == 1
    ledger.acknowledge(start.sequence)
    warm_end = ledger.step([("warm", 32256, 32768, list(range(20, 35)))])
    assert not warm_end.requests
    ledger.acknowledge(warm_end.sequence)
    admit(ledger, "cold", 32768)
    first = ledger.step([("cold", 0, 16128, blocks[:7])])
    assert list(first.requests) == ["cold"] and ledger.reservation_peak == 256
    ledger.acknowledge(first.sequence)
    second = ledger.step([("cold", 16128, 32256, blocks[:14])])
    assert list(second.requests) == ["cold"] and ledger.reserved == 4
    ledger.acknowledge(second.sequence)
    tail = ledger.step([("cold", 32256, 32768, blocks)])
    assert sum(s.count for s in tail.flush) == 32768
    ledger.acknowledge(tail.sequence)
    assert ledger.local_prefix_rows == 25344 and ledger.fresh_prompt_rows == 32768 + 7424
    assert not ledger.leases and not evicted


class Pool:
    def __init__(self):
        self.evicted = []

    def evict_blocks(self, ids):
        self.evicted.append(set(ids))

    def get_new_blocks(self, n):
        return [NS(block_id=i) for i in range(n)]


class Manager:
    def __init__(self):
        self.block_pool = Pool()
        self.tables = {}
        self.fail = False

    def allocate_slots(self, request, *_args, **_kwargs):
        return None if self.fail else object()

    def get_block_ids(self, rid):
        return (self.tables[rid],)

    def get_computed_blocks(self, request):
        return None, 0, 0

    @property
    def coordinator(self):
        blocks = {rid: [NS(block_id=i) for i in ids] for rid, ids in self.tables.items()}
        return NS(single_type_managers=(NS(req_to_blocks=blocks),))


class Scheduler:
    def __init__(self):
        self.kv_cache_manager = Manager()
        self.output = None
        self.freed = []
        self.running = []

    def schedule(self):
        return self.output

    def update_from_output(self, *args):
        return "processed"

    def _free_request_blocks(self, req):
        self.freed.append(req.request_id)


def test_no_padding_skips_native_scheduler_hooks(monkeypatch, capsys):
    import sys
    from oscar_ascend.integration.deferred_scheduler import install_instance

    monkeypatch.setitem(sys.modules, "oscar_ascend.integration.specs", NS(OscarFullAttentionSpec=object))
    sched = Scheduler()
    sched.vllm_config = NS(additional_config={"oscar_prefill_kv_quant": "deferred"})
    sched.kv_cache_manager.kv_cache_config = NS(kv_cache_tensors=[])
    original = sched.kv_cache_manager.allocate_slots
    install_instance(sched)
    assert sched.kv_cache_manager.allocate_slots == original
    assert not hasattr(sched, "_oscar_deferred_ledger")
    assert "capacity_pages=0 mode=immediate" in capsys.readouterr().out


def test_native_admission_succeeds_at_zero_remaining_credit_and_reports_fallback(capsys):
    scheduler = Scheduler()
    bind_scheduler(scheduler, 0, 4, 256)
    manager = scheduler.kv_cache_manager
    manager.tables = {"a": [2], "b": [4]}
    for rid in manager.tables:
        request = NS(request_id=rid, num_prompt_tokens=512, num_computed_tokens=0)
        assert manager.allocate_slots(request, 256) is not None
    scheduler.output = NS(
        scheduled_new_reqs=[NS(req_id=rid, num_computed_tokens=0) for rid in manager.tables],
        scheduled_cached_reqs=NS(req_ids=[], num_computed_tokens=[]),
        total_num_scheduled_tokens=512, num_scheduled_tokens={"a": 256, "b": 256},
        scheduled_spec_decode_tokens={}, kv_cache_block_copies=[])
    out = scheduler.schedule()
    assert list(out.oscar_deferred.requests) == ["a"]
    assert out.num_scheduled_tokens == {"a": 256, "b": 256}
    scheduler.update_from_output(out, NS())
    logs = capsys.readouterr().out
    assert "BF16_ADMISSION" in logs and "immediate_capacity=1" in logs
    assert "BF16_USAGE" in logs and "peak_reserved_tokens=512" in logs
    manager.tables["c"] = [6]
    assert manager.allocate_slots(NS(request_id="c", num_computed_tokens=0,
                                     num_prompt_tokens=512), 256) is not None


def test_native_async_advance_and_free_before_completion_hold_each_in_flight_read(monkeypatch):
    from test_runtime_native import definitions

    methods = ("_update_after_schedule", "_request_blocks_can_be_freed", "_free_request_blocks")
    native = definitions("references/vllm-v0.30.0/vllm/v1/core/sched/scheduler.py",
                         "deferred_native_async", set(), {}, monkeypatch,
                         methods=[("Scheduler", name) for name in methods])

    class NativeScheduler(Scheduler):
        _request_blocks_can_be_freed = native._request_blocks_can_be_freed
        _free_request_blocks = native._free_request_blocks

        def schedule(self):
            native._update_after_schedule(self, self.output)
            return self.output

    scheduler = NativeScheduler()
    manager = scheduler.kv_cache_manager
    manager.free = lambda req: scheduler.freed.append(req.request_id)
    scheduler.defer_block_free = scheduler.enable_return_routed_experts = False
    class Request:
        request_id = "p"
        num_prompt_tokens = num_tokens = 512
        num_computed_tokens = num_output_placeholders = num_in_flight_tokens = 0
        use_structured_output = False

    request = Request()
    scheduler._inflight_prefills = {request}
    scheduler.requests = {"p": request}
    bind_scheduler(scheduler, 0, 4, 256)
    ledger = scheduler._oscar_deferred_ledger
    outputs = []
    for step in range(2):
        manager.tables["p"] = [1, 2][:step + 1]
        assert manager.allocate_slots(request, 256) is not None
        scheduler.output = NS(
            scheduled_new_reqs=[], scheduled_cached_reqs=NS(req_ids=["p"],
                num_computed_tokens=[request.num_computed_tokens]),
            total_num_scheduled_tokens=256, num_scheduled_tokens={"p": 256},
            scheduled_spec_decode_tokens={}, kv_cache_block_copies=[], has_structured_output_requests=False)
        outputs.append(scheduler.schedule())
        assert request.num_computed_tokens == 256 * (step + 1)
        assert outputs[step].oscar_deferred.requests["p"].start == 256 * step

    # vLLM can process aborts before its FIFO output callback. The second
    # step reads the first chunk, so neither half can be recycled early.
    scheduler._free_request_blocks(request)
    assert scheduler.freed == ["p"] and not ledger.free
    scheduler.update_from_output(outputs[0], NS())
    assert not ledger.free
    scheduler.update_from_output(outputs[1], NS())
    assert len(ledger.free) == 4 and not ledger.retired


def test_mixed_native_schedule_budgets_and_buffers_with_real_post_reorder_protocol():
    sched = Scheduler()
    bind_scheduler(sched, 0, 6, 256)
    manager = sched.kv_cache_manager
    a, b, c = [NS(request_id=i, num_computed_tokens=0, num_prompt_tokens=n)
               for i, n in zip("abc", (129, 256, 1))]
    manager.fail = True
    assert manager.allocate_slots(a, 129) is None
    assert not sched._oscar_deferred_ledger.leases
    manager.fail = False
    decode = NS(request_id="decode", num_computed_tokens=2048, num_prompt_tokens=2048)
    sched.running = [decode]
    manager.tables = {"a": [1], "b": [2], "c": [3], "decode": list(range(10, 19))}
    for r, size in ((a, 129), (b, 128), (c, 4), (decode, 4)):
        assert manager.allocate_slots(r, size) is not None
    sched.output = NS(scheduled_new_reqs=[NS(req_id=i, num_computed_tokens=0) for i in "abc"],
                      scheduled_cached_reqs=NS(req_ids=["decode"], num_computed_tokens=[2048]),
                      num_scheduled_tokens={"a": 129, "decode": 4, "b": 128, "c": 4},
                      scheduled_spec_decode_tokens={"decode": [1, 2, 3], "c": [-1] * 3},
                      total_num_scheduled_tokens=265, kv_cache_block_copies=[])
    out = sched.schedule()
    assert set(out.oscar_deferred.requests) == {"b"}
    assert not out.oscar_deferred.flush
    assert sched._oscar_deferred_ledger.immediate_single_chunk == 2
    assert sched.update_from_output(out, NS(oscar_deferred_incomplete_draft=(1,),
                                            oscar_deferred_draft_skipped_requests=("decode",))) == "processed"
    assert manager.block_pool.evicted == [{1, 18}]
    # The damaged running decode keeps progressing; wait to admit a new
    # prefill until the damaged cohort drains or gets preempted.
    fresh = NS(request_id="fresh", num_prompt_tokens=6, num_computed_tokens=0)
    assert manager.allocate_slots(fresh, 6) is None
    assert manager.allocate_slots(decode, 4) is not None
    sched.running.clear()  # e.g. paused native streaming-input session
    manager.tables["fresh"] = [44]
    assert manager.allocate_slots(fresh, 6) is not None
    sched._free_request_blocks(fresh)
    sched._free_request_blocks(decode)
    assert manager.allocate_slots(fresh, 6) is not None
    sched._free_request_blocks(fresh)
    assert set(sched._oscar_deferred_ledger.leases) == {"b"}
    sched._free_request_blocks(b)
    assert manager.block_pool.evicted[-1] == {2}


def test_just_hashed_native_page_waits_for_actual_bf16_write_and_canceled_hash_expires():
    sched = Scheduler()
    bind_scheduler(sched, 0, 6, 256)
    manager = sched.kv_cache_manager
    manager.tables = {"writer": [6], "reader": [6, 8]}
    writer = NS(request_id="writer", num_prompt_tokens=384, num_computed_tokens=0)
    reader = NS(request_id="reader", num_prompt_tokens=300, num_computed_tokens=0)
    hit = NS(get_block_ids=lambda: ([6],))
    assert manager.allocate_slots(writer, 256) is not None
    assert manager.allocate_slots(reader, 44, 256, hit) is None
    sched._free_request_blocks(writer)
    assert manager.block_pool.evicted == [{6}]
    assert sched._oscar_deferred_ledger.reserved == 0


def test_new_hit_waits_for_inflight_decode_write_and_drafter_validity():
    sched = Scheduler()
    bind_scheduler(sched, 0, 6, 256)
    manager = sched.kv_cache_manager
    manager.tables = {"decode": [6], "reader": [6, 8]}
    decode = NS(request_id="decode", num_prompt_tokens=128, num_computed_tokens=255)
    assert manager.allocate_slots(decode, 1) is not None
    sched.output = NS(scheduled_new_reqs=[], scheduled_cached_reqs=NS(req_ids=["decode"],
                      num_computed_tokens=[255]), num_scheduled_tokens={"decode": 1},
                      total_num_scheduled_tokens=1, kv_cache_block_copies=[],
                      scheduled_spec_decode_tokens={})
    inflight = sched.schedule()
    reader = NS(request_id="reader", num_prompt_tokens=300, num_computed_tokens=0)
    hit = NS(get_block_ids=lambda: ([6],))
    assert manager.allocate_slots(reader, 44, 256, hit) is None
    sched.update_from_output(inflight, NS())
    assert manager.allocate_slots(reader, 44, 256, hit) is not None


def test_stale_draft_hole_does_not_invalidate_a_reallocated_page_or_same_id():
    sched = Scheduler()
    bind_scheduler(sched, 0, 8, 256)
    manager = sched.kv_cache_manager
    manager.tables = {"r": [0]}
    req = NS(request_id="r", num_prompt_tokens=256, num_computed_tokens=0)
    manager.block_pool.get_new_blocks(1)
    assert manager.allocate_slots(req, 128) is not None
    sched.output = NS(scheduled_new_reqs=[NS(req_id="r", num_computed_tokens=0)],
                      scheduled_cached_reqs=NS(req_ids=[], num_computed_tokens=[]),
                      num_scheduled_tokens={"r": 128}, total_num_scheduled_tokens=128,
                      scheduled_spec_decode_tokens={}, kv_cache_block_copies=[])
    out = sched.schedule()
    sched._free_request_blocks(req)
    assert manager.block_pool.evicted == [{0}]
    manager.block_pool.get_new_blocks(1)
    assert manager.allocate_slots(req, 128) is not None
    sched.update_from_output(out, NS(oscar_deferred_draft_skipped_requests=("r",),
                                     oscar_deferred_incomplete_draft=(0,)))
    assert manager.block_pool.evicted == [{0}]
    manager.tables["healthy"] = [1]
    assert manager.allocate_slots(NS(request_id="healthy", num_prompt_tokens=2,
                                     num_computed_tokens=0), 2) is not None


def test_resumed_decode_only_hit_from_live_bf16_requeries_real_prompt_checkpoint(monkeypatch):
    from test_runtime_native import definitions

    # Execute the pinned get_computed_blocks unchanged so the originally
    # selected boundary includes previously generated output on resumption.
    native = definitions(
        "references/vllm-v0.30.0/vllm/v1/core/kv_cache_manager.py",
        "deferred_lookup_native", set(), {}, monkeypatch,
        methods=[("KVCacheManager", "get_computed_blocks"),
                 ("KVCacheManager", "prefix_cache_lookup_enabled")],
    )
    def blocks(*ids):
        return NS(get_block_ids=lambda: (list(ids),))

    class ResumeManager(Manager):
        get_computed_blocks = native.get_computed_blocks
        prefix_cache_lookup_enabled = native.prefix_cache_lookup_enabled
        enable_caching = True
        enable_kv_cache_events = False

        @property
        def coordinator(self):
            def longest(hashes, limit):
                assert hashes == ["resume-hash"] and limit in {383, 599}
                return ([4], 256, 128) if limit == 383 else ([4, 5], 512, 0)
            coordinator = super().coordinator
            coordinator.find_longest_cache_hit = longest
            return coordinator

        def create_kv_cache_blocks(self, found):
            return blocks(*found)

    sched = Scheduler()
    sched.kv_cache_manager = manager = ResumeManager()
    bind_scheduler(sched, 0, 16, 256)
    ledger = sched._oscar_deferred_ledger
    admit(ledger, "long-producer", 800)
    made = ledger.step([("long-producer", 0, 512, [4, 5])])
    ledger.acknowledge(made.sequence)
    resumed = NS(request_id="r", num_prompt_tokens=384, num_computed_tokens=0,
                 num_tokens=600, block_hashes=["resume-hash"], skip_reading_prefix_cache=False)
    matched, hit, junction = manager.get_computed_blocks(resumed)
    assert (hit, junction) == (256, 384)
    manager.tables["r"] = [4, 7]
    assert manager.allocate_slots(resumed, 130, hit, matched) is not None
    assert set(ledger.leases["r"].pages) == {0, 1}
    # After the packed copy is ready the full hit can use ordinary decode.
    final = ledger.step([("long-producer", 512, 800, [4, 5, 8, 9])])
    ledger.acknowledge(final.sequence)
    sched._free_request_blocks(resumed)
    assert manager.get_computed_blocks(resumed)[1] == 512


def test_retention_counts_native_removals_once_per_block_and_preemptions(monkeypatch, capsys):
    import sys
    monkeypatch.setitem(sys.modules, "vllm.v1.core.kv_cache_utils", NS(get_group_id=lambda key: key[0]))
    sched = Scheduler()
    pool = sched.kv_cache_manager.block_pool
    pool.num_gpu_blocks = 775

    def evict(block):
        previous = block.block_hash
        block.block_hash = None
        return previous is not None

    pool._maybe_evict_cached_block = evict
    bind_scheduler(sched, 0, 4, 256)
    for group in (0, 1, 2, 3):
        block = NS(block_hash=(group, b"hash"))
        assert pool._maybe_evict_cached_block(block)
        assert not pool._maybe_evict_cached_block(block)
    sched.output = NS(preempted_req_ids={"a"}, num_scheduled_tokens={}, total_num_scheduled_tokens=0)
    sched.schedule()
    log = capsys.readouterr().out
    assert "PREFIX_RETENTION step=0 native_blocks=775" in log
    assert "evicted_full_blocks=1 evicted_gdn_blocks=3 preemptions=1" in log
