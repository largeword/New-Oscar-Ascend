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
    assert sum(r.count for r in both.flush) == 270
    assert {r.request_id for r in both.flush} == {"short"}
    assert both.requests["long"].stages[0] == both.requests["short"].stages[0]
    assert both.requests["short"].canonical_pages == (5, 9)
    ledger.acknowledge(both.sequence)
    admit(ledger, "packed", 260, 256, [5])
    done = ledger.step([("long", 384, 600, [5, 7, 8]), ("packed", 256, 260, [5, 10])])
    assert 0 in done.requests["long"].stages
    assert 0 not in done.requests["packed"].stages
    assert sum(r.count for r in done.flush) == 344 + 4
    ledger.acknowledge(done.sequence)
    assert len(ledger.free) == ledger.capacity and ledger.reserved == 0
    assert not evicted


def test_credit_is_reserved_for_whole_suffix_and_no_leak_on_abort_or_stale_ack():
    ledger, evicted = new_ledger(4)
    admit(ledger, "a", 512)
    assert ledger.admission(5, 0, ()) is None
    st = ledger.step([("a", 0, 130, [2])])
    ledger.release("a")
    assert set(evicted) == {2}
    assert len(ledger.free) == 2 and ledger.reserved == 0
    admit(ledger, "a", 130)
    new_epoch = ledger.leases["a"].epoch
    st2 = ledger.step([("a", 0, 130, [2])])
    assert not set(st2.new_stage_pages) & set(st.new_stage_pages)
    ledger.acknowledge(st.sequence)
    assert ledger.leases["a"].epoch == new_epoch
    ledger.acknowledge(st2.sequence)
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
    cloned = ledger.step([("b", 160, 220, [4])], [(3, 4)])
    assert [n for _, _, n in cloned.copies] == [128, 32]
    assert tuple(dst for _, dst, _ in cloned.copies) == cloned.new_stage_pages
    assert {(x.slot, x.count) for x in cloned.flush} == {(4 * 256, 128), (4 * 256 + 128, 92)}
    ledger.acknowledge(cloned.sequence)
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
    assert [r.count for r in final.flush if r.request_id == "b"] == [128, 48]
    ledger.acknowledge(final.sequence)
    assert len(ledger.free) == ledger.capacity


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
    assert set(out.oscar_deferred.requests) == {"a", "b", "c"}
    assert [x.request_id for x in out.oscar_deferred.flush] == ["a", "a", "c"]
    assert [x.count for x in out.oscar_deferred.flush] == [128, 1, 1]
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
