"""v0.30 host ownership and completion fences for staged prompt KV pages."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from functools import wraps

from .deferred_budget import STAGE_PAGE_TOKENS as PAGE, staging_token_capacity


def _pages(tokens):
    return (tokens + PAGE - 1) // PAGE


@dataclass(frozen=True)
class DeferredRequest:
    epoch: int
    start: int
    end: int
    prompt_len: int
    stages: dict[int, int]
    finishing: bool
    canonical_pages: tuple[int, ...]
    immediate: bool = False
    borrowed_until: int = 0


@dataclass(frozen=True)
class DeferredRange:
    stage_page: int
    slot: int
    count: int
    offset: int
    request_id: str


@dataclass(frozen=True)
class DeferredStep:
    storage_block_size: int
    requests: dict[str, DeferredRequest]
    flush: tuple[DeferredRange, ...]
    copies: tuple[tuple[int, int, int], ...]
    sequence: int
    new_stage_pages: tuple[int, ...]


@dataclass(eq=False)
class _Page:
    arena: int
    physical: int
    length: int = 0
    packing_end: int = 0
    write_seq: int = 0
    pack_seq: int = 0
    last_use: int = 0
    refs: int = 0


@dataclass
class _Lease:
    epoch: int
    prompt: int
    hit: int
    requested: int | None
    pages: dict[int, _Page] = field(default_factory=dict)
    credit: int = 0
    immediate: bool = False
    closing: int = 0


class DeferredLedger:
    """Grant staging credit after vLLM has scheduled the first actual chunk.

    Private pages and shared prefix references are counted separately.
    Native physical block IDs name final INT2 destinations. BF16 arena IDs
    live until the last read fence, including readers writing their own INT2.
    """

    def __init__(self, capacity_pages, storage_block_size, invalidate):
        if capacity_pages < 0 or storage_block_size <= 0 or storage_block_size % PAGE:
            raise ValueError("invalid OSCAR deferred arena or FULL page geometry")
        self.block_size = storage_block_size
        self.per_block = storage_block_size // PAGE
        self.capacity = capacity_pages
        self.free = list(reversed(range(capacity_pages)))
        self.reserved = 0
        self.by_physical: dict[int, _Page] = {}
        self.leases: dict[str, _Lease] = {}
        self.retired = defaultdict(list)
        self.closing = defaultdict(list)
        self.invalidate = invalidate
        self.sequence = 0
        self.completed = 0
        self.epoch = 0
        self.high_water = 0
        self.admitted = 0
        self.deferred = 0
        self.immediate_single_chunk = 0
        self.immediate_packed_history = 0
        self.immediate_capacity = 0
        self.shared_requests = 0
        self.reservation_peak = 0
        self.blocked_producer = 0
        self.shared_rows = 0
        self.local_prefix_rows = 0
        self.fresh_prompt_rows = 0
        self.prefix_hit_admissions = 0
        self.evicted_full_blocks = 0
        self.evicted_gdn_blocks = 0
        self.preemptions = 0
        self.packed_rows = 0
        self.finishes = 0

    def physical_page(self, blocks, index):
        return blocks[index // self.per_block] * self.per_block + index % self.per_block

    def needs_bf16(self, hit, blocks):
        """Whether the native decode reader would see uncommitted INT2."""
        for index in range(_pages(hit)):
            page = self.by_physical.get(self.physical_page(blocks, index))
            if page is not None and (
                page.packing_end < min(PAGE, hit - index * PAGE)
                or page.pack_seq > self.completed
            ):
                return True
        return False

    def admission(self, prompt, hit, blocks):
        """A failed native allocation must not consume arena credit or references."""
        shared = {}
        if not self.by_physical:
            return _pages(prompt) - hit // PAGE, shared
        for index in range(_pages(hit)):
            page = self.by_physical.get(self.physical_page(blocks, index))
            if page is None:
                continue
            needed = min(PAGE, hit - index * PAGE)
            if page.write_seq > self.completed or page.length < needed:
                self.blocked_producer += 1
                return None
            if page.packing_end < needed or page.pack_seq > self.completed:
                shared[index] = page
        # A partial native block may be redirected by CoW. Reserve the cost
        # of private copies of staged BF16 subpages of that block.
        full_parts = range(hit // self.block_size * self.per_block, hit // PAGE)
        credit = _pages(prompt) - hit // PAGE + sum(i in shared for i in full_parts)
        # Only an unfinished producer can make this lookup unsafe. Even if
        # no staging pages are free the native allocation must proceed.
        return credit, shared

    def admit(self, rid, prompt, proposal, hit):
        credit, shared = proposal
        self.epoch += 1
        self.leases[rid] = _Lease(self.epoch, prompt, hit, credit, shared)
        for page in shared.values():
            page.refs += 1

    def _assign_routes(self, spans):
        """Choose the write path once, without reordering the native batch."""
        candidates = []
        for rid, start, end, _ in spans:
            lease = self.leases[rid]
            if lease.requested is None:
                continue
            if start != lease.hit:
                raise RuntimeError("OSCAR first scheduled prompt differs from the native admission")
            self.admitted += 1
            self.prefix_hit_admissions += int(start > 0)
            self.local_prefix_rows += start
            self.fresh_prompt_rows += lease.prompt - start
            if lease.pages:
                self.shared_requests += 1
                self.shared_rows += sum(min(PAGE, start - i * PAGE) for i in lease.pages)
            # A single chunk cannot reuse its own BF16 across steps. A
            # committed INT2 prefix prevents the contiguous paged FIA route.
            if end == lease.prompt:
                self.immediate_single_chunk += 1
            elif len(lease.pages) != _pages(start):
                self.immediate_packed_history += 1
            else:
                candidates.append(lease)
                continue
            lease.immediate = True
            lease.requested = None

        # Prefer cold multi-chunk prompts, then fully staged hits. Keep
        # native ordering within each class. A failed reservation never
        # blocks the next candidate or withdraws an existing producer's quota.
        for lease in sorted(candidates, key=lambda item: bool(item.hit)):
            if lease.requested > len(self.free) - self.reserved:
                self.immediate_capacity += 1
                lease.immediate = True
            else:
                self.deferred += 1
                lease.credit = lease.requested
                self.reserved += lease.credit
                self.reservation_peak = max(
                    self.reservation_peak, self.capacity - len(self.free) + self.reserved)
            lease.requested = None

    def _allocate(self, lease, physical, fresh):
        if lease.credit <= 0 or not self.free or physical in self.by_physical:
            raise RuntimeError("OSCAR deferred BF16 page ownership or reservation mismatch")
        lease.credit -= 1
        self.reserved -= 1
        page = _Page(self.free.pop(), physical, refs=1)
        fresh.append(page.arena)
        self.by_physical[physical] = page
        self.high_water = max(self.high_water, self.capacity - len(self.free))
        return page

    def _drop(self, page):
        page.refs -= 1
        if page.refs:
            return
        if self.by_physical.pop(page.physical) is not page:
            raise RuntimeError("OSCAR deferred stale physical page")
        if page.length > page.packing_end or page.pack_seq > self.completed:
            # The block is still owned by vLLM. Remove any hash referencing
            # uncommitted bytes before returning it to the native pool.
            self.invalidate(page.physical // self.per_block)
        if page.last_use > self.completed:
            self.retired[page.last_use].append(page.arena)
        else:
            self.free.append(page.arena)

    def release(self, rid):
        lease = self.leases.pop(rid, None)
        if lease is None:
            return
        self.reserved -= lease.credit
        for page in lease.pages.values():
            self._drop(page)

    def step(self, spans, native_copies=()):
        """spans are (request_id, fresh_start, fresh_end, physical FULL blocks)."""
        spans = tuple(spans)
        self._assign_routes(spans)
        self.sequence += 1
        seq = self.sequence
        views, copies, flush, fresh = {}, [], [], []
        cow_from = {dst: src for src, dst in native_copies}
        for rid, start, end, blocks in spans:
            lease = self.leases[rid]
            if lease.closing or not 0 <= start < end <= lease.prompt:
                raise RuntimeError("invalid OSCAR deferred prompt span")
            finishing = end == lease.prompt
            if finishing:
                self.finishes += 1
                lease.closing = seq
                self.closing[seq].append((rid, lease.epoch))
            if lease.immediate and not lease.pages:
                # Native writer, no staged history. Keep the lease so this
                # choice survives subsequent steps even when quota frees up.
                continue
            copied_to_int2 = []
            for index, source in tuple(lease.pages.items()):
                physical = self.physical_page(blocks, index)
                if physical != source.physical:
                    if cow_from.get(physical // self.per_block) != source.physical // self.per_block:
                        raise RuntimeError("OSCAR deferred BF16 source changed without native COW")
                    if lease.immediate:
                        # The native copy cannot include a pending BF16
                        # prefix. Borrow it for this read, then pack directly
                        # to the private destination. No BF16 credit needed.
                        source.last_use = seq
                        stop = min(source.length, lease.hit - index * PAGE)
                        offset = source.packing_end if source.pack_seq <= self.completed else 0
                        if offset < stop:
                            flush.append(DeferredRange(source.arena, physical * PAGE + offset,
                                                       stop - offset, offset, rid))
                            self.packed_rows += stop - offset
                        copied_to_int2.append(index)
                        continue
                    page = self._allocate(lease, physical, fresh)
                    page.length = min(source.length, max(0, start - index * PAGE))
                    # Worker COW runs before this step's pack. A sibling
                    # earlier in the same finishing batch may have *scheduled*
                    # quantization, but no committed bytes were copied.
                    if source.pack_seq <= self.completed:
                        page.packing_end = min(page.length, source.packing_end)
                    page.pack_seq = seq if page.packing_end else 0
                    page.write_seq = page.last_use = source.last_use = seq
                    copies.append((source.arena, page.arena, page.length))
                    lease.pages[index] = page
                    self._drop(source)
                lease.pages[index].last_use = seq
            writes = () if lease.immediate else range(start // PAGE, _pages(end))
            for index in writes:
                physical = self.physical_page(blocks, index)
                page = lease.pages.get(index)
                offset = max(0, start - index * PAGE)
                if page is None:
                    if offset:
                        raise RuntimeError("OSCAR deferred missing BF16 prefix of partial write page")
                    page = lease.pages[index] = self._allocate(lease, physical, fresh)
                if page.length != offset or page.physical != physical:
                    raise RuntimeError("OSCAR deferred overlapping or out-of-order prompt write")
                page.length = min(PAGE, end - index * PAGE)
                page.last_use = page.write_seq = seq
            views[rid] = DeferredRequest(
                lease.epoch, start, end, lease.prompt,
                {index: page.arena for index, page in lease.pages.items()},
                finishing, tuple(blocks[:(end + self.block_size - 1) // self.block_size]),
                lease.immediate, lease.hit if lease.immediate else 0,
            )
            for index in copied_to_int2:
                self._drop(lease.pages.pop(index))
            if finishing:
                limit = lease.hit if lease.immediate else end
                for index, page in sorted(lease.pages.items()):
                    stop = min(page.length, limit - index * PAGE)
                    offset = page.packing_end
                    if stop > offset:
                        flush.append(DeferredRange(page.arena, page.physical * PAGE + offset,
                                                   stop - offset, offset, rid))
                        self.packed_rows += stop - offset
                        page.packing_end = stop
                        page.pack_seq = seq
        return DeferredStep(self.block_size, views, tuple(flush), tuple(copies),
                            seq, tuple(fresh))

    def acknowledge(self, seq):
        if seq != self.completed + 1:
            raise RuntimeError("OSCAR deferred scheduler outputs acknowledged out of order")
        self.completed = seq
        for rid, epoch in self.closing.pop(seq, ()):
            lease = self.leases.get(rid)
            if lease is not None and lease.epoch == epoch:
                self.release(rid)
        self.free.extend(self.retired.pop(seq, ()))



def build_step(scheduler, output):
    ledger = scheduler._oscar_deferred_ledger
    if not ledger.leases:
        return ledger.step(())  # decode-only, keep the asynchronous fence sequence
    group = scheduler._oscar_deferred_group
    starts = {r.req_id: r.num_computed_tokens for r in output.scheduled_new_reqs}
    cached = output.scheduled_cached_reqs
    starts.update(zip(cached.req_ids, cached.num_computed_tokens))
    spans = []
    for rid, n in output.num_scheduled_tokens.items():
        lease = ledger.leases.get(rid)
        if lease is None or lease.closing:
            continue
        start = starts[rid]
        # Native final-prompt padding may include speculative placeholders.
        real_n = n - len(output.scheduled_spec_decode_tokens.get(rid, ()))
        end = min(lease.prompt, start + real_n)
        if end > start:
            blocks = scheduler.kv_cache_manager.get_block_ids(rid)[group]
            spans.append((rid, start, end, blocks))
    return ledger.step(spans, output.kv_cache_block_copies or ())


def install_instance(scheduler):
    """Bind after the v0.30 scheduler and its Ascend subclass have initialized."""
    from .specs import OscarFullAttentionSpec

    config = scheduler.vllm_config
    if config.additional_config.get("oscar_prefill_kv_quant") != "deferred":
        return
    if hasattr(scheduler, "_oscar_deferred_ledger"):
        return
    manager = scheduler.kv_cache_manager
    capacity = staging_token_capacity(config, manager.kv_cache_config) // PAGE
    if not capacity:
        print("[oscar] BF16_ADMISSION capacity_pages=0 mode=immediate", flush=True)
        return
    groups = manager.kv_cache_config.kv_cache_groups
    full = [(idx, g.kv_cache_spec) for idx, g in enumerate(groups)
            if isinstance(g.kv_cache_spec, OscarFullAttentionSpec)]
    if len(full) != 1:
        raise RuntimeError("OSCAR deferred prefill requires one canonical FULL group")
    group, spec = full[0]
    bind_scheduler(scheduler, group, capacity, spec.storage_block_size)


def bind_scheduler(scheduler, group, capacity, block_size):
    manager = scheduler.kv_cache_manager
    pool = manager.block_pool
    ledger = DeferredLedger(capacity, block_size, lambda b: pool.evict_blocks({b}))
    scheduler._oscar_deferred_ledger = ledger
    scheduler._oscar_deferred_group = group
    native_allocate = manager.allocate_slots
    native_schedule = scheduler.schedule
    native_output = scheduler.update_from_output
    native_free = scheduler._free_request_blocks
    native_blocks = pool.get_new_blocks
    native_lookup = manager.get_computed_blocks
    generations = {}
    poisoned = set()
    in_flight = {}
    unpublished = {}
    pending_writes = {}
    active_epochs = {}
    draft_holes = set()
    next_epoch = 0

    # Count successful physical removals, including explicit invalidations.
    # A block can have several hashes, and one joint hit uses multiple groups.
    if hasattr(pool, "_maybe_evict_cached_block"):
        from vllm.v1.core.kv_cache_utils import get_group_id
        native_evict = pool._maybe_evict_cached_block

        @wraps(native_evict)
        def evict(block):
            key = block.block_hash
            removed = native_evict(block)
            if removed and key is not None:
                if get_group_id(key) == group:
                    ledger.evicted_full_blocks += 1
                else:
                    ledger.evicted_gdn_blocks += 1
            return removed

        pool._maybe_evict_cached_block = evict

    def being_written(blocks, length):
        matched = set(blocks[:(length + block_size - 1) // block_size])
        return bool(matched) and (
            not matched.isdisjoint(pending_writes)
            or any(matched.intersection(pages) for pages in unpublished.values())
        )

    @wraps(native_blocks)
    def get_new_blocks(*args, **kwargs):
        allocated = native_blocks(*args, **kwargs)
        for block in allocated:
            idx = block.block_id
            generations[idx] = generations.get(idx, 0) + 1
            poisoned.discard(idx)
            pending_writes.pop(idx, None)
        return allocated

    @wraps(native_lookup)
    def lookup(request):
        result = native_lookup(request)
        if not poisoned and result[1] < request.num_prompt_tokens:
            return result
        removed = set()
        prompt_bound = False
        while result[1]:
            blocks, hit, _ = result
            ids = blocks.get_block_ids()[group]
            stale = poisoned.intersection(ids)
            if stale:
                if stale & removed:
                    raise RuntimeError("OSCAR native lookup returned an evicted draft-hole block")
                # A formerly partial block may have been hashed after the
                # worker reported the hole. Multiple blocks can share a hash.
                pool.evict_blocks(stale)
                removed.update(stale)
            elif (not prompt_bound and hit >= request.num_prompt_tokens
                  and (being_written(ids, hit) or ledger.needs_bf16(hit, ids))):
                # get_computed_blocks uses request.num_tokens-1. On preemption
                # that includes previously generated output. If an unfinished
                # sibling supplied a raw BF16 prefix, retain one prompt row to
                # run the deferred reader/finalizer on resume. Ask the native
                # coordinator for a real joint GDN/FULL endpoint; simple block
                # slicing could point at a GDN checkpoint that no longer exists.
                prompt_bound = True
            else:
                break
            if prompt_bound:
                limit = max(request.num_prompt_tokens - 1, 0)
                found, hit, uncached = manager.coordinator.find_longest_cache_hit(
                    request.block_hashes, limit)
                boundary = hit + uncached if uncached else 0
                result = manager.create_kv_cache_blocks(found), hit, boundary
            else:
                result = native_lookup(request)
        return result

    @wraps(native_allocate)
    def allocate(request, num_new_tokens, *args, **kwargs):
        nonlocal next_epoch
        local = args[0] if args else kwargs.get("num_new_computed_tokens", 0)
        computed = args[1] if len(args) > 1 else kwargs.get("new_computed_blocks")
        rid = request.request_id
        start = request.num_computed_tokens + local
        if (draft_holes and rid not in active_epochs
                and any(r.request_id in draft_holes for r in scheduler.running)):
            # Drain the cohort that native MTP skipped, allowing its running
            # prefills and decodes to continue. This bounds skip propagation.
            return None
        proposal = None
        if num_new_tokens and start < request.num_prompt_tokens and rid not in ledger.leases:
            blocks = computed.get_block_ids()[group] if local else ()
            if start and not local:
                blocks = manager.get_block_ids(rid)[group]
            if being_written(blocks, start):
                ledger.blocked_producer += 1
                return None
            proposal = ledger.admission(request.num_prompt_tokens, start, blocks)
            if proposal is None:
                return None
        elif local and rid not in active_epochs:
            blocks = computed.get_block_ids()[group]
            if being_written(blocks, start) or ledger.needs_bf16(start, blocks):
                ledger.blocked_producer += 1
                return None
        result = native_allocate(request, num_new_tokens, *args, **kwargs)
        if result is not None and proposal is not None:
            ledger.admit(rid, request.num_prompt_tokens, proposal, start)
        if result is not None:
            if rid not in active_epochs:
                next_epoch += 1
                active_epochs[rid] = next_epoch
            if num_new_tokens:
                table = manager.coordinator.single_type_managers[group].req_to_blocks[rid]
                unpublished[rid] = {b.block_id for b in table[
                    start // block_size:(start + num_new_tokens + block_size - 1) // block_size]}
        return result

    @wraps(native_schedule)
    def schedule(*args, **kwargs):
        out = native_schedule(*args, **kwargs)
        preempted = getattr(out, "preempted_req_ids", None)
        ledger.preemptions += len(preempted or ())
        prior_admitted = ledger.admitted
        if unpublished.keys() != out.num_scheduled_tokens.keys():
            raise RuntimeError("OSCAR deferred allocated KV outside the scheduled batch")
        if out.total_num_scheduled_tokens:
            step = build_step(scheduler, out)
            if ledger.admitted != prior_admitted:
                print(f"[oscar] BF16_ADMISSION step={step.sequence} "
                      f"admissions={ledger.admitted} deferred={ledger.deferred} "
                      f"immediate_single_chunk={ledger.immediate_single_chunk} "
                      f"immediate_packed_history={ledger.immediate_packed_history} "
                      f"immediate_capacity={ledger.immediate_capacity} "
                      f"shared_bf16_requests={ledger.shared_requests} "
                      f"producer_wait_attempts={ledger.blocked_producer} "
                      f"admitted_local_prefix_tokens={ledger.local_prefix_rows} "
                      f"admitted_fresh_prompt_tokens={ledger.fresh_prompt_rows}", flush=True)
            out.oscar_deferred = step
            owned = {
                block: generations.get(block, 0)
                for r in step.requests.values() for block in r.canonical_pages
            }
            # allocate_slots already saw the pre-advance positions and the
            # exact write ranges. Do not fetch the table again per decode.
            written = {}
            for rid, changed in unpublished.items():
                written[rid] = active_epochs[rid], changed
                owned.update((b, generations.get(b, 0)) for b in changed)
                pending_writes.update((b, step.sequence) for b in changed)
            in_flight[step.sequence] = owned, written
        if (ledger.admitted != prior_admitted or preempted
                or (getattr(out, "finished_req_ids", None) and not active_epochs)):
            print(f"[oscar] PREFIX_RETENTION step={ledger.sequence} "
                  f"native_blocks={getattr(pool, 'num_gpu_blocks', 'unknown')} "
                  f"admissions={ledger.admitted} prefix_hit_admissions={ledger.prefix_hit_admissions} "
                  f"evicted_full_blocks={ledger.evicted_full_blocks} "
                  f"evicted_gdn_blocks={ledger.evicted_gdn_blocks} "
                  f"preemptions={ledger.preemptions}", flush=True)
        unpublished.clear()
        return out

    @wraps(native_output)
    def update(scheduler_output, model_runner_output, *args, **kwargs):
        step = getattr(scheduler_output, "oscar_deferred", None)
        if step is not None:
            owned, written = in_flight.pop(step.sequence)
            for _, changed in written.values():
                for block in changed:
                    if pending_writes.get(block) == step.sequence:
                        del pending_writes[block]
            damaged = set(getattr(model_runner_output, "oscar_deferred_incomplete_draft", ()))
            skipped = getattr(model_runner_output, "oscar_deferred_draft_skipped_requests", ())
            for rid in skipped:
                epoch, blocks = written[rid]
                damaged.update(blocks)
                if active_epochs.get(rid) == epoch:
                    draft_holes.add(rid)
            if not damaged.issubset(owned):
                raise RuntimeError("OSCAR deferred worker reported an unknown draft-hole block")
            current = {idx for idx in damaged if generations.get(idx, 0) == owned[idx]}
            if current:
                pool.evict_blocks(current)
                poisoned.update(current)
            finished = len(ledger.closing.get(step.sequence, ()))
            ledger.acknowledge(step.sequence)
            if finished or step.requests:
                used = ledger.capacity - len(ledger.free)
                print(f"[oscar] BF16_USAGE step={step.sequence} finished={finished} "
                      f"unique_pack_rows={sum(r.count for r in step.flush)} "
                      f"unique_pack_rows_total={ledger.packed_rows} "
                      f"shared_tokens_total={ledger.shared_rows} "
                      f"used_tokens={used * PAGE} reserved_tokens={(used + ledger.reserved) * PAGE} "
                      f"peak_used_tokens={ledger.high_water * PAGE} "
                      f"peak_reserved_tokens={ledger.reservation_peak * PAGE}", flush=True)
        return native_output(scheduler_output, model_runner_output, *args, **kwargs)

    @wraps(native_free)
    def free(request, *args, **kwargs):
        rid = request.request_id
        active_epochs.pop(rid, None)
        draft_holes.discard(rid)
        provisional = unpublished.pop(rid, None)
        if provisional:
            # Native allocate_slots may have hashed writes that were canceled
            # by a higher priority admission during the same schedule() call.
            pool.evict_blocks(provisional)
        ledger.release(request.request_id)
        return native_free(request, *args, **kwargs)

    pool.get_new_blocks = get_new_blocks
    manager.get_computed_blocks = lookup
    manager.allocate_slots = allocate
    scheduler.schedule = schedule
    scheduler.update_from_output = update
    scheduler._free_request_blocks = free
