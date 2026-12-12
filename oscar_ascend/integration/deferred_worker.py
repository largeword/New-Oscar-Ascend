"""Bind per-request staged prompt KV to the v0.30 native worker's batch order.

Canonical pages and the BF16 arena are both device resident. Scheduler
references remain owned until the corresponding model output is processed.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .runtime_api import OscarReadinessError


PAGE_TOKENS = 128


@dataclass(frozen=True)
class DeferredSpan:
    position: int
    count: int
    canonical_slot: int
    staging_slot: int | None


@dataclass(frozen=True)
class DeferredRow:
    req_id: str
    context_len: int
    query_begin: int
    query_end: int
    history: tuple[DeferredSpan, ...]
    writes: tuple[DeferredSpan, ...]
    flush: tuple[DeferredSpan, ...]
    immediate: bool = False


def _spans(request, start, end, block_size, stage_capacity, canonical_capacity):
    result = []
    while start < end:
        stage_index, offset = divmod(start, PAGE_TOKENS)
        block_index, block_offset = divmod(start, block_size)
        if block_index >= len(request.canonical_pages):
            raise OscarReadinessError("missing canonical FULL page for a staged prompt")
        physical = request.canonical_pages[block_index]
        if not 0 <= physical < canonical_capacity:
            raise OscarReadinessError("deferred canonical page exceeds native pool")
        stage = request.stages.get(stage_index)
        if stage is not None and not 0 <= stage < stage_capacity:
            raise OscarReadinessError("deferred arena page exceeds allocation")
        count = min(end - start, PAGE_TOKENS - offset, block_size - block_offset)
        if request.immediate:
            # A shared prefix can end inside a 128-row staging page. The
            # consumer's own suffix, including earlier steps, lives in INT2.
            if start >= request.borrowed_until:
                stage = None
            else:
                count = min(count, request.borrowed_until - start)
        result.append(DeferredSpan(start, count, physical * block_size + block_offset,
                                   None if stage is None else stage * PAGE_TOKENS + offset))
        start += count
    return tuple(result)


def bind_step_rows(step, req_ids, starts, stage_capacity, canonical_capacity):
    """Freeze the CPU request-to-query permutation used by this metadata build."""
    block_size = step.storage_block_size
    if block_size <= 0 or block_size % PAGE_TOKENS:
        raise OscarReadinessError("deferred worker requires aligned native FULL pages")
    if not starts or starts[0] != 0 or any(b < a for a, b in zip(starts, starts[1:])):
        raise OscarReadinessError("invalid query starts for deferred worker")
    if len(req_ids) > len(starts) - 1 or len(set(req_ids)) != len(req_ids):
        raise OscarReadinessError("invalid deferred request order")
    if step.requests.keys() - set(req_ids):
        raise OscarReadinessError("native batch omitted a scheduled prefill request")
    flush_by_request = {}
    for item in step.flush:
        if item.request_id not in step.requests:
            raise OscarReadinessError("flush has no scheduled owner")
        flush_by_request.setdefault(item.request_id, []).append(item)
    rows = [None] * (len(starts) - 1)
    for index, req_id in enumerate(req_ids):
        request = step.requests.get(req_id)
        if request is None:
            continue
        if not 0 <= request.start < request.end <= request.prompt_len:
            raise OscarReadinessError("invalid deferred prompt interval")
        q_start = starts[index]
        q_end = q_start + request.end - request.start
        if q_end > starts[index + 1]:
            raise OscarReadinessError("native query is shorter than the scheduled prompt interval")
        history = _spans(request, 0, request.start, block_size, stage_capacity, canonical_capacity)
        writes = _spans(request, request.start, request.end, block_size, stage_capacity, canonical_capacity)
        if request.immediate and not 0 < request.borrowed_until <= request.start:
            raise OscarReadinessError("invalid borrowed BF16 boundary")
        if not request.immediate and any(span.staging_slot is None for span in writes):
            raise OscarReadinessError("prompt writes must have a BF16 lease")
        if request.immediate and not any(span.staging_slot is not None for span in history):
            raise OscarReadinessError("immediate borrower has no BF16 history")
        flush = []
        if req_id in flush_by_request:
            if not request.finishing and not request.immediate:
                raise OscarReadinessError("flush assigned to an unfinished request")
            block_positions = {p: i for i, p in enumerate(request.canonical_pages)}
            for item in flush_by_request[req_id]:
                block, block_offset = divmod(item.slot, block_size)
                if block not in block_positions:
                    raise OscarReadinessError("flushing outside the finishing request's FULL pages")
                position = block_positions[block] * block_size + block_offset
                if (item.count <= 0 or not 0 <= item.offset < PAGE_TOKENS
                        or item.offset + item.count > PAGE_TOKENS
                        or not 0 <= item.stage_page < stage_capacity
                        or position + item.count > request.end
                        or (request.immediate and position + item.count > request.borrowed_until)
                        or item.offset != position % PAGE_TOKENS
                        or request.stages.get(position // PAGE_TOKENS) != item.stage_page):
                    raise OscarReadinessError("invalid deferred flush lease or range")
                flush.append(DeferredSpan(position, item.count, item.slot,
                                          item.stage_page * PAGE_TOKENS + item.offset))
        rows[index] = DeferredRow(req_id, request.start, q_start, q_end, history, writes, tuple(flush),
                                  immediate=request.immediate)
    return tuple(rows)


def _row_mask(slot, count):
    return ((1 << count) - 1) << (slot % PAGE_TOKENS)


class DeferredWorker:
    def __init__(self, runner, layers, capacity, draft_names):
        if capacity <= 0 or capacity % PAGE_TOKENS or not layers:
            raise OscarReadinessError("invalid deferred BF16 arena geometry")
        self.runner = runner
        self.capacity = capacity
        self.capacity_pages = capacity // PAGE_TOKENS
        self.native_blocks = min(layer.num_blocks for layer in layers.values())
        self.draft_names = frozenset(draft_names)
        self.sample_layer = (next((name for name in layers if name not in self.draft_names), None)
                             if getattr(runner, "tp_rank", 0) == 0 else None)
        self.route_tokens = dict.fromkeys(("cold", "paged_fia", "mixed", "packed"), 0)
        self.layers = {}
        for name, state in layers.items():
            # Both banks are views into the compacted snapshot tail. Do not
            # allocate another tensor after vLLM has sized its cache.
            arena = state.snapshots.staging_view(state.raw, state.num_blocks, capacity)
            self.layers[name] = replace(state, deferred_kv=arena, deferred_tracking=self)
        self.draft_written = {name: {} for name in self.draft_names}
        self.step = None
        self.written_layers = set()
        self.rows = None
        self.bound = {}
        self.draft_holes = set()
        self.scheduled = ()
        self.skipped_steps = 0

    def record_route(self, layer_name, route, prompt_rows):
        """Count real query rows once per target pass, without device reads."""
        if layer_name == self.sample_layer:
            self.route_tokens[route] += prompt_rows

    def publish(self, output):
        if self.step is not None and self.step.requests:
            raise OscarReadinessError("deferred prefill was not finalized by the preceding sampling step")
        self.runner._oscar_deferred_draft_skipped_current = False
        self.draft_holes.difference_update(getattr(output, "finished_req_ids", ()))
        self.draft_holes.difference_update(r.req_id for r in getattr(output, "scheduled_new_reqs", ()))
        cached = getattr(output, "scheduled_cached_reqs", None)
        self.draft_holes.difference_update(getattr(cached, "resumed_req_ids", ()))
        self.scheduled = tuple(getattr(output, "num_scheduled_tokens", self.runner.input_batch.req_ids))
        self.runner._oscar_deferred_skip_draft = not self.draft_holes.isdisjoint(self.scheduled)
        if not getattr(output, "total_num_scheduled_tokens", 1):
            self.runner._oscar_deferred_prefill_active = False
            self.step = None
            self.bound.clear()
            return
        if not hasattr(output, "oscar_deferred"):
            raise OscarReadinessError("deferred worker did not receive scheduler staging leases")
        self.step = output.oscar_deferred
        self.bound.clear()
        self.rows = None
        self.written_layers.clear()
        self.runner._oscar_deferred_prefill_active = bool(self.step.requests)
        for page in self.step.new_stage_pages:
            for validity in self.draft_written.values():
                validity.pop(page, None)
        for src, dst, count in self.step.copies:
            if (min(src, dst) < 0 or max(src, dst) >= self.capacity_pages or src == dst
                    or not 0 < count <= PAGE_TOKENS):
                raise OscarReadinessError("invalid BF16 staging COW operation")
            start, dest = src * PAGE_TOKENS, dst * PAGE_TOKENS
            for state in self.layers.values():
                arena = state.deferred_kv
                arena[dest:dest + count].copy_(arena[start:start + count])
            for validity in self.draft_written.values():
                validity[dst] = validity.get(src, 0) & ((1 << count) - 1)

    def note_draft_skip(self):
        # v0.30 can skip the entire proposer if a member reaches its context
        # limit. The native runner will not have produced KV for these rows.
        if self.step is not None and self.scheduled and not self.runner._oscar_deferred_draft_skipped_current:
            self.draft_holes.update(self.scheduled)
            self.runner._oscar_deferred_draft_skipped_current = True
            self.skipped_steps += 1

    def bind(self, common, metadata, layer_names):
        if (metadata.capture_origin or metadata.dummy_origin
                or (metadata.is_draft and metadata.draft_index != 0)
                or self.step is None or not self.step.requests):
            return metadata
        cpu_starts = getattr(common, "query_start_loc_cpu", None)
        if cpu_starts is None or cpu_starts.device.type != "cpu":
            raise OscarReadinessError("deferred attention needs native CPU query starts")
        req_ids = tuple(self.runner.input_batch.req_ids)
        starts = tuple(cpu_starts[:metadata.num_reqs + 1].tolist())
        cache_key = (req_ids, starts, metadata.is_draft)
        rows = self.bound.get(cache_key)
        if rows is None:
            rows = bind_step_rows(self.step, req_ids, starts, self.capacity_pages, self.native_blocks)
            if metadata.is_draft:
                # Native metadata builders can serve the whole FULL group,
                # which includes both target and draft layer names.
                for name in self.draft_names:
                    self._check_draft_history(name, rows)
            self.bound[cache_key] = rows
        if not metadata.is_draft:
            self.rows = rows
        return replace(metadata, deferred_rows=rows, query_start_loc_cpu=cpu_starts[:metadata.num_reqs + 1])

    def _check_draft_history(self, name, rows):
        validity = self.draft_written[name]
        for row in rows:
            if row is None:
                continue
            for span in row.history:
                if span.staging_slot is not None:
                    page = span.staging_slot // PAGE_TOKENS
                    mask = _row_mask(span.staging_slot, span.count)
                    if validity.get(page, 0) & mask != mask:
                        raise OscarReadinessError("native drafter skipped KV positions needed by this prefill")

    def written(self, layer_name, rows):
        if layer_name in self.written_layers:
            raise OscarReadinessError(f"duplicate deferred execution for FULL layer {layer_name}")
        self.written_layers.add(layer_name)
        if layer_name in self.draft_names:
            validity = self.draft_written[layer_name]
            for row in rows:
                if row is None:
                    continue
                for span in row.writes:
                    if span.staging_slot is None:
                        continue
                    page = span.staging_slot // PAGE_TOKENS
                    validity[page] = validity.get(page, 0) | _row_mask(span.staging_slot, span.count)

    def _draft_spans(self, name):
        """Get rows actually produced by the drafter before a skipped final pass."""
        validity = self.draft_written[name]
        for row in self.rows:
            if row is None:
                continue
            for span in row.flush:
                bits = validity.get(span.staging_slot // PAGE_TOKENS, 0)
                mask = (bits >> (span.staging_slot % PAGE_TOKENS)) & ((1 << span.count) - 1)
                while mask:
                    offset = (mask & -mask).bit_length() - 1
                    shifted = mask >> offset
                    count = ((shifted + 1) & ~shifted).bit_length() - 1
                    yield DeferredSpan(span.position + offset, count,
                                       span.canonical_slot + offset, span.staging_slot + offset)
                    mask &= ~(((1 << count) - 1) << offset)

    def finish(self, provider, result):
        if self.step is None:
            return
        output = getattr(result, "_model_runner_output", result)
        if self.runner._oscar_deferred_draft_skipped_current:
            output.oscar_deferred_draft_skipped_requests = self.scheduled
        if not self.step.requests:
            self.step = None
            self.runner._oscar_deferred_draft_skipped_current = False
            return
        missing = self.layers.keys() - self.written_layers
        if self.rows is None or missing - self.draft_names:
            raise OscarReadinessError("target FULL layer(s) skipped deferred prefill execution")
        if self.sample_layer is not None and any(r.finishing for r in self.step.requests.values()):
            totals = " ".join(f"{key}_tokens={count}" for key, count in self.route_tokens.items())
            print(f"[oscar] BF16_ROUTES layer={self.sample_layer} tp_rank=0 "
                  f"step={self.step.sequence} {totals}", flush=True)
        if missing:
            from .deferred_attention import flush_deferred_spans
            fallback_writes = False
            for name in missing:
                spans = tuple(self._draft_spans(name))
                if spans:
                    flush_deferred_spans(self.layers[name], spans, provider)
                    fallback_writes = True
            invalid = {s.canonical_slot // self.step.storage_block_size
                       for row in self.rows if row is not None for s in row.writes}
            # The native async D2H event was recorded *before* this skipped-
            # drafter recovery. Order the result fence after the extra flush.
            if fallback_writes and self.runner.device.type == "npu":
                import torch
                if hasattr(result, "async_copy_ready_event"):
                    stream = self.runner.async_output_copy_stream
                    stream.wait_stream(torch.npu.current_stream(self.runner.device))
                    result.async_copy_ready_event.record(stream)
                else:
                    torch.npu.current_stream(self.runner.device).synchronize()
            output.oscar_deferred_incomplete_draft = tuple(sorted(invalid))
        self.step = None
        self.rows = None
        self.bound.clear()
        self.runner._oscar_deferred_prefill_active = False
        self.runner._oscar_deferred_draft_skipped_current = False
