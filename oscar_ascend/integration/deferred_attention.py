"""Eager FULL attention on retained BF16 prompt pages and committed INT2 pages.

The scheduler supplies stable source/target ranges, never data from an NPU
tensor. Exact-window snapshots follow the existing physical-page ABI. The
pack-only launch runs the ordinary AscendC codec directly into the native
destination, after all completing requests have supplied their current rows.
"""
from dataclasses import replace
from itertools import groupby

import torch

from .guard_diag import run_status_guard
from .runtime_api import OscarReadinessError

_PAGE = 128
_QUERY = 128
_KV = 256


def _check(ops, site, bad):
    status = bad.reshape(-1).to(torch.int32).contiguous()
    empty = status[:0]
    run_status_guard(ops, site, [("deferred", status), ("", empty), ("", empty), ("", empty)])


def _child(metadata, rb, re, starts, *, ordinary=False):
    from .metadata import slice_window_map

    begin, end = starts[rb], starts[re]
    ends = tuple(value - begin for value in starts[rb + 1:re + 1])
    # Keep the native zero-history proof for any immediate requests in the
    # original fresh suffix. Never infer it from the length of the child.
    plan = metadata.current_only_plan if ordinary else None
    if plan is not None:
        first = max(rb, plan.prefix_requests)
        if first < re <= plan.prefix_requests + plan.fresh_requests:
            plan = replace(plan, prefix_requests=first - rb, prefix_tokens=starts[first] - begin,
                           fresh_requests=re - first, fresh_tokens=end - starts[first],
                           cumulative=tuple(v - starts[first] for v in starts[first + 1:re + 1]),
                           padded_tokens=0)
        else:
            plan = None
    return replace(
        metadata, deferred_rows=None, deferred_store=None, current_only_plan=plan,
        query_start_loc=metadata.query_start_loc[rb:re + 1] - begin,
        query_start_loc_cpu=metadata.query_start_loc_cpu[rb:re + 1] - begin,
        slot_mapping=metadata.slot_mapping[begin:end], seq_lens=metadata.seq_lens[rb:re],
        block_tables=metadata.block_tables[rb:re], num_reqs=re - rb,
        num_actual_tokens=end - begin, num_input_tokens=end - begin,
        max_query_len=max(starts[i + 1] - starts[i] for i in range(rb, re)),
        current_cumulative=ends, mixed_decode_split=ordinary and metadata.mixed_decode_split,
        prepare_region=None,
        cv_shape_tokens=None, window_map=slice_window_map(metadata, rb, re))


def _consecutive(spans):
    """Coalesce a contiguous physical and BF16 range without crossing holes."""
    run = None
    for span in spans:
        if (run is not None and run.position + run.count == span.position
                and run.canonical_slot + run.count == span.canonical_slot
                and ((run.staging_slot is None and span.staging_slot is None)
                     or (run.staging_slot is not None and span.staging_slot is not None
                         and run.staging_slot + run.count == span.staging_slot))):
            run = replace(run, count=run.count + span.count)
        else:
            if run is not None:
                yield run
            run = span
    if run is not None:
        yield run


def _bounds(state, span, require_bf16=False):
    if (span.count <= 0 or span.position < 0 or span.canonical_slot < 0
            or span.canonical_slot + span.count > state.num_blocks * state.spec.block_size
            or (require_bf16 and span.staging_slot is None)
            or (span.staging_slot is not None and
                not 0 <= span.staging_slot <= len(state.deferred_kv) - span.count)):
        raise OscarReadinessError("deferred span is outside the physical or staging pool")


def _positions(spans, attr, device):
    if len(spans) == 1:
        first = getattr(spans[0], attr)
        return torch.arange(first, first + spans[0].count, device=device, dtype=torch.long)
    # Transfer only run origins and lengths. Supplying output_size keeps
    # repeat_interleave from reading its sum back from the device.
    origins, lengths, rows = [], [], 0
    for span in spans:
        origins.append(getattr(span, attr) - rows)
        lengths.append(span.count)
        rows += span.count
    offsets = torch.tensor(origins, dtype=torch.long, device=device)
    counts = torch.tensor(lengths, dtype=torch.long, device=device)
    return torch.repeat_interleave(offsets, counts, output_size=rows) + torch.arange(
        rows, device=device, dtype=torch.long)


def _validate_row(state, ops, row, metadata, index, begin, end):
    if not (row.query_begin == begin < row.query_end <= end):
        raise OscarReadinessError("deferred prompt rows do not match native request boundaries")
    cursor = 0
    for span in (*row.history, *row.writes):
        _bounds(state, span)
        if span.position != cursor:
            raise OscarReadinessError("deferred logical KV ranges are not contiguous")
        cursor += span.count
    if (sum(s.count for s in row.history) != row.context_len
            or cursor != row.context_len + row.query_end - begin
            or any((s.staging_slot is None) != row.immediate for s in row.writes)):
        raise OscarReadinessError("incomplete deferred history or prompt writes")
    spans = tuple(_consecutive(row.writes))
    slots = metadata.slot_mapping[begin:row.query_end]
    _check(ops, "deferred.prompt_slots", slots != _positions(spans, "canonical_slot", slots.device))
    # The worker descriptors originate on the host. Verify the native device
    # page table before using *any* independently addressed historical page.
    if row.history:
        table = metadata.block_tables[index]
        expected = []
        for span in row.history:
            logical, physical = divmod(span.position, _PAGE), divmod(span.canonical_slot, _PAGE)
            if logical[1] != physical[1]:
                raise OscarReadinessError("native virtual KV offsets disagree")
            for page in range((logical[1] + span.count + _PAGE - 1) // _PAGE):
                if logical[0] + page == len(expected):
                    expected.append(physical[0] + page)
                elif expected[logical[0] + page] != physical[0] + page:
                    raise OscarReadinessError("inconsistent native page for a split range")
        if len(expected) > len(table):
            raise OscarReadinessError("deferred history exceeds the native page table")
        entries = torch.tensor(expected, dtype=table.dtype, device=table.device)
        _check(ops, "deferred.prefix_pages", table[:len(expected)] != entries)


def _window_write(state, span, key, value):
    """Publish exact snapshots in logical order; newer ring rows win."""
    block = state.spec.block_size
    sink, ring = state.snapshots.sink_tokens, state.snapshots.ring_tokens
    offset = 0
    while offset < span.count:
        page, local = divmod(span.canonical_slot + offset, block)
        pos = span.position + offset
        length = min(span.count - offset, block - local)
        if pos < sink:
            index = pos
            length = min(length, sink - pos)
        else:
            # A store follows this request's complete attention read. Earlier
            # turns around the same physical ring have identical destinations
            # and can only leave the last turn's tags and values observable.
            if length > ring:
                offset += length - ring
                continue
            index = sink + local % ring
            length = min(length, ring - local % ring)
        dest = slice(index, index + length)
        source = slice(offset, offset + length)
        state.window_key[page, dest].copy_(key[source])
        state.window_value[page, dest].copy_(value[source])
        state.window_tags[page, dest].copy_(torch.arange(local, local + length,
                                                      device=key.device, dtype=torch.long))
        offset += length


def stage_rotated(state, row, key, value):
    """Publish prompt rows from the rotated, pre-clip current operands."""
    for span in _consecutive(row.writes):
        first = span.position - row.context_len
        k, v = key[first:first + span.count], value[first:first + span.count]
        dest = state.deferred_kv.narrow(0, span.staging_slot, span.count)
        dest[:, 0].copy_(k)
        dest[:, 1].copy_(v)
        _window_write(state, span, k, v)


def flush_deferred_spans(state, spans, provider):
    """Batch ready ranges in the already allocated current-step workspace."""
    kv = state.deferred_kv
    ops = provider.ops
    kclip = getattr(state, "key_clip_ratio", None)
    if kclip is None:
        kclip = float(provider.config.get("k_clip_ratio", .96))
    ws = state.workspace
    limit = min(len(ws.store_status), len(ws.key_input), len(ws.value_input))
    if not limit:
        raise OscarReadinessError("deferred flush requires a nonempty current workspace")
    packed = []
    rows = 0

    def submit():
        if all(a.staging_slot + a.count == b.staging_slot for a, b in zip(packed, packed[1:])):
            staging = kv.narrow(0, packed[0].staging_slot, rows)
            k, v = staging[:, 0], staging[:, 1]
        else:
            # Gathering the transposed [T,2,H,D] arena directly can cause a
            # full contiguous copy. Read the two contiguous banks separately
            # after all consumers of this layer's K/V inputs have finished.
            indices = _positions(packed, "staging_slot", kv.device)
            k, v = ws.key_input[:rows], ws.value_input[:rows]
            torch.index_select(kv[:, 0], 0, indices, out=k)
            torch.index_select(kv[:, 1], 0, indices, out=v)
        slots = _positions(packed, "canonical_slot", kv.device)
        positions = _positions(packed, "position", kv.device)
        status = state.workspace.store_status[:rows]
        from ..attention_options import writer_flags
        ops.pack_prefill_int2_out(k, v, k, v, slots, positions, state.raw, state.window_key,
            state.window_value, state.window_tags, status, state.spec.block_size, state.num_blocks,
            state.num_blocks * state.spec.conv_bytes, state.spec.ssm_bytes, state.snapshots.sink_tokens,
            state.snapshots.ring_tokens, kclip, float(provider.config.get("v_clip_ratio", .92)),
            writer_flags(provider.config), getattr(state, "attention_counters", None))
        empty = status[:0]
        run_status_guard(ops, "deferred.prompt_pack",
                         [("history_pack", status), ("", empty), ("", empty), ("", empty)])

    for span in _consecutive(spans):
        _bounds(state, span, require_bf16=True)
        offset = 0
        while offset < span.count:
            take = min(limit - rows, span.count - offset)
            packed.append(replace(span, position=span.position + offset,
                staging_slot=span.staging_slot + offset, canonical_slot=span.canonical_slot + offset,
                count=take))
            rows += take
            offset += take
            if rows == limit:
                submit()
                packed.clear()
                rows = 0
    if rows:
        submit()


def _bf16_table(spans):
    """Build a native 128-token page table only for fully staged sequences."""
    pages = []
    cursor = 0
    for span in spans:
        if span.staging_slot is None or span.position != cursor:
            return None
        consumed = 0
        while consumed < span.count:
            local = cursor % _PAGE
            page, stage_local = divmod(span.staging_slot + consumed, _PAGE)
            if stage_local != local:
                return None
            if local == 0:
                pages.append(page)
            elif not pages or pages[-1] != page:
                return None
            advance = min(_PAGE - local, span.count - consumed)
            cursor += advance
            consumed += advance
    return pages


def _unpack(records):
    # The release writer packs eight planes of 32 channels into 32 little-
    # endian uint16 words per side. Load along the last (contiguous) axis.
    meta = records[..., 128:].contiguous().view(torch.float32)
    sides = []
    for i in range(2):
        raw = records[..., i * 64:(i + 1) * 64].int() & 255
        words = raw[..., ::2] | (raw[..., 1::2] << 8)
        codes = torch.stack([(words >> shift) & 3 for shift in range(0, 16, 2)], -2).flatten(-2)
        sides.append(((codes.float() - meta[..., 2*i + 1:2*i + 2])
                      * meta[..., 2*i:2*i + 1]).bfloat16())
    return sides, (meta[..., ::2] <= 0).any() | ~torch.isfinite(meta).all()


def _history_tiles(state, row, *, exact=None):
    block = state.spec.block_size
    sink, recent, ring = state.snapshots.sink_tokens, state.snapshots.recent_tokens, state.snapshots.ring_tokens
    sink_end = min(sink, row.context_len)
    cut = max(sink_end, row.context_len + 1 - recent)
    for span in _consecutive(row.history):
        offset = 0
        while offset < span.count:
            pos = span.position + offset
            page, local = divmod(span.canonical_slot + offset, block)
            size = min(span.count - offset, block - local, _KV)
            precise = pos < sink_end or pos >= cut
            if pos < sink_end:
                size = min(size, sink_end - pos)
            elif pos < cut:
                size = min(size, cut - pos)
            if exact is not None and exact != precise:
                offset += size
                continue
            error = None
            if span.staging_slot is not None:
                pair = state.deferred_kv.narrow(0, span.staging_slot + offset, size)
                k, v = pair[:, 0], pair[:, 1]
            elif pos < sink_end or pos >= cut:
                if pos < sink_end:
                    start = pos
                    size = min(size, sink_end - pos)
                else:
                    start = sink + local % ring
                    size = min(size, ring - local % ring)
                part = slice(start, start + size)
                k, v = state.window_key[page, part], state.window_value[page, part]
                error = (state.window_tags[page, part] != torch.arange(
                    local, local + size, device=k.device, dtype=torch.long)).any()
            else:
                size = min(size, cut - pos)
                (k, v), error = _unpack(state.packed[page, local:local + size])
            yield pos, k, v, error
            offset += size


def _accumulate(query, kt, vt, maximum, denominator, acc, scale, visible=None):
    # post7 registers aten::bmm.dtype on PrivateUse1. Request the FP32
    # accumulator output directly from BF16 Cube operands, including for PV.
    score = torch.ops.aten.bmm.dtype(query.transpose(0, 1), kt.transpose(1, 2),
                                     torch.float32).transpose(0, 1)
    score.mul_(scale)
    if visible is not None:
        score.masked_fill_(~visible[:, None, :], -torch.inf)
    new_max = torch.maximum(maximum, score.amax(-1))
    safe_max = torch.where(torch.isneginf(new_max), 0., new_max)
    alpha = (maximum - safe_max).exp()
    probability = (score - safe_max.unsqueeze(-1)).exp()
    denominator.mul_(alpha).add_(probability.sum(-1))
    pv = torch.ops.aten.bmm.dtype(probability.bfloat16().transpose(0, 1), vt,
                                  torch.float32).transpose(0, 1)
    acc.mul_(alpha.unsqueeze(-1)).add_(pv)
    maximum.copy_(new_max)


def _mixed_output(state, row, q, k, v, ops, scale, output, valid_current=None):
    """Reuse released workspace for the FP32 online state; no Q×context matrix."""
    from .official_math import finalize_output, guard_final_output
    workspace = state.workspace
    count = len(q)
    limit = min(count, len(workspace.output))
    for base in range(0, count, limit):
        batch = min(limit, count - base)
        merged = workspace.output[:batch].zero_()
        merged_lse = workspace.lse[:batch].fill_(-torch.inf)
        # CV is inactive here. Borrow a contiguous prefix of its storage so
        # in-place FP32 updates need no strided gather/scatter per query tile.
        acc = workspace.partial.view(-1)[:merged.numel()].view_as(merged)
        maximum = workspace.final_lse[:batch]
        denom = workspace.partial_lse.view(-1)[:maximum.numel()].view_as(maximum)
        bad = torch.zeros((), dtype=torch.bool, device=q.device)

        def consume(offset, key, value, causal):
            # Every query tile uses the same GQA replication for this K/V
            # tile. Its lifetime ends before reading the next tile.
            repeat = q.shape[1] // key.shape[1]
            kt = key.transpose(0, 1).repeat_interleave(repeat, dim=0)
            vt = value.transpose(0, 1).repeat_interleave(repeat, dim=0)
            for lo in range(0, batch, _QUERY):
                length = min(_QUERY, batch - lo)
                if causal and offset >= base + lo + length:
                    continue
                qr = slice(base + lo, base + lo + length)
                indices = slice(lo, lo + length)
                mask = None
                if causal and offset + len(key) > base + lo + 1:
                    qpos = torch.arange(qr.start, qr.stop, device=q.device)
                    kpos = torch.arange(offset, offset + len(key), device=q.device)
                    mask = qpos[:, None] >= kpos
                if causal and valid_current is not None:
                    live = valid_current[offset:offset + len(key)].unsqueeze(0)
                    mask = live if mask is None else mask & live
                _accumulate(q[qr], kt, vt, maximum[indices], denom[indices], acc[indices], scale, mask)

        # Keep the same three precision domains as CV: far history, exact
        # sink/recent, and current. A staged row replaces only the operand
        # value. Merge normalized source outputs at FP32 precision.
        for source in range(3):
            acc.zero_()
            maximum.fill_(-torch.inf)
            denom.zero_()
            used = False
            if source < 2:
                for _, key, value, error in _history_tiles(state, row, exact=bool(source)):
                    if error is not None:
                        bad.logical_or_(error)
                    consume(0, key, value, False)
                    used = True
            else:
                for off in range(0, base + batch, _KV):
                    consume(off, k[off:off + _KV], v[off:off + _KV], True)
                used = True
            if used:
                for lo in range(0, batch, _QUERY):
                    ix = slice(lo, min(lo + _QUERY, batch))
                    total = denom[ix].clamp_min(1)
                    source_lse = maximum[ix] + total.log()
                    combined = torch.logaddexp(merged_lse[ix], source_lse)
                    safe = torch.where(torch.isneginf(combined), 0., combined)
                    merged[ix].mul_((merged_lse[ix] - safe).exp().unsqueeze(-1))
                    weight = (source_lse - safe).exp() / total
                    merged[ix].addcmul_(acc[ix], weight.unsqueeze(-1))
                    merged_lse[ix].copy_(combined)
        _check(ops, "deferred.history", bad)
        # finalize_output reuses the query-input arena; the input q aliases
        # that arena, so only finalize positions already consumed.
        finalize_output(ops, state, merged, merged_lse, output[base:base + batch])
        guard_final_output(ops, state, batch)


def _paged_output(state, q, pages, context, ops, scale, output):
    from .current_fia_v2 import _causal_mask
    from .official_math import finalize_rounded_output, guard_final_output

    arena = state.deferred_kv
    _, _, heads, dim = arena.shape
    # KV banks are separately contiguous. A view must never copy the arena.
    k = arena[:, 0].view(-1, _PAGE, heads * dim)
    v = arena[:, 1].view_as(k)
    if not (k.is_contiguous() and v.is_contiguous()):
        raise OscarReadinessError("paged BF16 FIA requires independent contiguous KV banks")
    table = torch.tensor([pages], device=q.device, dtype=torch.int32)
    count = len(q)
    result_buf = state.workspace.query_rot_bf16[:count]
    lse_buf = state.workspace.lse[:count].unsqueeze(-1)
    result, lse = torch.ops.npu.npu_fused_infer_attention_score_v2.out(q, k, v,
        atten_mask=_causal_mask(q.device), actual_seq_qlen=[count],
        actual_seq_kvlen=[context + count], block_table=table, block_size=_PAGE,
        input_layout="TND", num_query_heads=q.shape[1], num_key_value_heads=heads,
        softmax_scale=scale, sparse_mode=3, next_tokens=0, return_softmax_lse=True,
        out=[result_buf,lse_buf])
    if (result.shape != q.shape or tuple(lse.shape) != (count, q.shape[1], 1)
            or result.data_ptr() != result_buf.data_ptr() or lse.data_ptr() != lse_buf.data_ptr()):
        raise OscarReadinessError("paged BF16 FIA returned incompatible output/LSE")
    finalize_rounded_output(ops, state, result, lse, output, inverse=state.workspace.query_input[:count])
    guard_final_output(ops, state, count)


def _cold_output(impl, state, metadata, q, k, v, output):
    from .current_attention import native_current_partial
    from .current_fia_stats import record_current_fia
    from .current_fia_v2 import current_fia_layout, current_fia_v2_out
    from .official_math import finalize_output, finalize_rounded_output, guard_final_output

    count = len(q)
    lens = (count,)
    mode = impl.provider.config.get("current_fia_mode", "v1")
    layout = current_fia_layout(mode, lens)
    ops = impl.provider.ops
    ws = state.workspace
    if layout is None:
        y, lse = native_current_partial(q, k, v, lens, heads=impl.num_heads,
                                       kv_heads=impl.num_kv_heads, scale=impl.scale)
        finalize_output(ops, state, y, lse.squeeze(-1).float(), output, copy_elision=True)
    else:
        y, lse = current_fia_v2_out(q, k, v, lens, heads=impl.num_heads, kv_heads=impl.num_kv_heads,
            scale=impl.scale, layout=layout, output=ws.query_rot_bf16[:count],
            lse=ws.lse[:count].unsqueeze(-1),
            lse_scratch=ws.final_lse[:count].unsqueeze(-1) if layout == "BSND" else None)
        finalize_rounded_output(ops, state, y, lse, output, inverse=ws.query_input[:count])
    guard_final_output(ops, state, count)
    record_current_fia(mode=mode, stage="mtp" if metadata.is_draft else "main",
                       lengths=lens, api="v1" if layout is None else "v2")


def forward_deferred(impl, layer, state, query, key, value, cache, metadata, output):
    from .official_math import project_inputs, rotate_inputs, store_rotated

    rows = metadata.deferred_rows
    if metadata.capture_origin or metadata.dummy_origin or not rows:
        raise OscarReadinessError("deferred prefill requires a live eager step")
    starts = metadata.query_start_loc_cpu[:metadata.num_reqs + 1].tolist()
    if len(starts) != len(rows) + 1 or starts[0] != 0 or starts[-1] > len(query):
        raise OscarReadinessError("invalid deferred request boundaries")
    ops = impl.provider.ops
    tracker = state.deferred_tracking
    record_route = getattr(tracker, "record_route", None)
    _check(ops, "deferred.query_boundaries",
           metadata.query_start_loc[:len(starts)] != torch.tensor(starts, device=query.device))
    if starts[-1] < len(query):
        _check(ops, "deferred.padding", metadata.slot_mapping[starts[-1]:len(query)] >= 0)
        output[starts[-1]:].zero_()
    for index, row in enumerate(rows):
        if row is not None:
            _validate_row(state, ops, row, metadata, index, starts[index], starts[index + 1])
    for deferred, group in groupby(range(len(rows)), lambda i: rows[i] is not None):
        indices = list(group)
        if not deferred:
            first, last = indices[0], indices[-1] + 1
            part = slice(starts[first], starts[last])
            if part.start != part.stop:
                child = _child(metadata, first, last, starts, ordinary=True)
                impl.forward(layer, query[part], key[part], value[part], cache, child, output=output[part])
            continue
        for index in indices:
            row = rows[index]
            begin, end = starts[index:index + 2]
            part = slice(begin, end)
            child = _child(metadata, index, index + 1, starts)
            prompt = row.query_end - begin
            # The existing CV handles fully packed hit prefixes. Change only
            # its post-attention write destination. This keeps cached chunks
            # on the normal fused packed reader (and its status guards).
            if row.history and all(s.staging_slot is None for s in row.history) and prompt == end - begin:
                impl.forward(layer, query[part], key[part], value[part], cache,
                             child if row.immediate else replace(child, deferred_store=row),
                             output=output[part])
                if record_route is not None:
                    record_route(layer.layer_name, "packed", prompt)
                continue
            ws = state.workspace
            h, hk, dim = impl.num_heads, impl.num_kv_heads, impl.head_size
            ws.validate_current_only(end - begin, h, hk, dim)
            slots = metadata.slot_mapping[part].long()
            q, k, v = project_inputs(state, child, query[part], key[part], value[part],
                h, hk, dim, allow_strided=impl.provider.config.get("experimental_strided_projection", False))
            q, k, v = rotate_inputs(ops, state, q, k, v, slots, current_only=True)
            _check(ops, "deferred.rotation", ws.rotate_status[:end - begin] != 0)
            _check(ops, "deferred.current_kv", ~(torch.isfinite(k[:prompt]).all()
                                                & torch.isfinite(v[:prompt]).all()))
            # Staging slots are private until writes complete. Updating exact
            # ring snapshots must wait until the previous history is consumed.
            pages = _bf16_table((*row.history, *row.writes)) if row.history and prompt == end - begin else None
            if not row.history and prompt == end - begin:
                _cold_output(impl, state, child, q, k, v, output[part])
                route = "cold"
            elif pages is not None:
                stage_rotated(state, row, k, v)
                _paged_output(state, q, pages, row.context_len, ops, impl.scale, output[part])
                route = "paged_fia"
            else:
                valid = None
                if prompt < end - begin:
                    valid = slots >= 0
                    # Lost speculative positions may contain arbitrary inputs.
                    # Clear their operands before a masked PV can read them.
                    for operand in (q, k, v):
                        operand[prompt:].masked_fill_(~valid[prompt:, None, None], 0)
                _mixed_output(state, row, q, k, v, ops, impl.scale, output[part], valid)
                route = "mixed"
            if record_route is not None:
                record_route(layer.layer_name, route, prompt)
            if pages is None and not row.immediate:
                stage_rotated(state, row, k, v)
            # Borrowers have read-only leases for earlier BF16 pages. Their
            # own prompt and any speculative tail share the ordinary writer.
            # Producers use this writer only for the non-prompt tail.
            first_write = 0 if row.immediate else prompt
            if first_write < end - begin:
                positions = torch.arange(row.context_len + first_write, row.context_len + end - begin,
                                         device=k.device, dtype=torch.long)
                kr, vr = k[first_write:], v[first_write:]
                store_rotated(ops, state, kr, vr, slots[first_write:], positions,
                              impl.provider.config, rotated_kv=(kr, vr))
                status = ws.store_status[:len(positions)]
                _check(ops, "deferred.immediate_store", status != 0)
            if prompt < end - begin:
                output[begin + prompt:end].masked_fill_((slots[prompt:] < 0)[:, None].reshape(
                    (-1,) + (1,) * (output.ndim - 1)), 0)
    flush_deferred_spans(state, (span for row in rows if row for span in row.flush), impl.provider)
    tracker.written(layer.layer_name, rows)
    return output
