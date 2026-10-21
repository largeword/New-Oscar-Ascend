"""Opt-in, bounded eager accuracy snapshots; never an inference fallback.

Archive #34/#36/#111/#126/#145/#148/#157/#164: exclude warmup/compilation/
capture, preserve live buffers and frozen guards, distinguish codec agreement
from model quality. No timers, kernel changes, or full-history restoration.
Only the explicit diagnostic command enables synchronous device readback.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re

ENV = "OSCAR_ACCURACY_TRACE_DIR"
MAX_EVENTS = 64
MAX_BYTES = 64 * 1024 * 1024
SAMPLE_ROWS = 8
_writers = {}


def selected_layers(names):
    """First, middle and last main FULL layer, plus the separate draft layer."""
    main = []
    draft = []
    for name in names:
        match = re.search(r"(?:^|\.)layers\.(\d+)\.self_attn\.attn$", name)
        if not match:
            continue
        if "mtp" in name:
            draft.append(name)
        else:
            main.append((int(match[1]), name))
    main.sort()
    chosen = {main[i][1] for i in (0, len(main)//2, len(main)-1)} if main else set()
    return chosen | set(draft)


def context_bucket(length):
    for bound in (4096, 16384, 32768, 65536):
        if length <= bound:
            return f"le_{bound}"
    return "gt_65536"


class TraceWriter:
    def __init__(self, root, device):
        label = re.sub(r"[^a-zA-Z0-9_-]", "_", str(device))
        self.directory = Path(root) / f"worker-{label}-{os.getpid()}"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.seen = set()
        self.events = 0
        self.bytes = 0
        self.limited = False
        self.note({"event": "trace_started", "device": str(device),
                   "max_events": MAX_EVENTS, "max_tensor_bytes": MAX_BYTES,
                   "sample_rows": SAMPLE_ROWS,
                   "scope": "selected real eager forwards, post-store snapshots",
                   "graph_replay": "not_observed", "synchronous_readback": True,
                   "performance_evidence": False})

    def note(self, record):
        with (self.directory / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")

    def accepts(self, key):
        if key in self.seen:
            return False
        if self.events >= MAX_EVENTS or self.bytes >= MAX_BYTES:
            if not self.limited:
                self.note({"event": "trace_limit", "events": self.events,
                           "tensor_bytes": self.bytes})
                self.limited = True
            return False
        return True

    def save(self, key, record, tensors):
        import torch
        size = sum(t.numel() * t.element_size() for t in tensors.values())
        if self.bytes + size > MAX_BYTES:
            self.note({"event": "trace_limit", "reason": "next_snapshot_exceeds_byte_budget",
                       "events": self.events, "tensor_bytes": self.bytes})
            self.limited = True
            self.bytes = MAX_BYTES
            return
        path = self.directory / f"sample-{self.events:03d}.pt"
        # Every tensor is already a private CPU copy. No live workspace alias
        # may survive this call or be serialized asynchronously after reuse.
        if any(t.device.type != "cpu" for t in tensors.values()):
            raise ValueError("accuracy snapshots must contain private CPU tensors")
        temporary = path.with_suffix(".pt.tmp")
        torch.save({"schema_version": 1, "metadata": record, "tensors": tensors}, temporary)
        temporary.replace(path)
        self.seen.add(key)
        self.events += 1
        self.bytes += size
        self.note({"event": "snapshot", "file": path.name, "tensor_bytes": size, **record})
        # Full per-event data goes to disk, not the terminal.
        if self.events == 1:
            print(f"[oscar] ACCURACY_TRACE first_snapshot={path} graph_replay=not_observed "
                  "synchronous_readback=true performance_evidence=false", flush=True)


def _private_cpu(value):
    return value.detach().to(device="cpu", copy=True).contiguous()


def snapshot(provider, state, layer, metadata, query, key, value, output,
             slots, positions, *, route, mode=None, source_splits=1,
             partial=None, partial_lse=None, query_rotated=None, active_rows=None,
             token_offset=0, attention_scale=None, testing=False):
    """Read at most eight new-token rows and one query's source partials.

    Called only after the existing device status guard. Actual packed bytes
    are gathered by physical slot; the full raw allocation is never copied.
    The caller supplies original Q for the fresh-suffix path, because that
    path reuses query_input for its attention output before reaching here.
    """
    import torch
    # These guards precede filesystem operations, device reads and sampling.
    if torch.compiler.is_compiling():
        return
    if metadata.capture_origin or metadata.dummy_origin:
        return
    root = os.environ.get(ENV)
    if not root or state.cache_format != "striped_fp32_v2":
        return
    npu = getattr(torch, "npu", None)
    if query.device.type == "npu":
        capturing = getattr(npu, "is_current_stream_capturing", None)
        # Unknown stream state is not permission to read a captured tensor.
        if capturing is None or capturing():
            return
    elif not (testing and query.device.type == "cpu"):
        raise ValueError("accuracy snapshots require NPU, or explicit CPU unit fixtures")
    if not (Path(root) / "ARMED").is_file():
        return
    if layer not in selected_layers(provider.layers):
        return
    token_count = key.shape[0]
    active = min(token_count, metadata.num_actual_tokens) if active_rows is None else active_rows
    if not 0 < active <= token_count:
        raise ValueError("accuracy trace active rows differ from the forward")
    identity = (root, os.getpid(), str(query.device))
    writer = _writers.get(identity)
    if writer is None:
        writer = _writers[identity] = TraceWriter(root, query.device)
    attn_state = getattr(metadata.attn_state, "name", None)
    bucket = context_bucket(metadata.max_seq_len)
    trace_key = (layer, route, metadata.draft_index, bucket, attn_state,
                 getattr(metadata, "mixed_split_segment", None), source_splits)
    if not writer.accepts(trace_key):
        return
    rows = sorted({i * (active-1) // max(1, min(SAMPLE_ROWS, active)-1)
                   for i in range(min(SAMPLE_ROWS, active))})
    indices = torch.tensor(rows, dtype=torch.int64, device=query.device)
    saved_slots = _private_cpu(slots.index_select(0, indices))
    saved_positions = _private_cpu(positions.index_select(0, indices))
    live = (saved_slots >= 0) & (saved_positions >= 0)
    if not bool(live.any()):
        return
    if bool((saved_slots[live] >= state.num_blocks * state.spec.block_size).any()):
        raise ValueError("accuracy trace received an out-of-range physical slot after guard")
    indices = indices.index_select(0, torch.nonzero(live).flatten().to(indices.device))
    saved_slots, saved_positions = saved_slots[live], saved_positions[live]
    heads, kv_heads, dim = (state.workspace.geometry.query_heads,
                            state.spec.num_kv_heads, state.spec.head_size)
    def sample(tensor, width):
        # Only split the existing projection dimensions; never silently copy
        # an entire long prompt to satisfy a reshape before selecting 8 rows.
        return _private_cpu(tensor.view(token_count, width, dim).index_select(0, indices))
    tensors = {"row_indices": _private_cpu(indices), "slots": saved_slots,
               "positions": saved_positions, "q": sample(query, heads),
               "k": sample(key, kv_heads), "v": sample(value, kv_heads),
               "output": sample(output, heads),
               "k_rotated": sample(state.workspace.key_rot_bf16[:token_count], kv_heads),
               "v_rotated": sample(state.workspace.value_rot_bf16[:token_count], kv_heads),
               "rk": _private_cpu(state.rotation_k_bf16),
               "rv": _private_cpu(state.rotation_v_bf16)}
    starts = _private_cpu(metadata.query_start_loc[:metadata.num_reqs+1])
    tensors["query_starts"] = starts
    tensors["seq_lens"] = _private_cpu(metadata.seq_lens[:metadata.num_reqs])
    tensors["request_indices"] = torch.bucketize(
        tensors["row_indices"] + token_offset, starts[1:], right=True)
    if query_rotated is not None:
        tensors["q_rotated"] = sample(query_rotated, heads)
    # spec.ssm_bytes is the physical FULL page stride, after the GDN prefix.
    slot_bytes = dim//2 + 16
    starts = (state.num_blocks * state.spec.conv_bytes +
              saved_slots // state.spec.block_size * state.spec.ssm_bytes +
              saved_slots % state.spec.block_size * kv_heads * slot_bytes)
    offsets = (starts[:, None] + torch.arange(kv_heads * slot_bytes, device="cpu")[None, :]).flatten()
    if bool((offsets < 0).any()) or bool((offsets >= state.raw.numel()).any()):
        raise ValueError("accuracy trace physical layout exceeds raw storage")
    tensors["packed"] = _private_cpu(state.raw.reshape(-1).index_select(
        0, offsets.to(device=state.raw.device))).reshape(-1, kv_heads, slot_bytes)
    if partial is not None and partial_lse is not None:
        # One live query, all local heads/sources/splits. This is a bounded
        # output snapshot, not a restoration of historical K/V.
        last = int(tensors["row_indices"][-1])
        tensors["partial"] = _private_cpu(partial[last:last+1])
        tensors["partial_lse"] = _private_cpu(partial_lse[last:last+1])
    record = {"layer": layer, "route": route, "attn_state": attn_state,
              "dequant_mode": mode, "source_splits": source_splits,
              "attention_scale": float(attention_scale if attention_scale is not None else dim**-.5),
              "mixed_segment": getattr(metadata, "mixed_split_segment", None),
              "is_draft": metadata.is_draft, "draft_index": metadata.draft_index,
              "max_seq_len": metadata.max_seq_len, "max_query_len": metadata.max_query_len,
              "context_bucket": bucket, "active_rows": active, "input_rows": token_count,
              "requests": metadata.num_reqs, "sample_rows": int(live.sum()),
              "k_clip_ratio": float(provider.config.get("k_clip_ratio", .96)),
              "v_clip_ratio": float(provider.config.get("v_clip_ratio", .92)),
              "cache_format": state.cache_format,
              "model": provider.config.get("model"),
              "quantization": provider.config.get("quantization"),
              "scope": "sampled_new_rows_and_one_query_partials_not_full_attention",
              "graph_replay": "not_observed", "performance_evidence": False}
    writer.save(trace_key, record, tensors)
