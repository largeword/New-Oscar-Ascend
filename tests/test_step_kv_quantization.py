"""Exercise immediate fallback publication across two chunks using CPU doubles for NPU ops."""
from dataclasses import replace
from types import SimpleNamespace

import torch

from oscar_ascend.integration import current_only_dispatch
from oscar_ascend.integration.current_only_plan import plan_current_suffix
from test_official_runtime import Ops, state, workspace
from test_prepare_reuse import _fixture
from tools.aligned_reference import pack_kv
from tools.serving_variants import variant_config


def test_immediate_publishes_each_prefill_chunk_after_attention(monkeypatch):
    chunk, dim = 4, 256
    f = _fixture(monkeypatch, False, context=0, dim=dim, tokens=chunk)
    candidate = variant_config({}, "candidate", prefill_kv_quant="immediate")
    f.impl.provider.config = candidate
    w = f.workspace
    vars(w).update(vars(workspace(n=chunk)))
    w.geometry = replace(w.geometry, history_cluster_size=16)
    s = f.states["full0"]
    rotations = state(w)
    s.cache_format = rotations.cache_format
    s.rotation_k_bf16, s.rotation_v_bf16 = rotations.rotation_k_bf16, rotations.rotation_v_bf16
    items = chunk * 2
    s.packed = torch.zeros(items, 1, dim // 2 + 16, dtype=torch.uint8)
    s.raw = s.packed.view(-1)
    # Both chunks fit in the exact sink. Each position has its own snapshot.
    s.window_key = torch.zeros(1, items, 1, dim, dtype=torch.bfloat16)
    s.window_value = torch.zeros_like(s.window_key)
    s.window_tags = torch.full((1, items), -1, dtype=torch.int64)
    data = torch.arange(items * dim).reshape(items, 1, dim)
    key, value = (data % 37).bfloat16(), (data % 59 - 27).bfloat16()
    rotated_k, rotated_v = key @ s.rotation_k_bf16, value @ s.rotation_v_bf16
    packed = pack_kv(rotated_k, rotated_v)
    events = []
    writes = []

    def check_published(count):
        assert torch.equal(s.packed[:count], packed[:count])
        assert torch.count_nonzero(s.packed[count:]) == 0
        assert torch.equal(s.window_key[0, :count], rotated_k[:count])
        assert torch.equal(s.window_value[0, :count], rotated_v[:count])
        assert s.window_tags[0].tolist() == list(range(count)) + [-1] * (items - count)

    def current_fia(q, k, v, lengths, *, output, lse, **kwargs):
        check_published(0)
        assert torch.equal(k, rotated_k[:chunk]) and torch.equal(v, rotated_v[:chunk])
        events.append("current")
        return output.zero_(), lse.zero_()

    def history_cv(*args):
        assert args[5] is s.raw and args[7] is s.window_key
        check_published(chunk)
        assert torch.equal(args[2], rotated_k[chunk:]) and torch.equal(args[3], rotated_v[chunk:])
        events.append("history+current")
        ops.attention_cv_out(*args)

    def write(rk, rv, exact_k, exact_v, slots, positions, raw, wk, wv, tags, status,
              block_size, blocks, conv_bytes, ssm_bytes, sink, ring, k_clip, v_clip, *flags):
        writes.append(positions.tolist())
        assert torch.equal(slots, positions)
        assert raw is s.raw and wk is s.window_key and wv is s.window_value
        assert len(rk) == len(positions) and torch.all(positions < sink)
        # Device writer double uses the independent codec and its separate exact inputs.
        raw.view_as(s.packed)[slots] = pack_kv(rk, rv, k_clip, v_clip)
        wk[0, slots], wv[0, slots], tags[0, slots] = exact_k, exact_v, positions
        status.zero_()
        events.append("store")

    ops = f.impl.provider.ops
    ops.copy_validate_bf16_query_out = Ops().copy_validate_bf16_query_out
    ops.copy_validate_current_out = Ops().copy_validate_current_out
    ops.merge_lse_bf16_out = ops.merge_lse_out
    ops.attention_cv_official_decode_out = history_cv
    ops.store_aligned_int2_runs_out = write

    def prepare(starts, lengths, slots, tasks, positions, *args):
        tasks.zero_()
        positions.copy_(torch.arange(len(slots)) + lengths[0] - len(slots))

    ops.prepare_official_attention_tasks_out = prepare
    monkeypatch.setattr(current_only_dispatch, "current_fia_v2_out", current_fia)
    monkeypatch.setattr(current_only_dispatch, "guard_current_slots",
                        lambda ops, status, slots, active: status[:active].zero_())
    for start in (0, chunk):
        end = start + chunk
        meta = replace(f.metadata, seq_lens=torch.tensor([end], dtype=torch.int32),
                       max_seq_len=end, slot_mapping=torch.arange(start, end),
                       query_start_loc_cpu=f.metadata.query_start_loc,
                       current_only_plan=plan_current_suffix((0, chunk), (end,),
                                                            actual_tokens=chunk, padded_tokens=chunk))
        q = torch.zeros_like(w.query_input)
        f.impl.forward(SimpleNamespace(layer_name="full0"), q, key[start:end], value[start:end],
                       s.packed, meta, torch.empty_like(q))
        check_published(end)
    assert events == ["current", "store", "history+current", "store"]
    assert writes == [list(range(chunk)), list(range(chunk, items))]
