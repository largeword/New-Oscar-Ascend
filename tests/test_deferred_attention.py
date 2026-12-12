from types import SimpleNamespace as NS

import pytest
import torch

from oscar_ascend.integration import deferred_attention as attention
from oscar_ascend.integration.deferred_worker import DeferredRow as Row, DeferredSpan as Span
from oscar_ascend.integration.metadata import OscarMetadata
from tools.aligned_reference import pack_kv, unpack_kv


class Ops:
    def __init__(self):
        self.packed_slots = []

    def status_guard(self, *status):
        assert all(not item.any() for item in status)

    def pack_prefill_int2_out(self, k, v, rk, rv, slots, positions, raw, wk, wv, tags,
                              status, block_size, blocks, offset, stride, sink, ring,
                              kclip, vclip, flags, counters):
        assert offset == 0 and stride == block_size * 144
        raw.view(-1, 1, 144)[slots] = pack_kv(k, v, kclip, vclip)
        self.packed_slots.extend(slots.tolist())
        status.zero_()

    def copy_validate_bf16_query_out(self, q, slots, out, status, cores):
        out.copy_(q)
        status.zero_()

    def copy_validate_current_out(self, value, lse, out, out_lse, status):
        out.copy_(value)
        out_lse.copy_(lse.squeeze(-1))
        status.zero_()


def setup(n=512):
    d, h, hk, blocks, block = 256, 2, 1, 8, 128
    bf = torch.bfloat16
    def tensor(rows, heads, dtype=bf):
        return torch.empty(rows, heads, d, dtype=dtype)
    ws = NS(geometry=NS(kv_heads=hk, cube_cores=2), validate_current_only=lambda *a: None,
            query_input=tensor(n,h), key_input=tensor(n,hk), value_input=tensor(n,hk),
            projection=lambda x, dst, count, heads, dim, **kw: x.reshape(count,heads,dim),
            key_rot_bf16=tensor(n,hk), value_rot_bf16=tensor(n,hk), query_rot_bf16=tensor(n,h),
            rotate_status=torch.zeros(n,h,dtype=torch.int), store_status=torch.zeros(n,hk,dtype=torch.int),
            final_lse=torch.zeros(n,h), lse=torch.zeros(n,h), final_status=torch.zeros(n,h,dtype=torch.int),
            output=tensor(n,h,torch.float32),
            partial=torch.empty(n,h,3,d,dtype=torch.float32), partial_lse=torch.empty(n,h,3))
    raw = torch.zeros(blocks * block * 144, dtype=torch.uint8)
    called = []
    s = NS(workspace=ws, spec=NS(conv_bytes=0, block_size=block, ssm_bytes=block*144),
           num_blocks=blocks, raw=raw, packed=raw.view(blocks, block, hk, 144),
           deferred_kv=torch.zeros(2,blocks*block,hk,d,dtype=bf).transpose(0,1),
           window_key=torch.zeros(blocks, 7, hk, d, dtype=bf),
           window_value=torch.zeros(blocks, 7, hk, d, dtype=bf),
           window_tags=torch.full((blocks,7),-1,dtype=torch.long),
           snapshots=NS(sink_tokens=2,recent_tokens=4,ring_tokens=5),
           rotation_k_bf16=torch.eye(d, dtype=bf).unsqueeze(0),
           rotation_v_bf16=torch.eye(d, dtype=bf).unsqueeze(0),
           deferred_tracking=NS(written=lambda name, rows: called.append((name,rows))))
    return s, NS(ops=Ops(), config={}), called


@pytest.mark.parametrize("signed", [False,True])
def test_striped_records_and_metadata(signed):
    torch.manual_seed(43)
    k, v = [torch.randn(37, 1, 256).bfloat16() for _ in range(2)]
    p = pack_kv(k, v)
    assert (p[..., :128] > 127).any()
    got, bad = attention._unpack(p.view(torch.int8) if signed else p)
    assert not bad
    expected = unpack_kv(p,256,0)
    assert all(torch.equal(a.float(), b.float()) for a, b in zip(got, expected))
    p[...,128:132].zero_()
    assert attention._unpack(p)[1]


def test_exact_snapshots_and_bulk_history_pack_preserve_preclip_bytes():
    s, provider, _ = setup(n=7)
    k, v = [torch.randn(268,1,256).bfloat16() for _ in range(2)]
    spans = (Span(0,128,384,0), Span(128,128,512,128), Span(256,12,0,256))
    row = Row("a", 0, 0, 268, (), spans, spans)
    attention.stage_rotated(s, row, k, v)
    assert s.raw.count_nonzero() == 0
    for span in spans:
        for i in range(span.count):
            pos = span.position + i
            page,local = divmod(span.canonical_slot + i,128)
            j = pos if pos < 2 else 2 + local%5
            if pos >= 2 and i + 5 < span.count:
                continue
            assert s.window_tags[page,j] == local
            assert torch.equal(s.window_key[page,j],k[pos])
            assert torch.equal(s.window_value[page,j],v[pos])
    exact = [x.clone() for x in (s.window_tags, s.window_key, s.window_value)]
    attention.flush_deferred_spans(s, spans, provider)
    expected = pack_kv(k,v)
    assert torch.equal(s.raw.view(-1,1,144)[provider.ops.packed_slots],expected)
    assert all(torch.equal(x,y) for x,y in zip(exact,(s.window_tags,s.window_key,s.window_value)))


def test_mixed_history_uses_raw_compressed_and_tagged_rows(monkeypatch):
    # CPU does not register the dtype overload. Preserve its exact precision
    # points in the host oracle and check both device operands on every call.
    def bf16_bmm(left, right, out_dtype):
        assert left.dtype == right.dtype == torch.bfloat16
        assert out_dtype == torch.float32
        return torch.bmm(left.float(), right.float())
    monkeypatch.setattr(torch.ops.aten.bmm, "dtype", bf16_bmm)
    torch.manual_seed(64)
    s, provider, _ = setup()
    k,v = [torch.randn(16,1,256).bfloat16() for _ in range(2)]
    hist = (Span(0,7,0,None), Span(7,5,7,135), Span(12,4,12,None))
    s.packed[0,:16] = pack_kv(k,v)
    for span in hist:
        part = slice(span.position,span.position+span.count)
        attention._window_write(s, span, k[part], v[part])
        if span.staging_slot is not None:
            s.deferred_kv[135:140,0].copy_(k[part])
            s.deferred_kv[135:140,1].copy_(v[part])
    row = Row('a',16,0,6,hist,(),())
    tiles = list(attention._history_tiles(s,row))
    got_k,got_v = (torch.cat([t[i] for t in tiles]) for i in (1,2))
    decoded = unpack_kv(s.packed[0,:16],256,0)
    for got,raw,deq in zip((got_k,got_v),(k,v),decoded):
        expected=raw.clone()
        for span in (slice(2,7),slice(12,13)):
            expected[span]=deq[span].bfloat16()
        assert torch.equal(got,expected)
    assert not any(t[3] is not None and t[3] for t in tiles)
    s.window_tags[0,0]=-1
    assert any(t[3] is not None and t[3] for t in attention._history_tiles(s,row))
    s.window_tags[0,0]=0
    q,kc,vc = (torch.randn(6,h,256).bfloat16() for h in (2,1,1))
    out=torch.empty_like(q)
    attention._mixed_output(s,row,q,kc,vc,provider.ops,256**-.5,out)
    key=torch.cat((got_k,kc)).expand(-1,2,-1).float()
    value=torch.cat((got_v,vc)).expand(-1,2,-1).float()
    scores=torch.einsum("qhd,khd->qhk",q.float(),key)*256**-.5
    causal=torch.arange(len(key))[None,:] <= torch.arange(16,22)[:,None]
    scores.masked_fill_(~causal[:,None],-torch.inf)
    expected=torch.einsum("qhk,khd->qhd",scores.softmax(-1),value)
    assert torch.allclose(out.float(),expected,atol=.012,rtol=.012)


def test_two_finishers_one_unfinished_and_decode_do_not_double_write(monkeypatch):
    s, provider, written = setup()
    spans = tuple(Span(0,2,128*i,128*(i+2)) for i in range(3))
    rows = tuple(Row(name,0,2*i,2*i+2,(),(span,),() if i==1 else (span,))
                 for i,(name,span) in enumerate(zip("ABC",spans))) + (None,)
    starts = torch.tensor([0,2,4,6,7],dtype=torch.int32)
    slots = torch.tensor([0,1,128,129,256,257,444])
    m = OscarMetadata(starts, torch.tensor([2,2,2,1]), torch.zeros(4,4,dtype=torch.int),
         slots,4,7,2,2,query_start_loc_cpu=starts,deferred_rows=rows)
    q,k,v=(torch.randn(7,h,256).bfloat16() for h in (2,1,1))
    called = []
    def decode(layer, query, key, value, cache, metadata, *,output):
        assert metadata.deferred_rows is None
        called.extend(metadata.slot_mapping.tolist())
        output.copy_(query)
    impl=NS(provider=provider,scale=.0625,num_heads=2,num_kv_heads=1,head_size=256,forward=decode)
    monkeypatch.setattr(attention, "_cold_output", lambda impl,state,m,q,k,v,out: out.copy_(q))
    attention.forward_deferred(impl,NS(layer_name="target"),s,q,k,v,s.packed,m,torch.empty_like(q))
    assert called == [444]
    assert written == [("target",rows)]
    assert provider.ops.packed_slots == [0,1,256,257]
    assert s.packed[1].count_nonzero() == 0
    assert torch.equal(s.deferred_kv[384:386,0],k[2:4])


def test_noncontiguous_staged_pages_present_same_kv_storage_to_fia(monkeypatch):
    from oscar_ascend.integration import current_fia_v2
    s, provider, _ = setup()
    spans = [Span(0,128,384,256), Span(128,2,512,0), Span(130,5,514,2)]
    pages = attention._bf16_table(spans)
    assert pages == [2,0]
    assert attention._bf16_table([Span(0,128,384,None)]) is None
    assert attention._bf16_table([Span(0,32,0,0),Span(32,8,32,160)]) is None
    q = s.workspace.query_input[:5].normal_()
    def fake(q, k, v, **kw):
        assert k.is_contiguous() and v.is_contiguous()
        assert k.data_ptr() == s.deferred_kv[:,0].data_ptr()
        assert v.data_ptr() == s.deferred_kv[:,1].data_ptr()
        assert kw["block_table"].tolist() == [[2,0]]
        assert kw["actual_seq_qlen"] == [5] and kw["actual_seq_kvlen"] == [135]
        y, lse = kw["out"]
        y.copy_(q)
        lse.fill_(1.)
        return y, lse
    monkeypatch.setattr(torch.ops.npu, "npu_fused_infer_attention_score_v2", NS(out=fake), raising=False)
    monkeypatch.setattr(current_fia_v2, "_causal_mask", lambda device: None)
    expected = q.clone()
    result = torch.empty_like(q)
    attention._paged_output(s, q, pages, 130, provider.ops, .0625, result)
    assert torch.equal(result, expected)


def test_cold_then_paged_prefill_commits_after_attention_and_counts_routes(monkeypatch):
    from oscar_ascend.integration import current_fia_v2

    s, provider, written = setup()
    routes = []
    s.deferred_tracking.record_route = lambda *args: routes.append(args)
    impl = NS(provider=provider, scale=.0625, num_heads=2, num_kv_heads=1, head_size=256)
    q, k, v = (torch.randn(133, h, 256).bfloat16() for h in (2, 1, 1))
    prefix, tail = Span(0, 128, 384, 256), Span(128, 5, 0, 0)
    first = Row("a", 0, 0, 128, (), (prefix,), ())
    last = Row("a", 128, 0, 5, (prefix,), (tail,), (prefix, tail))

    def paged(query, keys, values, **kw):
        assert kw["block_table"].tolist() == [[2, 0]]
        assert kw["actual_seq_qlen"] == [5] and kw["actual_seq_kvlen"] == [133]
        for bank, original in ((keys, k), (values, v)):
            assert torch.equal(bank[2], original[:128, 0])
            assert torch.equal(bank[0, :5], original[128:, 0])
        assert s.raw.count_nonzero() == 0
        y, lse = kw["out"]
        return y.copy_(query), lse.zero_()

    monkeypatch.setattr(attention, "_cold_output", lambda impl, state, m, q, k, v, out: out.copy_(q))
    monkeypatch.setattr(torch.ops.npu, "npu_fused_infer_attention_score_v2", NS(out=paged), raising=False)
    monkeypatch.setattr(current_fia_v2, "_causal_mask", lambda device: None)
    for row, span in ((first, prefix), (last, tail)):
        if row is last:
            assert not provider.ops.packed_slots
        starts = torch.tensor([0, span.count], dtype=torch.int32)
        end = span.position + span.count
        m = OscarMetadata(starts, torch.tensor([end]), torch.tensor([[3, 0]], dtype=torch.int),
                          torch.arange(span.count) + span.canonical_slot, 1, span.count,
                          span.count, end, query_start_loc_cpu=starts, deferred_rows=(row,))
        ix = slice(span.position, end)
        y = attention.forward_deferred(impl, NS(layer_name="target"), s, q[ix], k[ix], v[ix],
                                       s.packed, m, torch.empty_like(q[ix]))
        assert torch.equal(y, q[ix])
    assert written == [("target", (first,)), ("target", (last,))]
    assert routes == [("target", "cold", 128), ("target", "paged_fia", 5)]
    assert provider.ops.packed_slots == list(range(384, 512)) + list(range(5))
    assert torch.equal(s.raw.view(-1, 1, 144)[provider.ops.packed_slots], pack_kv(k, v))


def test_packed_prefix_uses_original_cv_and_stages_only_the_suffix():
    s, provider, _ = setup()
    routes = []
    s.deferred_tracking.record_route = lambda *args: routes.append(args)
    prefix, tail = Span(0, 128, 384, None), Span(128, 5, 0, 256)
    row = Row("a", 128, 0, 5, (prefix,), (tail,), (tail,))
    starts = torch.tensor([0, 5], dtype=torch.int32)
    m = OscarMetadata(starts, torch.tensor([133]), torch.tensor([[3, 0]], dtype=torch.int),
                      torch.arange(5), 1, 5, 5, 133, query_start_loc_cpu=starts, deferred_rows=(row,))
    q, k, v = (torch.randn(5, h, 256).bfloat16() for h in (2, 1, 1))

    def packed(layer, query, key, value, cache, metadata, *, output):
        assert metadata.deferred_rows is None and metadata.deferred_store == row
        attention.stage_rotated(s, metadata.deferred_store, key, value)
        output.copy_(query)

    impl = NS(provider=provider, forward=packed)
    y = attention.forward_deferred(impl, NS(layer_name="target"), s, q, k, v, s.packed, m,
                                   torch.empty_like(q))
    assert torch.equal(y, q)
    assert routes == [("target", "packed", 5)]
    assert provider.ops.packed_slots == list(range(5))
    assert torch.equal(s.packed[0, :5], pack_kv(k, v))


@pytest.mark.parametrize("flush", [False, True])
def test_immediate_borrower_packs_only_fresh_rows_and_flushes_shared_history(monkeypatch, flush):
    from oscar_ascend.integration.official_math import CACHE_FORMAT

    # The borrower's causal suffix follows one producer page plus some
    # previously packed private rows. The last speculative slot is rejected.
    monkeypatch.setattr(torch.ops.aten.bmm, "dtype", lambda x, y, dtype: torch.bmm(x.float(), y.float()))
    torch.manual_seed(121)
    s, provider, written = setup()
    routes = []
    s.deferred_tracking.record_route = lambda *args: routes.append(args)
    s.cache_format = CACHE_FORMAT
    provider.config["experimental_skip_negative_slots"] = True
    prefix = Span(0, 128, 256, 512)
    private = Span(128, 6, 0, None)
    hk, hv = (torch.randn(134, 1, 256).bfloat16() for _ in range(2))
    s.deferred_kv[512:640, 0] = hk[:128]
    s.deferred_kv[512:640, 1] = hv[:128]
    frozen = s.deferred_kv.clone()
    s.packed[0, :6] = pack_kv(hk[128:], hv[128:])
    attention._window_write(s, private, hk[128:], hv[128:])
    row = Row("consumer", 134, 0, 3, (prefix, private), (Span(134, 3, 6, None),),
              (prefix,) if flush else (), immediate=True)
    starts = torch.tensor([0, 5], dtype=torch.int32)
    m = OscarMetadata(starts, torch.tensor([139]), torch.tensor([[2, 0]], dtype=torch.int),
                      torch.tensor([6, 7, 8, 9, -1]), 1, 5, 5, 139, query_start_loc_cpu=starts,
                      deferred_rows=(row,))
    q, k, v = (torch.randn(5, h, 256).bfloat16() for h in (2, 1, 1))
    q[-1].fill_(float("nan"))
    k[-1].fill_(float("nan"))
    v[-1].fill_(float("nan"))
    calls = []

    def writer(rk, rv, exact_k, exact_v, slots, positions, raw, wk, wv, tags, status,
               block, blocks, offset, stride, sink, ring, kclip, vclip, flags, counters):
        assert slots.tolist() == [6, 7, 8, 9, -1]
        assert positions.tolist() == [134, 135, 136, 137, 138]
        assert rk.data_ptr() == exact_k.data_ptr() and rv.data_ptr() == exact_v.data_ptr()
        assert torch.equal(rk[:4], k[:4]) and torch.equal(rv[:4], v[:4])
        assert flags == 1
        raw.view(-1, 1, 144)[slots[:4]] = pack_kv(rk[:4], rv[:4], kclip, vclip)
        status.zero_()
        calls.append(slots.tolist())

    provider.ops.store_aligned_int2_runs_out = writer
    impl = NS(provider=provider, scale=.0625, num_heads=2, num_kv_heads=1, head_size=256)
    actual = attention.forward_deferred(impl, NS(layer_name="target"), s, q, k, v, s.packed, m,
                                        torch.empty_like(q))
    assert written == [("target", (row,))]
    assert routes == [("target", "mixed", 3)]
    assert calls == [[6, 7, 8, 9, -1]]
    assert torch.equal(s.deferred_kv, frozen)
    assert provider.ops.packed_slots == (list(range(256, 384)) if flush else [])
    if flush:
        assert torch.equal(s.packed[2], pack_kv(hk[:128], hv[:128]))
    else:
        assert s.packed[2].count_nonzero() == 0
    assert torch.equal(s.packed[0, 6:10], pack_kv(k[:4], v[:4]))
    assert s.packed[0, 10:].count_nonzero() == 0 and actual[-1].count_nonzero() == 0
    # Independent oracle: untouched BF16 producer, three private packed rows,
    # three exact window rows and four valid current rows.
    decoded = unpack_kv(s.packed[0, :3], 256, 0)
    for dest, data in zip((hk, hv), decoded):
        dest[128:131] = data.bfloat16()
    keys = torch.cat((hk, k[:4])).expand(-1, 2, -1).float()
    values = torch.cat((hv, v[:4])).expand(-1, 2, -1).float()
    scores = torch.einsum("qhd,khd->qhk", q[:4].float(), keys) * impl.scale
    scores.masked_fill_(torch.arange(138)[None, None] > torch.arange(134, 138)[:, None, None], -torch.inf)
    expected = torch.einsum("qhk,khd->qhd", scores.softmax(-1), values)
    assert torch.allclose(actual[:4].float(), expected, atol=.012, rtol=.012)


@pytest.mark.parametrize("contiguous", [False, True])
def test_fragmented_flush_uses_existing_input_buffers(monkeypatch, contiguous):
    s, provider, _ = setup(n=256)
    s.deferred_kv.normal_()
    second = 128 if contiguous else 384
    spans = [Span(0, 128, 640, 0), Span(128, 128, 0, second)]
    gathers = []
    original = torch.index_select

    def gather(bank, axis, indices, *, out):
        assert bank.is_contiguous() and axis == 0
        gathers.append(out.data_ptr())
        return original(bank, axis, indices, out=out)

    monkeypatch.setattr(torch, "index_select", gather)
    attention.flush_deferred_spans(s, spans, provider)
    expected = [s.workspace.key_input.data_ptr(), s.workspace.value_input.data_ptr()]
    assert gathers == ([] if contiguous else expected)
    assert provider.ops.packed_slots == list(range(640, 768)) + list(range(128))
    for i, start in [(5, 0), (0, second)]:
        assert torch.equal(s.packed[i], pack_kv(*s.deferred_kv[start:start + 128].unbind(1)))


def test_ordinary_requests_retain_zero_history_proof_when_batched_with_deferred():
    from oscar_ascend.integration.current_only_plan import plan_current_suffix

    starts = [0, 3, 5, 9, 14]
    lens = [5, 4, 4, 5]
    plan = plan_current_suffix(starts, lens, actual_tokens=14, padded_tokens=16)
    m = OscarMetadata(torch.tensor(starts), torch.tensor(lens), torch.zeros(4, 1),
                      torch.arange(16), 4, 14, 5, 5, query_start_loc_cpu=torch.tensor(starts),
                      current_only_plan=plan, mixed_decode_split=True)
    assert attention._child(m, 0, 2, starts, ordinary=True).current_only_plan is None
    child = attention._child(m, 1, 4, starts, ordinary=True)
    assert child.mixed_decode_split
    assert child.current_only_plan == plan_current_suffix([0, 2, 6, 11], lens[1:],
                                                          actual_tokens=11, padded_tokens=11)
    assert attention._child(m, 3, 4, starts, ordinary=True).current_only_plan.cumulative == (5,)
