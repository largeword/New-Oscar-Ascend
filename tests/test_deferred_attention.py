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
