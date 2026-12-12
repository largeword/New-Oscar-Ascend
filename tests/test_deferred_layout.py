"""Host layout tests using v0.30's descriptor, copy and zeroer implementations."""
import copy
from collections import defaultdict
from dataclasses import dataclass, replace
from enum import IntEnum
import logging
from math import prod
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from oscar_ascend.integration.cache_release import (
    allocate_release_cache, initialize_cache_zero_meta, prepare_cache_block_copies,
)
from oscar_ascend.integration.deferred_budget import staging_layout, staging_token_capacity
from oscar_ascend.lifecycle import SnapshotLayout
from test_release_cache_bridge import ASCEND, VLLM
from test_runtime_native import definitions, load_our_module


@pytest.fixture
def release(monkeypatch):
    """Construct a native GDN/FULL group overlay, using two FULL owners."""
    monkeypatch.setitem(sys.modules, "vllm.utils.torch_utils", NS(get_dtype_size=lambda d: d.itemsize))
    monkeypatch.setitem(sys.modules, "vllm.v1.core.single_type_kv_cache_manager", NS(FullAttentionManager=object))
    monkeypatch.setitem(sys.modules, "vllm.v1.kv_cache_spec_registry", NS(KVCacheSpecRegistry=object))
    api = definitions(
        VLLM + "kv_cache_interface.py", "vllm.v1.kv_cache_interface",
        {"KVQuantMode", "KVCacheSpec", "AttentionSpec", "FullAttentionSpec", "MambaSpec", "KVCacheTensor",
         "compute_layer_kv_cache_shape_bytes", "compute_layout_strides"},
        dict(dataclass=dataclass, prod=prod, IntEnum=IntEnum, torch=torch, replace=replace, copy=copy,
             get_dtype_size=lambda d: d.itemsize, MambaAttentionBackendEnum=NS(MAMBA2="mamba2"),
             _DIM_L=0, _DIM_B=1), monkeypatch)
    bridge = load_our_module("oscar_ascend.integration.specs", monkeypatch)
    def setup(blocks, tp=4):
        heads = max(1, 4 // tp)
        block = 393216 * 4 // tp // (heads * 512)
        gdn = api.MambaSpec(block_size=block, shapes=((6, 10240 // tp), (48 // tp, 128, 128)),
                            dtypes=(torch.bfloat16, torch.bfloat16), page_size_padded=817152 * 4 // tp,
                            mamba_cache_mode="align")
        full = api.FullAttentionSpec(block_size=block, num_kv_heads=heads, head_size=256,
                                     head_size_v=256, dtype=torch.bfloat16)
        specs = bridge.transform_native_specs({"f": full, "draft": full, "g": gdn}, metadata_bytes=4)
        page = gdn.page_size_bytes
        cfg = NS(additional_config={"oscar_prefill_kv_quant": "deferred", "oscar_deferred_sink_tokens": 64,
                                    "oscar_deferred_recent_tokens": 256}, kv_transfer_config=None,
                 speculative_config=NS(num_speculative_tokens=3, enforce_eager=True))
        groups = [NS(kv_cache_spec=specs["f"], layer_names=["f", "draft"]),
                  NS(kv_cache_spec=gdn, layer_names=["g"])]
        descriptors = [api.KVCacheTensor(size=2 * page * blocks, layers=g.layer_names,
                       layer_stride=page * blocks, block_stride=page) for g in groups]
        config = NS(kv_cache_groups=groups, kv_cache_tensors=descriptors, num_blocks=blocks)
        return NS(vllm_config=cfg, kv_cache_config=config, _get_layer_kv_cache_specs=lambda _: specs,
                  cache_config=NS(cache_dtype="auto"), device="cpu", pin_memory=False, tp_rank=3)
    return setup


def test_native_sizing_matches_scheduler_and_aggregation_is_per_owner(release, monkeypatch):
    api = sys.modules["vllm.v1.kv_cache_interface"]
    scheduler = definitions(
        VLLM + "core/kv_cache_utils.py", "deferred_scheduler_layout",
        {"generate_scheduler_kv_cache_config", "_get_kv_cache_groups_uniform_page_size",
         "create_kv_cache_group_specs", "get_kv_cache_config_from_groups", "_get_per_layer_spec",
         "_get_kv_cache_bytes_per_block", "validate_kv_cache_layout", "may_override_num_blocks"},
        dict(copy=copy, UniformTypeKVCacheSpecs=type("Uniform", (), {}), HiSparseHotSpec=type("Hot", (), {}),
             _glm5_next_tensor_layout=lambda _: None, defaultdict=defaultdict, logger=logging.getLogger(),
             cdiv=lambda n, d: (n + d - 1) // d, KVCacheGroupSpec=lambda names, spec:
             NS(layer_names=names, kv_cache_spec=spec), compute_layout_strides=api.compute_layout_strides,
             KVCacheTensor=api.KVCacheTensor, KVCacheConfig=NS), monkeypatch)
    runner = release(775)
    cfg = runner.vllm_config
    specs = runner._get_layer_kv_cache_specs(None)
    layers = {f"f{i}": specs["f"] for i in range(17)}
    layers.update({f"g{i}": specs["g"] for i in range(48)})
    groups = scheduler._get_kv_cache_groups_uniform_page_size(layers)
    assert [len(g.layer_names) for g in groups] == [17, 16, 16, 16]
    cfg.cache_config = NS(num_gpu_blocks_override=None, prefix_cache_retention_interval=None,
                          get_resolved_kv_cache_layout=lambda: NS(stride_order=(0, 1, 3, 2, 4),
                                                                  is_block_outermost=False))
    cfg.attention_config = NS(hisparse_config=None)
    worker = scheduler.get_kv_cache_config_from_groups(cfg, groups, 17 * 775 * 817152)
    worker.hisparse_host_num_blocks = None
    config = scheduler.generate_scheduler_kv_cache_config([worker, copy.deepcopy(worker)])
    layout = staging_layout(cfg, config)
    assert (layout.required_bytes, layout.stride_bytes) == (333336, 333824)
    assert staging_token_capacity(cfg, config) == staging_token_capacity(cfg, worker) == 44928
    assert worker.num_blocks == 775
    assert all(t.size == 17 * 775 * 817152 for t in worker.kv_cache_tensors)
    # Without enough padding for a full 128-row BF16 page, no staging.
    assert staging_token_capacity(cfg, release(2).kv_cache_config) == 0
    assert staging_token_capacity(cfg, release(3).kv_cache_config) == 128


@pytest.mark.parametrize("tp,tokens", [(1, 46592), (2, 46080), (4, 44928), (8, 0)])
def test_staging_accounts_for_per_rank_kv_geometry(release, tp, tokens):
    runner = release(775, tp=tp)
    # At TP8 the KV head is replicated. The native padding on this branch
    # cannot fit a 323-row exact window, so staging cannot claim any space.
    assert staging_token_capacity(runner.vllm_config, runner.kv_cache_config) == tokens


@pytest.mark.parametrize("reason", ["immediate", "aliased", "offset", "missing", "large_window", "offload",
                                    "split_full", "extra_state", "dynamic_draft", "graph_draft"])
def test_unqualified_storage_has_zero_credit(release, reason):
    runner = release(775)
    cfg, cache = runner.vllm_config, runner.kv_cache_config
    if reason == "immediate":
        cfg.additional_config["oscar_prefill_kv_quant"] = "immediate"
    elif reason == "dynamic_draft":
        cfg.speculative_config.num_speculative_tokens_per_batch_size = [(1, 4, 0)]
    elif reason == "graph_draft":
        cfg.speculative_config.enforce_eager = False
    elif reason == "aliased":
        desc = cache.kv_cache_tensors.pop(0)
        cache.kv_cache_tensors.extend(replace(desc, layers=[name]) for name in desc.layers)
    elif reason == "offset":
        cache.kv_cache_tensors[0] = replace(cache.kv_cache_tensors[0], offset=1)
    elif reason == "missing":
        cache.kv_cache_tensors.pop()
    elif reason == "large_window":
        cfg.additional_config["oscar_deferred_recent_tokens"] = 317
    elif reason == "split_full":
        group = cache.kv_cache_groups[0]
        group.layer_names = ["f"]
        cache.kv_cache_groups.append(NS(kv_cache_spec=group.kv_cache_spec, layer_names=["draft"]))
    elif reason == "extra_state":
        group = cache.kv_cache_groups[1]
        spec = group.kv_cache_spec
        group.kv_cache_spec = replace(spec, shapes=spec.shapes + ((1,),), dtypes=spec.dtypes + (torch.int8,))
    else:
        cfg.kv_transfer_config = object()
    assert staging_token_capacity(cfg, cache) == 0


def test_cow_and_release_zeroer_never_touch_borrowed_rows(release, monkeypatch, capsys):
    runner = release(6)
    cfg, cache = runner.vllm_config, runner.kv_cache_config
    allocations = []

    def allocate(size, dtype, device):
        allocations.append(size)
        return torch.zeros(size, dtype=dtype)

    with monkeypatch.context() as local:
        local.setitem(sys.modules, "torch", NS(device=lambda _: NS(type="npu"), zeros=allocate, int8=torch.int8))
        raw = allocate_release_cache(runner, cache)
    assert allocations == [cache.kv_cache_tensors[0].size]
    assert raw["g"] is raw["f"]
    assert "dedicated_staging_bytes=0" in capsys.readouterr().out
    blocks = cache.num_blocks
    compact = staging_layout(cfg, cache)
    assert runner._oscar_staging_layout == compact
    capacity = runner._oscar_staging_token_capacity
    assert capacity == 256
    segments = runner._oscar_physical_copy_segments
    assert len(segments) == 6
    for tensor in segments:
        tensor[0].fill_(11)
        tensor[1].fill_(22)
        tensor[-1].fill_(33)

    banks = []
    for i, name in enumerate(("f", "draft")):
        owner = raw[name]
        k, v, tags = compact.views(owner, blocks)
        arena = compact.staging_view(owner, blocks, capacity)
        assert arena.untyped_storage().data_ptr() == owner.untyped_storage().data_ptr()
        assert arena.shape == (capacity, 2, 1, 256)
        assert all(t.is_contiguous() for t in arena.unbind(1))
        for idx, bank in enumerate(arena.unbind(1)):
            bank.fill_(i * 2 + idx + 1)
            banks.append(bank)
        for view in (k, v, tags):
            view[-1].fill_(7)
        assert compact.interval(blocks, blocks - 1)[1] <= arena.data_ptr() - owner.data_ptr()
        with pytest.raises(ValueError):
            compact.staging_view(owner, blocks, capacity + 128)
        legacy = SnapshotLayout(compact.page, 64, 256, 3)
        assert legacy.staging_capacity(blocks) == 0
        assert legacy.stride_bytes == compact.page.native_padding_bytes

    # Use the real release zeroer metadata builder and verify every physical
    # byte range it gives to the device. The Triton kernel itself is not run.
    utils = definitions(
        ASCEND + "utils.py", "vllm_ascend.worker.utils",
        {"copy_kv_cache_blocks_inplace", "_component_views_share_slot", "_is_page_strided_mla_cache"},
        dict(torch=torch, FullAttentionSpec=type(cache.kv_cache_groups[0].kv_cache_spec),
             MLAAttentionSpec=type("MLA", (), {}), largest_power_of_2_divisor=lambda n: n & -n),
        monkeypatch, methods=[("AscendKVBlockZeroer", "__init__"), ("AscendKVBlockZeroer", "init_meta")])
    utils.AscendKVBlockZeroer = type("Zeroer", (), {"__init__": utils.__init__, "init_meta": utils.init_meta})
    initialize_cache_zero_meta(runner, lambda _: pytest.fail("native virtual-block zeroing"))
    zeroer = runner._kv_block_zeroer
    addresses, sizes = zeroer._meta[:2]
    assert addresses.tolist() == [s.data_ptr() for s in segments]
    assert [size * 4 for size in sizes.tolist()] == [s.shape[1] for s in segments]
    assert sizes.tolist() == zeroer._seg_page_strides.tolist()

    @dataclass
    class Step:
        new_block_ids_to_zero: list
        kv_cache_block_copies: list

    def clear(ids):
        for seg in segments:
            seg[ids[-1]].zero_()
    runner._zero_block_ids = clear
    done = prepare_cache_block_copies(runner, Step([1], [NS(src_block_id=0, dst_block_id=blocks - 1)]))
    assert done == Step([], [])
    for tensor in segments:
        assert torch.all(tensor[1] == 0) and torch.all(tensor[-1] == 11)
    for idx, bank in enumerate(banks):
        assert torch.all(bank == idx + 1)
