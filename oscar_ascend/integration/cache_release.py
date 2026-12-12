"""v0.30 host adapters for the perf branch's physical-page ABI (#17–20/#127–129)."""

from dataclasses import replace
from math import prod

from .runtime_api import OscarReadinessError


def align_hybrid_cache(platform_cls, config, backend_cls, original):
    """Budget the OSCAR padding before cache specs and scheduler pools are built."""
    from .backend import OscarAttentionBackend

    if backend_cls is not OscarAttentionBackend:
        return original(platform_cls, config, backend_cls)

    from vllm.model_executor.models import ModelRegistry
    from vllm.utils.torch_utils import get_dtype_size

    model = config.model_config
    cache = config.cache_config
    if cache.cache_dtype != "auto" or model.use_mla:
        raise OscarReadinessError("OSCAR requires native unquantized dense attention")
    model_cls, _ = ModelRegistry.resolve_model_cls(model.architecture, model_config=model)
    shapes = model_cls.get_mamba_state_shape_from_config(config)
    dtypes = model_cls.get_mamba_state_dtype_from_config(config)
    if len(shapes) != 2 or len(dtypes) != 2:
        raise OscarReadinessError("OSCAR requires a conv state and an SSM state")
    conv, ssm = [prod(shape) * get_dtype_size(dtype) for shape, dtype in zip(shapes, dtypes)]
    key_bytes = model.get_num_kv_heads(config.parallel_config) * model.get_head_size() * get_dtype_size(model.dtype)
    block_size = max(cache.block_size, ssm // key_bytes)
    if ssm % (128 * key_bytes) or block_size % 128:
        raise OscarReadinessError("native SSM and attention geometry must align to 128 tokens")
    if cache.mamba_cache_mode == "align":
        if cache.prefix_match_unit is not None and cache.prefix_match_unit < block_size:
            raise OscarReadinessError("OSCAR exact snapshots require full physical-page prefix hits")
        cache.mamba_block_size = block_size
    elif cache.mamba_cache_mode != "none":
        raise OscarReadinessError("OSCAR supports native Mamba none and align modes")
    cache.block_size = block_size
    cache.mamba_page_size_padded = conv + 2 * block_size * key_bytes


def physical_placements(config, specs):
    """Verify the owner of every layer without allocating or probing device memory."""
    descriptors = config.kv_cache_tensors
    sizes = {desc.size for desc in descriptors}
    pages = {spec.page_size_bytes for spec in specs.values()}
    if len(sizes) != 1 or len(pages) != 1 or config.num_blocks < 1:
        raise OscarReadinessError("OSCAR needs a uniform physical page in one shared allocation")
    size = sizes.pop()
    page = pages.pop()
    layer_bytes = config.num_blocks * page
    placements = {}
    for desc in descriptors:
        if (desc.host_resident or not desc.layers or desc.block_stride != page
                or desc.layer_stride != layer_bytes or desc.offset % layer_bytes):
            raise OscarReadinessError("OSCAR needs compact device-resident layer regions")
        for index, name in enumerate(desc.layers):
            start = desc.offset + index * desc.layer_stride
            if name in placements or name not in specs or not 0 <= start <= size - layer_bytes:
                raise OscarReadinessError(f"invalid native layer placement for {name}")
            placements[name] = start
    if placements.keys() != specs.keys():
        raise OscarReadinessError("OSCAR native descriptors omit a cache layer")
    return size, layer_bytes, placements


def shared_cache_views(config, specs, allocate):
    """Materialize v0.30 layer-outermost placements over one native-sized backing."""
    size, layer_bytes, placements = physical_placements(config, specs)
    backing = allocate(size)
    # The native GDN reshape recognizes shared regions by object identity.
    owners = {start: backing.narrow(0, start, layer_bytes) for start in set(placements.values())}
    return {name: owners[start] for name, start in placements.items()}


def physical_copy_segments(raw, blocks, geometry, snapshots=None):
    """Expose per-ID state once per owner. Exclude all independently leased rows."""
    if snapshots is not None and (snapshots.page != geometry or not snapshots.compact):
        raise OscarReadinessError("compact snapshot page differs from the physical copy layout")
    stride = snapshots.stride_bytes if snapshots is not None else geometry.native_padding_bytes
    segments = []
    for owner in {id(owner): owner for owner in raw.values()}.values():
        start = 0
        for length in (geometry.conv_bytes, geometry.ssm_bytes, stride):
            if length:
                span = blocks * length
                segments.append(owner.narrow(0, start, span).view(blocks, length))
                start += span
        if start + blocks * (geometry.native_padding_bytes - stride) != owner.numel():
            raise OscarReadinessError("native cache slice does not match the physical page geometry")
    return segments


def allocate_release_cache(runner, config):
    """Allocate v0.30's byte descriptors on the target NPU."""
    import torch
    from vllm.v1.kv_cache_interface import MambaSpec
    from .deferred_budget import staging_layout
    from .specs import OscarFullAttentionSpec

    if torch.device(runner.device).type != "npu":
        raise OscarReadinessError("production KV allocation requires NPU")
    if runner.vllm_config.kv_transfer_config is not None:
        raise OscarReadinessError("target local-hybrid cache cannot be used by a KV transfer connector")
    specs = runner._get_layer_kv_cache_specs(config)
    full = [spec for spec in specs.values() if isinstance(spec, OscarFullAttentionSpec)]
    if not full or not all(isinstance(spec, (MambaSpec, OscarFullAttentionSpec)) for spec in specs.values()):
        raise OscarReadinessError("target shared cache pool contains an undeclared cache spec or no FULL layer")
    raw = shared_cache_views(config, specs, lambda n: torch.zeros(n, dtype=torch.int8, device=runner.device))
    layout = full[0].layout
    geometry = getattr(layout, "native", layout)
    snapshots = staging_layout(runner.vllm_config, config)
    runner._oscar_staging_layout = snapshots
    runner._oscar_staging_token_capacity = snapshots.staging_capacity(config.num_blocks) if snapshots else 0
    if snapshots is not None:
        if (any(s.layout != snapshots.page for s in full)
                or len({raw[n].storage_offset() for n, spec in specs.items()
                        if isinstance(spec, OscarFullAttentionSpec)}) != len(full)):
            raise OscarReadinessError("worker FULL owners differ from the verified staging layout")
    runner._oscar_physical_copy_segments = physical_copy_segments(raw, config.num_blocks, geometry, snapshots)
    additional = getattr(runner.vllm_config, "additional_config", None) or {}
    if additional.get("oscar_prefill_kv_quant") == "deferred":
        capacity = runner._oscar_staging_token_capacity
        padding = geometry.native_padding_bytes
        stride = snapshots.stride_bytes if snapshots else padding
        print(f"[oscar] BF16_ARENA tp_rank={getattr(runner, 'tp_rank', 0)} "
              f"source=snapshot_padding active={int(capacity > 0)} native_blocks={config.num_blocks} "
              f"native_page_bytes={geometry.page_size_bytes} padding_bytes_per_page={padding} "
              f"snapshot_stride_bytes={stride} full_owners={len(full)} "
              f"staging_capacity_tokens={capacity} "
              f"staging_bytes={capacity * len(full) * geometry.slot_layout.bf16_token_bytes} "
              "dedicated_staging_bytes=0", flush=True)
    runner.hybrid_with_attn_and_mamba = True
    return raw


def initialize_cache_zero_meta(runner, original):
    """Use the native zeroer's segment ABI without exposing the BF16 arena.

    v0.30 AscendKVBlockZeroer multiplies tensor stride by the ratio of logical
    to kernel blocks. These views already have physical block IDs on axis 0,
    so the ratio must be one, even when attention uses virtual 128-row blocks.
    """
    if not getattr(runner, "_oscar_staging_token_capacity", 0):
        return original(runner)
    from types import SimpleNamespace
    from vllm_ascend.worker.utils import AscendKVBlockZeroer
    from .specs import OscarFullAttentionSpec

    group = next(g for g in runner.kv_cache_config.kv_cache_groups
                 if isinstance(g.kv_cache_spec, OscarFullAttentionSpec))
    spec = group.kv_cache_spec
    name = group.layer_names[0]
    zeroer = AscendKVBlockZeroer(runner.device, runner.pin_memory)
    zeroer.init_meta(
        attn_groups_iter=iter([SimpleNamespace(kv_cache_group_id=0, kv_cache_spec=spec, layer_names=[name])]),
        kernel_block_sizes=[spec.block_size], cache_dtype=runner.cache_config.cache_dtype,
        runner_only_attn_layers=set(),
        static_forward_context={name: SimpleNamespace(kv_cache=runner._oscar_physical_copy_segments)},
    )
    runner._kv_block_zeroer = zeroer


def reshape_release_states(runner, native_reshape, config, raw, *args, **kwargs):
    """Select native contiguous GDN state views within the provider's GDN-only callback."""
    hybrid = runner.hybrid_with_attn_and_mamba
    runner.hybrid_with_attn_and_mamba = False
    try:
        return native_reshape(runner, config, raw, *args, **kwargs)
    finally:
        runner.hybrid_with_attn_and_mamba = hybrid


def prepare_cache_block_copies(runner, scheduler_output):
    """Use native copy-on-write on every physical component before updating runner state."""
    from vllm_ascend.worker.utils import copy_kv_cache_blocks_inplace

    if scheduler_output.new_block_ids_to_zero:
        runner._zero_block_ids(scheduler_output.new_block_ids_to_zero)
    copy_kv_cache_blocks_inplace(
        runner._oscar_physical_copy_segments, runner.kv_cache_config.num_blocks,
        scheduler_output.kv_cache_block_copies)
    return replace(scheduler_output, new_block_ids_to_zero=[], kv_cache_block_copies=[])
