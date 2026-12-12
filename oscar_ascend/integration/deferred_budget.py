"""Size deferred K/V strictly within already allocated snapshot padding.

vLLM 0.30 re-plans each TP rank at the minimum block count, then gives the
scheduler a copy of the first worker layout. Use that same immutable metadata
on both sides. Neither free-list occupancy nor max_model_len is a budget.
"""
from math import prod

from ..layout import HybridPageLayout
from ..lifecycle import SnapshotLayout, STAGE_PAGE_TOKENS
from .runtime_api import OscarReadinessError


def staging_layout(vllm_config, kv_cache_config):
    """Return the verified compact layout or disable staging for this engine."""
    options = getattr(vllm_config, "additional_config", None) or {}
    if (options.get("oscar_prefill_kv_quant") != "deferred"
            or getattr(vllm_config, "kv_transfer_config", None) is not None
            or getattr(getattr(vllm_config, "parallel_config", None), "pipeline_parallel_size", 1) != 1
            or not getattr(kv_cache_config, "kv_cache_tensors", None)
            or not getattr(kv_cache_config, "kv_cache_groups", None)):
        return None

    # A dynamic draft count can silently skip a pass (K=0). The staged
    # reader also needs live prompt metadata on the first draft forward.
    spec_config = getattr(vllm_config, "speculative_config", None)
    if spec_config is not None and (
            getattr(spec_config, "num_speculative_tokens_per_batch_size", None) is not None
            or getattr(spec_config, "enforce_eager", None) is not True):
        return None

    from .cache_release import physical_placements
    from .specs import MambaSpec, OscarFullAttentionSpec

    specs, full, states = {}, [], []
    full_groups = 0
    for group in kv_cache_config.kv_cache_groups:
        spec = group.kv_cache_spec
        if isinstance(spec, OscarFullAttentionSpec):
            full_groups += 1
        for name in group.layer_names:
            if name in specs:
                return None
            specs[name] = spec
            if isinstance(spec, OscarFullAttentionSpec):
                full.append(name)
            elif isinstance(spec, MambaSpec):
                states.append(spec)
            else:
                return None
    if full_groups != 1 or not full or not states:
        return None
    page = specs[full[0]].layout
    if (not isinstance(page, HybridPageLayout)
            or any(specs[name].layout != page for name in full)
            or page.kernel_block_size != STAGE_PAGE_TOKENS):
        return None
    # Each FULL layer needs its own bank. GDN groups can alias those
    # allocations but must never store bytes in the padding being compacted.
    for state in states:
        if len(state.shapes) != 2 or len(state.dtypes) != 2:
            return None
        sizes = tuple(prod(s) * d.itemsize for s, d in zip(state.shapes, state.dtypes))
        if sizes != (page.conv_bytes, page.ssm_bytes):
            return None
    try:
        _, _, offsets = physical_placements(kv_cache_config, specs)
        if len({offsets[name] for name in full}) != len(full):
            return None
        compact = SnapshotLayout(
            page, options.get("oscar_deferred_sink_tokens"),
            options.get("oscar_deferred_recent_tokens"),
            getattr(spec_config, "num_speculative_tokens", 0)).for_staging()
    except (ValueError, OscarReadinessError):
        return None
    return compact if compact.staging_capacity(kv_cache_config.num_blocks) else None


def staging_token_capacity(vllm_config, kv_cache_config):
    layout = staging_layout(vllm_config, kv_cache_config)
    return layout.staging_capacity(kv_cache_config.num_blocks) if layout else 0


def install_worker_memory_hooks(module, patch):
    # Keep determine_available_memory untouched. The arena is a zero-copy
    # view bound after native cache sizing and allocation have completed.
    def initialize(original):
        def wrapped(worker, *args, **kwargs):
            result = original(worker, *args, **kwargs)
            from .runtime_api import require_runtime
            require_runtime().initialize_deferred_arena(worker.model_runner)
            return result
        return wrapped
    patch(module.NPUWorker, "initialize_from_config", initialize)
