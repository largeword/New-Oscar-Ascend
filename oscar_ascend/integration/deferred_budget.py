"""Per-rank budget for staged rotated BF16 beside the native hybrid page pool."""

STAGE_PAGE_TOKENS = 128


def staging_token_capacity(vllm_config):
    length = vllm_config.model_config.max_model_len
    if type(length) is not int or length < 1:
        raise ValueError("deferred KV requires a resolved positive max_model_len")
    return ((length + STAGE_PAGE_TOKENS - 1) // STAGE_PAGE_TOKENS) * STAGE_PAGE_TOKENS


def worker_reservation(vllm_config, full_specs):
    """One cold max-length request, plus bounded temporaries shared by all layers."""
    specs = tuple(full_specs)
    if not specs:
        raise ValueError("deferred KV requires at least one OSCAR FULL layer")
    capacity = staging_token_capacity(vllm_config)
    per_row = sum(2 * s.num_kv_heads * (s.head_size + s.head_size_v) for s in specs)
    # Mixed prefill processes 128 queries against at most 256 keys per tile.
    # Allow two key tiles' worth of headroom for BF16 operands, FP32 scores, expanded
    # GQA heads, codec temporaries and allocator rounding. No layer multiplier:
    # these temporaries share the ordered model stream.
    heads = vllm_config.model_config.get_num_attention_heads(vllm_config.parallel_config)
    dim = max(max(s.head_size, s.head_size_v) for s in specs)
    workspace = max(64 << 20, 4 * heads * 512 * (8 * 128 + 16 * dim))
    return capacity * per_row, workspace


def install_worker_memory_hooks(module, patch):
    def budget(original):
        def wrapped(worker, *args, **kwargs):
            available = original(worker, *args, **kwargs)
            from .specs import OscarFullAttentionSpec
            cfg = worker.vllm_config
            if cfg.additional_config.get("oscar_prefill_kv_quant") != "deferred":
                raise ValueError("deferred worker hooks require the deferred launcher configuration")
            if cfg.cache_config.num_gpu_blocks_override is not None:
                raise ValueError("deferred KV needs native pool sizing from the remaining memory budget")
            full = [s for s in worker.get_kv_cache_spec().values()
                    if isinstance(s, OscarFullAttentionSpec)]
            raw, scratch = worker_reservation(cfg, full)
            remaining = available - raw - scratch
            if remaining <= 0:
                raise ValueError(f"insufficient deferred KV budget: available={available}, "
                                 f"bf16={raw}, workspace={scratch}, native_pool={remaining}")
            print(f"[oscar] DEFERRED_KV_BUDGET rank={worker.rank} available_bytes={available} "
                  f"bf16_bytes={raw} workspace_budget_bytes={scratch} "
                  f"native_pool_budget_bytes={remaining} stage_tokens={staging_token_capacity(cfg)}",
                  flush=True)
            # vLLM subsequently checks that the remaining pool can fit max_model_len.
            return remaining
        return wrapped
    patch(module.NPUWorker, "determine_available_memory", budget)

    def initialize(original):
        def wrapped(worker, *args, **kwargs):
            result = original(worker, *args, **kwargs)
            from .runtime_api import require_runtime
            require_runtime().initialize_deferred_arena(worker.model_runner)
            return result
        return wrapped
    patch(module.NPUWorker, "initialize_from_config", initialize)
