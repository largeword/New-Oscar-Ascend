import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from oscar_ascend.integration.deferred_budget import (
    install_worker_memory_hooks, staging_token_capacity, worker_reservation,
)
from tools.serving_variants import variant_config
from tools.target_cli import target_env


def test_candidate_and_native_do_not_share_a_write_policy():
    base = json.loads((Path(__file__).resolve().parents[1] / "configs" / "target.json").read_text())
    deferred = variant_config(base, "candidate")
    immediate = variant_config(deferred, "candidate", prefill_kv_quant="immediate")
    native = variant_config(deferred, "native")
    assert "oscar_prefill_kv_quant" not in base["additional_config"]
    assert "oscar_prefill_kv_quant" not in native["additional_config"]
    assert target_env(deferred, {})["OSCAR_PREFILL_KV_QUANT"] == "deferred"
    assert target_env(immediate, {})["OSCAR_PREFILL_KV_QUANT"] == "immediate"
    assert target_env(native, {"OSCAR_PREFILL_KV_QUANT": "deferred"})["OSCAR_PREFILL_KV_QUANT"] == "immediate"


def test_tp4_reservation_counts_draft_layer_once_and_rounds_up_to_a_page():
    model = SimpleNamespace(max_model_len=262144, get_num_attention_heads=lambda _: 6)
    config = SimpleNamespace(model_config=model, parallel_config=object())
    layer = SimpleNamespace(num_kv_heads=1, head_size=256, head_size_v=256)
    raw_bytes, scratch = worker_reservation(config, [layer] * 17)
    assert raw_bytes == 17 * 256 * (1 << 20)
    assert scratch > 0
    model.max_model_len += 1
    assert staging_token_capacity(config) == 262144 + 128


def test_worker_subtracts_staging_before_native_cache_sizing(monkeypatch, capsys):
    from oscar_ascend.integration import runtime_api

    class FullSpec:
        num_kv_heads = 1
        head_size = head_size_v = 256

    events = []
    class Worker:
        rank = 0
        model_runner = object()
        available_bytes = 2 << 30
        vllm_config = SimpleNamespace(
            additional_config={"oscar_prefill_kv_quant": "deferred"},
            cache_config=SimpleNamespace(num_gpu_blocks_override=None),
            model_config=SimpleNamespace(max_model_len=32768, get_num_attention_heads=lambda _: 6),
            parallel_config=object(),
        )

        def get_kv_cache_spec(self):
            return {"target": FullSpec(), "draft": FullSpec(), "gdn": object()}

        def determine_available_memory(self):
            return self.available_bytes

        def initialize_from_config(self, cache):
            events.append(cache)
            return "initialized"

    monkeypatch.setitem(sys.modules, "oscar_ascend.integration.specs",
                        SimpleNamespace(OscarFullAttentionSpec=FullSpec))
    monkeypatch.setattr(runtime_api, "require_runtime",
                        lambda: SimpleNamespace(initialize_deferred_arena=events.append))
    def patch(cls, name, wrapper):
        monkeypatch.setattr(cls, name, wrapper(getattr(cls, name)))

    install_worker_memory_hooks(SimpleNamespace(NPUWorker=Worker), patch)
    worker = Worker()
    raw, scratch = worker_reservation(worker.vllm_config, [FullSpec(), FullSpec()])
    assert worker.determine_available_memory() == worker.available_bytes - raw - scratch
    assert f"bf16_bytes={raw}" in capsys.readouterr().out
    assert worker.initialize_from_config("native-cache") == "initialized"
    assert events == ["native-cache", worker.model_runner]
    worker.available_bytes = raw + scratch
    with pytest.raises(ValueError, match="insufficient deferred KV budget"):
        worker.determine_available_memory()
