import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from oscar_ascend.integration.deferred_budget import (
    install_worker_memory_hooks,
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
    assert deferred["additional_config"]["oscar_deferred_sink_tokens"] == base["sink_tokens"]
    assert deferred["additional_config"]["oscar_deferred_recent_tokens"] == base["recent_tokens"]
    for other in (native, immediate, variant_config(deferred, "baseline")):
        assert not any(key.startswith("oscar_deferred_") for key in other["additional_config"])


@pytest.mark.parametrize("mode", ["deferred", "immediate"])
def test_serve_plan_routes_the_selected_policy_to_engine(mode, capsys):
    from tools import install_serve, observe_serve

    for entry in (install_serve, observe_serve):
        assert entry.main(["--variant", "candidate", "--plan", "--prefill-kv-quant", mode]) == 0
        argv = json.loads(capsys.readouterr().out)["vllm_argv"]
        options = json.loads(argv[argv.index("--additional-config") + 1])
        assert options["oscar_prefill_kv_quant"] == mode
        assert ("oscar_deferred_sink_tokens" in options) == (mode == "deferred")


def test_worker_preserves_native_budget_and_initializes_after_allocation(monkeypatch):
    from oscar_ascend.integration import runtime_api

    events = []
    class Worker:
        model_runner = object()
        available_bytes = 2 << 30

        def determine_available_memory(self):
            return self.available_bytes

        def initialize_from_config(self, cache):
            events.append(cache)
            return "initialized"

    original = Worker.determine_available_memory
    monkeypatch.setattr(runtime_api, "require_runtime",
                        lambda: SimpleNamespace(initialize_deferred_arena=events.append))

    def patch(cls, name, wrapper):
        monkeypatch.setattr(cls, name, wrapper(getattr(cls, name)))

    install_worker_memory_hooks(SimpleNamespace(NPUWorker=Worker), patch)
    worker = Worker()
    assert Worker.determine_available_memory is original
    assert worker.determine_available_memory() == worker.available_bytes
    assert worker.initialize_from_config("native-cache") == "initialized"
    assert events == ["native-cache", worker.model_runner]
