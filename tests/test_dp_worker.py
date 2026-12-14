"""Host checks for independent dense replicas under the v0.30 engine."""
import os
from types import SimpleNamespace as NS

import pytest
import torch

from oscar_ascend import plugin, telemetry
from oscar_ascend.integration import compact_later_mtp as compact, model_identity
from test_compact_later_mtp import _case
from test_plugin import runner_module
from test_runtime_native import definitions
from tools.target_cli import target_env


@pytest.mark.parametrize("dp,tp,devices,groups", [
    (1, 4, [4, 5, 6, 7], [[4, 5, 6, 7]]),
    (2, 4, list(range(8)), [[0, 1, 2, 3], [4, 5, 6, 7]]),
    (2, 2, [6, 7, 4, 5, 2, 3, 0, 1], [[6, 7], [4, 5]]),
    (4, 1, list(reversed(range(8))), [[7], [6], [5], [4]]),
    (8, 1, list(range(8)), [[n] for n in range(8)]),
])
def test_native_device_groups_match_plugin_selection(monkeypatch, dp, tp, devices, groups):
    key = "ASCEND_RT_VISIBLE_DEVICES"
    env = target_env({"devices": devices, "tensor_parallel_size": tp, "data_parallel_size": dp}, {})
    monkeypatch.setenv(key, env[key])
    platform = NS(device_control_env_var=key,
                  device_id_to_physical_device_id=lambda i: int(os.environ[key].split(",")[i]))
    native_utils = definitions("references/vllm-v0.30.0/vllm/v1/engine/utils.py", "dense_dp_groups",
                               {"get_physical_gpu_ids_for_local_dp_rank", "set_assigned_physical_gpu_ids_for_dp_rank"},
                               {"current_platform": platform, "os": os}, monkeypatch)
    config = NS(parallel_config=NS(world_size=tp, local_world_size=tp))
    actual = []
    for index in range(dp):
        native_utils.set_assigned_physical_gpu_ids_for_dp_rank(config, index)
        actual.append(config.parallel_config.assigned_physical_gpu_ids)
    assert actual == groups
    assert [device for group in actual for device in group] == devices[:dp * tp]


@pytest.fixture
def replica(monkeypatch):
    native = definitions("references/vllm-v0.30.0/vllm/config/parallel.py",
                         "dp_worker_parallel", set(), {}, monkeypatch,
                         methods=[("ParallelConfig", "reconfigure_for_independent_dp_rank")])

    def make(dp, index, tp):
        parallel = NS(data_parallel_size=dp, data_parallel_rank=index, data_parallel_index=index,
                      tensor_parallel_size=tp, pipeline_parallel_size=1, nnodes_within_dp=1,
                      node_rank_within_dp=0, prefill_context_parallel_size=1, decode_context_parallel_size=1)
        native.reconfigure_for_independent_dp_rank(parallel)
        assert parallel.data_parallel_size == 1 and parallel.data_parallel_rank == 0
        return parallel
    return make


@pytest.mark.parametrize("dp,tp", [(1, 8), (2, 4), (4, 2), (8, 1)])
def test_worker_identity_survives_dense_dp_reset(replica, monkeypatch, capsys, dp, tp):
    module = runner_module()
    cls = module.NPUModelRunner
    cls._reshape_kv_cache_tensors = lambda self, config, raw, kernel_block_sizes=None: raw
    cls.load_model = lambda self, marker: marker
    monkeypatch.setattr(plugin, "_patches", [])
    monkeypatch.setattr(plugin, "require_runtime", lambda: NS(config={"data_parallel_size": dp}))
    monkeypatch.setattr(model_identity, "validate_runner_model_identity", lambda config, runner: None)
    events = []
    monkeypatch.setenv("OSCAR_TRACE_DIR", "probe")
    monkeypatch.setattr(telemetry, "emit_once", lambda name, **fields: events.append((name, fields)))
    plugin._patch_runner(module)
    for index in range(dp):
        for rank in range(tp):
            runner = cls()
            runner.tp_rank = rank
            runner.device = f"npu:{index * tp + rank}"
            runner.vllm_config = NS(parallel_config=replica(dp, index, tp), kv_transfer_config=None)
            assert runner.load_model("initial") == "initial"
            assert runner.load_model("reload") == "reload"
            expected = [
                f"[oscar] WORKER_TOPOLOGY dp_index={index} dp_size={dp} tp_rank={rank} "
                f"tp_size={tp} device={runner.device}"] if dp > 1 else []
            assert capsys.readouterr().out.splitlines() == expected
    assert events == ([("worker_topology", {"dp_index": i, "tp_rank": r})
                       for i in range(dp) for r in range(tp)] if dp > 1 else [])


@pytest.mark.parametrize("dp", [1, 2, 4, 8])
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_dense_mtp_compaction_uses_only_the_replica_tp_group(replica, monkeypatch, dp, tp):
    model, ctx, inputs, call, seen = _case(monkeypatch, release=True)
    model.vllm_config.parallel_config = replica(dp, dp - 1, tp)
    layer = model.model.layers[0]
    layer.use_attn_reduce_scatter_for_moe = False
    layer.self_attn.attn.kv_cache_dtype = "auto"
    flags = dict.fromkeys(compact._RELEASE_FALSE_FLAGS, False)
    ctx.skip_compiled = True
    expected = call(model, **inputs)[:2]
    ctx.skip_compiled = False
    actual = compact._compact_call(call, model, (), inputs, None, ctx, flags, (1, 1, tp))
    assert torch.equal(actual, expected)
    assert seen[-1][0] == 2 and ctx.num_tokens == 1024 and not ctx.skip_compiled
