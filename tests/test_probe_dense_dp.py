"""Dense rank routing and per-replica acceptance with a localhost stand-in."""

import json
from pathlib import Path

import pytest

from tools.service_probe import ServiceProbeError, evaluate_telemetry
from test_service_workflow import configured, fake_command, invoke, telemetry_records


def records_for(dp, tp):
    rows = []
    for replica in range(dp):
        for rank in range(tp):
            pid = 1000 + tp * replica + rank
            rows.append(dict(event="worker_topology", dp_index=replica, tp_rank=rank, rank=rank, pid=pid))
            rows.extend(dict(row, pid=pid) for row in telemetry_records(tp) if row["rank"] == rank)
    return rows


@pytest.mark.parametrize("tp,dp", [(1, 8), (2, 4), (4, 2)])
def test_dense_service_requires_independent_capture_and_replay(tp, dp):
    rows = records_for(dp, tp)
    args = dict(tensor_parallel_size=tp, data_parallel_size=dp,
                expected_layers={"model.layers.3.self_attn.attn"})
    result = evaluate_telemetry(rows, **args)
    assert result["status"] == "passed" and len(result["replicas"]) == dp
    # A valid graph launch in every other replica cannot supply the last worker's proof.
    assert rows.pop()["event"] == "graph_replay_launch_return"
    result = evaluate_telemetry(rows, **args)
    assert result["status"] == "failed"
    assert f"DP {dp-1} rank {tp-1} graph replay" in " ".join(result["errors"])
    with pytest.raises(ServiceProbeError, match="duplicate"):
        evaluate_telemetry(rows + [rows[0]], **args)


@pytest.mark.parametrize("tp,dp", [(8, 1), (4, 2), (2, 4), (1, 8)])
def test_short_service_probe_targets_every_dense_replica(tmp_path, tp, dp):
    config, path = configured(tmp_path)
    config.update(tensor_parallel_size=tp, data_parallel_size=dp, devices=list(range(tp * dp)),
                  phase_timeout_seconds=30)
    path.write_text(json.dumps(config))
    command = fake_command(tmp_path, config)
    if dp > 1:
        Path(command[-1]).write_text(json.dumps(records_for(dp, tp)))
    server = Path(command[1])
    server.write_text(server.read_text().replace(
        "assert self.path == '/v1/completions'",
        "assert self.headers.get('X-data-parallel-rank') == " + ("str(count)" if dp > 1 else "None")))
    report, _ = invoke(tmp_path, path, command, correctness_only=True)
    assert report["status"] == "passed", report.get("error")
    assert len(report["requests"]) == dp
    assert [r.get("dp_index") for r in report["requests"]] == (list(range(dp)) if dp > 1 else [None])
    assert report["mtp"]["status"] == report["telemetry"]["status"] == "passed"
