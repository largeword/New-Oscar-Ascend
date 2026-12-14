"""档案 #137/#140/#152/#155: preserve distinct denominators and missing evidence.

Synthetic parser inputs only. The original 2026-10-09 attachment is external.
"""

import pytest

from tools.analyze_64k_evidence import parse_evidence


def _log(pid, hour, samples, specs, duration_ms, warmup, elapsed, after_first, itl_p99):
    lines = []
    for i, (prompt, generation, running, waiting, kv) in enumerate(samples):
        prefix = f"(APIServer pid={pid}) INFO 01-01 {hour}:00:{i * 10:02d}"
        lines.append(f"{prefix} Engine 000: Avg prompt throughput: {prompt} tokens/s, "
                     f"Avg generation throughput: {generation} tokens/s, Running: {running} reqs, "
                     f"Waiting: {waiting} reqs, GPU KV cache usage: {kv}%, Prefix cache hit rate: 0.0%")
        if i in specs:
            suffix = specs[i]
            lines.append(f"{prefix} SpecDecoding metrics: Mean acceptance length: {suffix}"
                         if suffix else "(APIServer pid=")
    lines.extend([
        "[2000-01-01 01:00:00,000] Start warmup, run with concurrency: 1",
        f"[2000-01-01 01:00:{warmup}] Warmup finished Total Count: 1 Success Count: 1 Failed Count: 0",
        "[2000-01-01 01:01:00,000] Debug mode, run with concurrency: 32",
        "[2000-01-01 01:01:01,000] Starting progress bar Total data num: 120",
        f"[2000-01-01 02:00:00,000] Api infer task time elapsed: {elapsed}s",
    ])
    metrics = {"E2EL": 1000 + after_first, "TTFT": 1000, "TPOT": after_first / 511,
               "ITL": 25, "InputTokens": 65100, "OutputTokens": 512, "OutputTokenThroughput": 2}
    for key, avg in metrics.items():
        p99 = itl_p99 if key == "ITL" else avg
        lines.append(f"│{key}│total│{avg}│1│{p99}│2│3│4│{p99}│120│")
    common = {"Benchmark Duration": f"{duration_ms} ms", "Total Requests": 120,
              "Success Requests": 120, "Failed Requests": 0, "Concurrency": 31,
              "Max Concurrency": 32, "Total Input Tokens": 7812000, "Total Generated Tokens": 61440,
              "Request Throughput": 0.1, "Input Token Throughput": 7000, "Output Token Throughput": 60}
    lines.extend(f"│{key}│total│{value}│" for key, value in common.items())
    return "\n".join(lines)


def _spec(mean, accepted, drafted, percent):
    return (f"{mean}, Accepted throughput: 25.0 tokens/s, Drafted throughput: 39.9 tokens/s, "
            f"Accepted: {accepted} tokens, Drafted: {drafted} tokens, "
            f"Per-position acceptance rate: 1.0, 0.5, 0.0, Avg Draft acceptance rate: {percent}%")


@pytest.fixture(scope="module")
def evidence():
    a = _log(101, "02", [(1000, 7, 1, 0, 3.7), (100, 10, 27, 5, 99.7), (0, 0, 27, 3, 98),
                         (0, 30, 20, 0, 80), (0, 40, 8, 0, 30), (0, 50, 0, 0, 0)],
             {1: _spec(2.5, 3, 6, 50), 2: _spec(3, 2, 3, 66.7),
              3: "2.88, Accepted throughput: 25.0 tokens/s, Drafted throughput: 39.9"},
             2467127.5737, "28,077", 2503.8, 440392.9, 13445.1)
    b = _log(102, "03", [(1000, 7, 1, 0, 8.4), (120, 25, 12, 20, 98.2),
                         (0, 20, 11, 15, 93), (0, 10, 5, 0, 43), (0, 0, 0, 0, 0)],
             {1: _spec(2, 1, 3, 33.3), 2: _spec(3, 6, 9, 66.7), 3: None},
             1342443.7259, "15,010", 1374.95, 105551.4, 2873.1)
    raw = f"{a}\n下面是原生的服务日志\n{b}\n".encode()
    return parse_evidence(raw, "synthetic/64k-parser")


def test_all_supplied_engine_rows_are_parsed_without_pid_or_clock_mixing(evidence):
    a, b = (evidence["runs"][v] for v in ("oscar", "native"))
    assert (a["pid"], b["pid"]) == (101, 102)
    assert (len(a["engine"]), len(b["engine"])) == (6, 5)
    assert a["engine"][0][1] == "02:00:00"
    assert a["engine"][-1][1] == "02:00:50"
    assert b["engine"][0][1] == "03:00:00"
    assert b["engine"][-1][1] == "03:00:40"
    assert a["server_summary"]["server_clock"]["interval_seconds_histogram"] == {10: 5}
    assert b["server_summary"]["server_clock"]["interval_seconds_histogram"] == {10: 4}


def test_truncated_records_preserve_known_fields_and_do_not_invent_counts(evidence):
    a, b = (evidence["runs"][v] for v in ("oscar", "native"))
    partial = next(r for r in a["spec"] if r[1] == "02:00:30")
    assert partial == [7, "02:00:30", 2.88, 25.0, 39.9, None, None, None, None]
    assert b["fragments"][0]["line"] == 40
    assert b["fragments"][0]["preceding_engine_time"] == "03:00:30"
    assert not any(r[1] == "03:00:30" for r in b["spec"])
    assert (len(a["spec"]), len(b["spec"])) == (3, 2)


def test_client_tables_and_warmup_have_separate_time_denominators(evidence):
    a, b = (evidence["runs"][v]["client"] for v in ("oscar", "native"))
    for run in (a, b):
        assert len(run["performance"]) == 7
        assert len(run["common"]) == 11
        assert run["common"]["Total Input Tokens"]["value"] == 7812000
        assert run["common"]["Total Generated Tokens"]["value"] == 61440
        assert run["common"]["Success Requests"]["value"] == 120
        assert run["common"]["Failed Requests"]["value"] == 0
        assert run["concurrency"] == 32
        assert run["warmup_counts"] == {"total": 1, "success": 1, "failed": 0}
    assert a["benchmark_duration_s"] == pytest.approx(2467.1275737)
    assert b["benchmark_duration_s"] == pytest.approx(1342.4437259)
    assert (a["warmup_elapsed_s"], b["warmup_elapsed_s"]) == (28.077, 15.01)
    assert (a["api_task_elapsed_s"], b["api_task_elapsed_s"]) == (2503.8, 1374.95)
    assert a["benchmark_duration_s"] != a["dispatch_to_api_end_s"]


def test_client_latency_decomposition_respects_fixed_512_output_tokens(evidence):
    a, b = (evidence["runs"][v]["client"] for v in ("oscar", "native"))
    assert a["mean_after_first_token_s"] == pytest.approx(440.3929)
    assert b["mean_after_first_token_s"] == pytest.approx(105.5514)
    assert a["mean_tpot_from_mean_latencies_ms"] == pytest.approx(861.8, abs=.05)
    assert b["mean_tpot_from_mean_latencies_ms"] == pytest.approx(206.6, abs=.05)
    assert a["performance"]["ITL"]["p99"] == 13445.1
    assert b["performance"]["ITL"]["p99"] == 2873.1
    assert evidence["comparison"]["same_workload"]


def test_spec_totals_use_counts_rather_than_unweighted_percentage_means(evidence):
    a, b = (evidence["runs"][v]["server_summary"]["speculative_complete_logged_windows"]
            for v in ("oscar", "native"))
    assert (a["accepted_tokens"], a["drafted_tokens"], a["drafts_if_three_tokens_each"]) == (5, 9, 3)
    assert (b["accepted_tokens"], b["drafted_tokens"], b["drafts_if_three_tokens_each"]) == (7, 12, 4)
    assert a["accepted_over_drafted"] == pytest.approx(5 / 9)
    assert b["accepted_over_drafted"] == pytest.approx(7 / 12)
    assert a["fixed_three_draft_inference_matches_every_rounded_mean"]
    assert b["fixed_three_draft_inference_matches_every_rounded_mean"]


def test_observed_capacity_and_zero_counters_do_not_invent_memory_or_phases(evidence):
    a, b = (evidence["runs"][v]["server_summary"] for v in ("oscar", "native"))
    assert (a["peak_running"], b["peak_running"]) == (27, 12)
    assert (a["peak_kv_usage_pct"], b["peak_kv_usage_pct"]) == (99.7, 98.2)
    assert a["both_reported_throughputs_zero_while_running"]["sample_count"] == 1
    assert b["both_reported_throughputs_zero_while_running"]["sample_count"] == 0
    for run in (a, b):
        assert run["absolute_kv_bytes"] is None
        assert run["preemptions"]["count"] is None
        assert "pure_decode" not in run["sample_groups_not_device_phases"]


def test_server_counter_integration_does_not_use_client_duration(evidence):
    a, b = (evidence["runs"][v]["server_summary"] for v in ("oscar", "native"))
    assert a["approx_counter_integrals_after_first_engine_sample"]["generation_tokens"] == pytest.approx(1300)
    assert b["approx_counter_integrals_after_first_engine_sample"]["generation_tokens"] == pytest.approx(550)
    assert a["queue_drain"]["sampled_waiting_zero_to_running_zero_s"] == 20
    assert b["queue_drain"]["sampled_waiting_zero_to_running_zero_s"] == 10


def test_conditional_warmup_pool_bounds_include_the_reference_null_block(evidence):
    inference = evidence["conditional_single_request_warmup_pool_inference"]
    assert inference["status"] == "conditional_inference_not_measured_pool_size"
    a, b = inference["oscar"], inference["native"]
    assert (a["engine_line"], b["engine_line"]) == (1, 34)
    assert a["cases"][0]["usable_pool_blocks_range"] == [960, 986]
    assert a["union_configured_num_gpu_blocks_range"] == [961, 987]
    assert b["cases"][0]["configured_num_gpu_blocks_range"] == [1149, 1162]
    assert b["cases"][1]["configured_num_gpu_blocks_range"] == [1161, 1174]
    assert b["union_configured_num_gpu_blocks_range"] == [1149, 1174]
    for run in (a, b):
        for case in run["cases"]:
            lo, hi = case["configured_num_gpu_blocks_range"]
            used, pct = case["assumed_request_used_blocks_excluding_null"], case["displayed_usage_pct"]
            for n in (lo, hi):
                assert "%.1f" % (100 * (1 - (n - 1 - used) / (n - 1))) == format(pct, ".1f")
            for n in (lo - 1, hi + 1):
                assert "%.1f" % (100 * (1 - (n - 1 - used) / (n - 1))) != format(pct, ".1f")
    # Reference subtraction is material at the 3.75% mathematical tie.
    assert "%.1f" % (100 * (1 - 924 / 960)) == "3.7"
    assert "%.1f" % (100 * 36 / 960) == "3.8"
