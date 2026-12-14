"""Regression checks for sampled log accounting; archive #137/#152/#155."""

from pathlib import Path

import pytest

from tools.analyze_service_log import analyze
from tools.whole_run_model import (
    counterfactual, model, previous_projection_backtest, required_fraction,
)


REPORTS = Path(__file__).resolve().parents[1] / "reports"


@pytest.fixture
def traces():
    # Both files are versioned. The shorter excerpt tests unequal windows,
    # not a native-vs-OSCAR performance comparison.
    long_run = analyze(REPORTS / "target_striped_probe_and_longbench_20260930.txt")
    excerpt = analyze(REPORTS / "target_stable_apc_off_recurrence_20261015.txt")
    return long_run, excerpt


def test_real_log_mtp_accounting_and_unequal_windows(traces):
    long_run, excerpt = traces
    for trace, samples, span, drafted, residual, tail in (
        (long_run, 90, 891, 99015, -24.0, 5),
        (excerpt, 11, 100, 7338, -7.0, 0),
    ):
        group = trace["groups"]["all"]
        assert group["samples"] == samples
        assert trace["spans"]["sample_timestamp_span_seconds"] == span
        assert group["drafted_tokens_spec_sum"] == drafted
        assert "first EngineCoreOutput" in trace["prompt_accounting"]
        assert group["generation_rate_minus_mtp_count"] == residual
        assert trace["groups"]["after_last_prompt_until_last_active"]["samples"] == tail


def test_two_anchors_do_not_identify_speedup_share(traces):
    long_run, excerpt = traces
    result = model(long_run, excerpt)
    assert result["prediction_status"] == "not_supported"
    assert "prefill" in result["prompt_timing_caveat"]
    assert "if_prefill_only_fraction_of_prompt_visible_time_required" not in result
    simplex = result["conditional_additive_simplex"]
    assert simplex["valid_as_actual_component_attribution"] is False
    low, high = simplex["candidate_specific_residual_seconds_range"]
    assert low < 360 <= high
    assert result["reported_counter_ratios_candidate_div_native"]["mtp_verification_rounds"] == pytest.approx(99015 / 7338)
    assert result["anchor_matches_sample_span"] is False
    assert required_fraction(840, 480, 2) == pytest.approx(6 / 7)
    assert required_fraction(840, 480, 1.5) > 1
    assert counterfactual(840, 0, 2) == 840
    assert counterfactual(840, 1, 2) == 420
    with pytest.raises(ValueError):
        counterfactual(840, 1.1, 2)


def test_previous_simulator_projection_is_falsified_not_reused_as_a_profile():
    result = previous_projection_backtest(960, 840, 2.0954974660993666)
    assert result["observed_whole_run_speedup"] == pytest.approx(8 / 7)
    assert result["rejected_naive_whole_run_prediction_seconds"] < 480
    assert result["naive_prediction_error_seconds"] > 380
    assert result["conditional_effective_affected_share"] == pytest.approx(0.2391034139)
    assert result["conditional_share_is_measured"] is False
    assert result["transfer_share_to_next_candidate"] is False
