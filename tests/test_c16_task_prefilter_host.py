"""Archive #148/#169/#172/#175. Compare only the real C16 pipeline scalar."""
import json

import pytest

from oscar_ascend.ops.cv_dispatch import (
    C16_PIPELINE_CV_OP, CLUSTER_PERF_FLAGS, CLUSTER_PIPELINE_FLAGS, OFFICIAL_FUSION_FLAGS,
    cluster_optimization_mask,
)
from oscar_ascend.runtime import AscendRuntimeProvider, OscarReadinessError
from tools import deploy, install_serve, observe_serve, probe_official_attention, profile_kernel_breakdown
from tools.phase import PhaseResult
from tools.serving_variants import variant_config


DISABLE = "--disable-c16-task-prefilter"
FLAG = "experimental_c16_task_prefilter"


@pytest.mark.parametrize("disabled", [False, True])
def test_install_effective_config_and_single_log(disabled, tmp_path, monkeypatch, capsys):
    from test_install_serve import config_file

    target = config_file(tmp_path)
    logs = tmp_path / "run"
    expected = not disabled
    mask = 31 if expected else 15

    def phase(name, command, *, env, **kwargs):
        assert json.loads((logs / "effective-target.json").read_text())[FLAG] is expected
        assert env["OSCAR_TARGET_CONFIG"] == str(logs / "effective-target.json")
        return PhaseResult(name, command, 0, 0.0, False, False, name, True)

    monkeypatch.setattr(install_serve, "run_phase", phase)
    args = ["--config", str(target), "--log-dir", str(logs), "--attention-opts", "none"]
    assert install_serve.main(args + ([DISABLE] if disabled else [])) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line for line in lines if "C16_TASK_PREFILTER" in line] == [
        f"[oscar] C16_TASK_PREFILTER enabled={int(expected)} mask={mask}"]


@pytest.mark.parametrize("launcher", [install_serve, observe_serve])
def test_only_prefilter_changes_in_plan(launcher, capsys):
    def launch(options):
        assert launcher.main(["--plan", "--variant", "candidate", *options]) == 0
        return json.loads(capsys.readouterr().out)

    on, off = launch([]), launch([DISABLE])
    assert on["vllm_argv"] == off["vllm_argv"]
    for plan, enabled in [(on, True), (off, False)]:
        summary = plan["runtime_selection"]
        assert summary["cluster_optimization_mask"] == 15
        assert summary.pop("c16_optimization_mask") == (31 if enabled else 15)
        assert summary["optimizations"].pop("c16_task_prefilter") is enabled
    assert on["runtime_selection"] == off["runtime_selection"]


@pytest.mark.parametrize("mode", ["normal", "detailed"])
def test_profile_wrapper_forwards_cli(mode, capsys):
    assert profile_kernel_breakdown.main(["--plan", "--mode", mode, DISABLE]) == 0
    assert json.loads(capsys.readouterr().out)["install_args"] == [DISABLE]


@pytest.mark.parametrize("disabled", [False, True])
def test_probe_child_reselects_same_preset_and_validates_mask(disabled, capsys):
    from test_probe_official_attention import candidate_receipt

    assert deploy.main(["--plan", *([DISABLE] if disabled else [])]) == 0
    gate, command = json.loads(capsys.readouterr().out)["stages"][0]
    assert gate == "bf16-correctness-gates"
    assert (DISABLE in command) is disabled
    config = variant_config({}, "candidate", disable_c16_task_prefilter=disabled)
    report = candidate_receipt(config)
    assert probe_official_attention.validate_evidence(report, config) == []
    row = next(row for row in report["cases"] if row["family"] == "c16")
    row["optimization_mask"] ^= 16
    assert row["case"] + ".attention_bundle" in probe_official_attention.validate_evidence(report, config)


@pytest.mark.parametrize("variant", [None, "baseline", "native"])
def test_explicit_disable_requires_candidate(variant):
    with pytest.raises(ValueError, match=DISABLE):
        variant_config({}, variant, disable_c16_task_prefilter=True)


@pytest.mark.parametrize("invalid", [{FLAG: 1}, {FLAG: "true"}, {"experimental_cluster_lazy_acc_init": False}])
def test_invalid_config_rejected_by_launcher_and_worker(invalid):
    config = {**variant_config({}, "candidate"), **invalid}
    with pytest.raises(ValueError, match=FLAG):
        variant_config(config, None)
    with pytest.raises(OscarReadinessError, match=FLAG):
        AscendRuntimeProvider(config)


@pytest.mark.parametrize("mask", range(16))
def test_pipeline_bit_never_leaks_to_other_kernels(mask):
    config = variant_config({}, "candidate")
    config.update({flag: bool(mask & bit) for flag, bit in CLUSTER_PERF_FLAGS.items()})
    assert cluster_optimization_mask(config, C16_PIPELINE_CV_OP) == mask + 16
    for operator in (None, "attention_cv_official_perf_cluster16_out", "attention_cv_official_pipeline_cluster4_out",
                     "attention_cv_official_resident_cluster4_out", "attention_cv_official_decode_out",
                     "attention_cv_official_decode_q1_out"):
        assert cluster_optimization_mask(config, operator) == mask


@pytest.mark.parametrize("disabled", [True, False])
@pytest.mark.parametrize("tokens,operator", [(8192, C16_PIPELINE_CV_OP),
                                             (256, "attention_cv_official_resident_cluster4_out")])
def test_candidate_scalar_reaches_forward(disabled, tokens, operator):
    from test_runtime import test_forward_dispatches_native_draft_strides_and_int32_slots_in_order as forward

    config = variant_config({}, "candidate", disable_c16_task_prefilter=disabled)
    bundle = {flag: config[flag] for flag in (*CLUSTER_PERF_FLAGS, *CLUSTER_PIPELINE_FLAGS, *OFFICIAL_FUSION_FLAGS)}
    forward(tokens, 1, 1, tokens, 16, False, True, True, True, _bf16_expected=operator,
            _aligned=True, _official=True, _bundle=bundle)
