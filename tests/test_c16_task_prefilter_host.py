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


PREFILTER = "--disable-c16-task-prefilter"
EARLY_PV = "--disable-c16-early-pv"
SWITCHES = pytest.mark.parametrize("options,mask", [
    ([], 63), ([EARLY_PV], 31), ([PREFILTER], 47), ([PREFILTER, EARLY_PV], 15),
])


def candidate(options):
    return variant_config({}, "candidate", disable_c16_task_prefilter=PREFILTER in options,
                          disable_c16_early_pv=EARLY_PV in options)


@SWITCHES
def test_install_effective_config_and_single_log(options, mask, tmp_path, monkeypatch, capsys):
    from test_install_serve import config_file

    target = config_file(tmp_path)
    logs = tmp_path / "run"

    def phase(name, command, *, env, **kwargs):
        config = json.loads((logs / "effective-target.json").read_text())
        assert config["experimental_c16_task_prefilter"] is bool(mask & 16)
        assert config["experimental_c16_early_pv"] is bool(mask & 32)
        assert env["OSCAR_TARGET_CONFIG"] == str(logs / "effective-target.json")
        return PhaseResult(name, command, 0, 0.0, False, False, name, True)

    monkeypatch.setattr(install_serve, "run_phase", phase)
    args = ["--config", str(target), "--log-dir", str(logs), "--attention-opts", "none"]
    assert install_serve.main(args + options) == 0
    lines = capsys.readouterr().out.splitlines()
    for name, bit in (("C16_TASK_PREFILTER", 16), ("C16_EARLY_PV", 32)):
        assert [line for line in lines if name in line] == [
            f"[oscar] {name} enabled={int(bool(mask & bit))} mask={mask}"]


@pytest.mark.parametrize("launcher", [install_serve, observe_serve])
@SWITCHES
def test_only_c16_flags_change_in_plan(launcher, options, mask, capsys):
    def launch(args, expected):
        assert launcher.main(["--plan", "--variant", "candidate", "--current-fia", "b",
                              "--attention-opts", "3,4", *args]) == 0
        plan = json.loads(capsys.readouterr().out)
        summary = plan["runtime_selection"]
        assert summary["cluster_optimization_mask"] == 15
        assert summary.pop("c16_optimization_mask") == expected
        assert summary["optimizations"].pop("c16_task_prefilter") is bool(expected & 16)
        assert summary["optimizations"].pop("c16_early_pv") is bool(expected & 32)
        return plan["vllm_argv"], summary

    assert launch(options, mask) == launch([], 63)


@pytest.mark.parametrize("mode", ["normal", "detailed"])
def test_profile_wrapper_forwards_cli(mode, capsys):
    assert profile_kernel_breakdown.main(["--plan", "--mode", mode, PREFILTER, EARLY_PV]) == 0
    assert json.loads(capsys.readouterr().out)["install_args"] == [PREFILTER, EARLY_PV]


@SWITCHES
def test_probe_child_reselects_same_preset_and_validates_mask(options, mask, capsys):
    from test_probe_official_attention import candidate_receipt

    assert deploy.main(["--plan", *options]) == 0
    gate, command = json.loads(capsys.readouterr().out)["stages"][0]
    assert gate == "bf16-correctness-gates"
    for option in (PREFILTER, EARLY_PV):
        assert command.count(option) == options.count(option)
    config = candidate(options)
    report = candidate_receipt(config)
    assert probe_official_attention.validate_evidence(report, config) == []
    row = next(row for row in report["cases"] if row["family"] == "c16")
    assert row["optimization_mask"] == mask
    for bit in (16, 32):
        row["optimization_mask"] = mask ^ bit
        assert row["case"] + ".attention_bundle" in probe_official_attention.validate_evidence(report, config)


@pytest.mark.parametrize("variant", [None, "baseline", "native"])
@pytest.mark.parametrize("option", [PREFILTER, EARLY_PV])
def test_explicit_disable_requires_candidate(variant, option):
    kwarg = option[2:].replace("-", "_")
    with pytest.raises(ValueError, match=option):
        variant_config({}, variant, **{kwarg: True})
    with pytest.raises(ValueError, match=kwarg):
        variant_config({}, "candidate", **{kwarg: 1})


@pytest.mark.parametrize("flag", ["experimental_c16_task_prefilter", "experimental_c16_early_pv"])
@pytest.mark.parametrize("invalid", [1, "true", True])
def test_invalid_config_rejected_by_launcher_and_worker(flag, invalid):
    config = candidate([PREFILTER, EARLY_PV])
    config.update({flag: invalid, "experimental_cluster_lazy_acc_init": False})
    with pytest.raises(ValueError, match=flag):
        variant_config(config, None)
    with pytest.raises(OscarReadinessError, match=flag):
        AscendRuntimeProvider(config)


@pytest.mark.parametrize("shared", range(16))
@SWITCHES
def test_pipeline_bits_never_leak_to_other_kernels(shared, options, mask):
    config = candidate(options)
    config.update({flag: bool(shared & bit) for flag, bit in CLUSTER_PERF_FLAGS.items()})
    assert cluster_optimization_mask(config, C16_PIPELINE_CV_OP) == shared | (mask & 48)
    for operator in (None, "attention_cv_official_perf_cluster16_out", "attention_cv_official_pipeline_cluster4_out",
                     "attention_cv_official_resident_cluster4_out", "attention_cv_official_decode_out",
                     "attention_cv_official_decode_q1_out"):
        assert cluster_optimization_mask(config, operator) == shared


@SWITCHES
@pytest.mark.parametrize("tokens,operator", [(8192, C16_PIPELINE_CV_OP),
                                             (256, "attention_cv_official_resident_cluster4_out")])
def test_candidate_scalar_reaches_forward(options, mask, tokens, operator):
    from test_runtime import test_forward_dispatches_native_draft_strides_and_int32_slots_in_order as forward

    config = candidate(options)
    bundle = {flag: config[flag] for flag in (*CLUSTER_PERF_FLAGS, *CLUSTER_PIPELINE_FLAGS, *OFFICIAL_FUSION_FLAGS)}
    assert cluster_optimization_mask(bundle, operator) == (mask if operator == C16_PIPELINE_CV_OP else 15)
    forward(tokens, 1, 1, tokens, 16, False, True, True, True, _bf16_expected=operator,
            _aligned=True, _official=True, _bundle=bundle)
