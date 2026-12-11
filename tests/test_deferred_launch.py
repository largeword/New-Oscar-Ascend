"""Migration of saved targets and launch commands from the whole-request staging branch."""
import json
from pathlib import Path

import pytest

from tools import deploy, install_serve, observe_serve, target_cli
from tools.serving_variants import variant_config


TARGET = Path(__file__).resolve().parents[1] / "configs/target.json"
LEGACY_KEY = "oscar_prefill_kv_quant"
MIGRATION = "whole-request deferred KV quantization has been removed"


def saved_target(tmp_path, mode):
    config = json.loads(TARGET.read_text())
    config["additional_config"][LEGACY_KEY] = mode
    path = tmp_path / "old-effective-target.json"
    path.write_text(json.dumps(config))
    return path


@pytest.mark.parametrize("entry", [install_serve.main, observe_serve.main, deploy.main])
def test_immediate_alias_preserves_candidate_argv(entry, tmp_path, capsys):
    args = ["--plan"]
    assert entry(args) == 0
    default_plan = json.loads(capsys.readouterr().out)
    path = saved_target(tmp_path, "immediate")
    assert entry([*args, "--config", str(path), "--prefill-kv-quant", "immediate"]) == 0
    alias_plan = json.loads(capsys.readouterr().out)
    alias = alias_plan["vllm_argv"]
    assert alias == default_plan["vllm_argv"]
    assert LEGACY_KEY not in json.loads(alias[alias.index("--additional-config") + 1])
    if entry is not deploy.main:  # Full deploy emits the runtime summary in its nested observation phase.
        assert default_plan["runtime_selection"] == alias_plan["runtime_selection"]
        assert alias_plan["runtime_selection"]["prefill_kv_write_timing"] == "after_layer_attention_each_step"


@pytest.mark.parametrize("entry", [install_serve.main, observe_serve.main, deploy.main])
def test_removed_cli_reports_migration_before_startup(entry, capsys):
    with pytest.raises(SystemExit) as exc:
        entry(["--variant", "candidate", "--prefill-kv-quant", "deferred"])
    assert exc.value.code == 2
    assert MIGRATION in capsys.readouterr().err


@pytest.mark.parametrize("variant", [None, "candidate", "baseline", "native"])
def test_saved_deferred_cannot_be_overridden(tmp_path, variant):
    config = json.loads(saved_target(tmp_path, "deferred").read_text())
    with pytest.raises(ValueError, match=MIGRATION):
        variant_config(config, variant, prefill_kv_quant="immediate")


@pytest.mark.parametrize(("entry", "options"), [
    (install_serve.main, []),
    (deploy.main, ["--only", "build-ops"]),
    (target_cli.main, []),
    (target_cli.main, ["--print-command"]),
])
def test_saved_deferred_fails_before_model_or_devices(entry, options, tmp_path):
    path = saved_target(tmp_path, "deferred")
    args = ["--config", str(path), *options]
    if entry is not target_cli.main:
        args += ["--log-dir", str(tmp_path / "logs")]
    with pytest.raises(ValueError, match=MIGRATION):
        entry(args)


def test_live_observer_rejects_saved_deferred_at_config_phase(tmp_path):
    path = saved_target(tmp_path, "deferred")
    logs = tmp_path / "observe"
    assert observe_serve.main(["--variant", "candidate", "--config", str(path), "--log-dir", str(logs)]) == 1
    status = json.loads((logs / "status.json").read_text())
    assert status["failed_phase"] == "config"
    assert MIGRATION in status["error"]


def test_saved_immediate_normalized_before_target_service(tmp_path, monkeypatch):
    path = saved_target(tmp_path, "immediate")
    source = json.loads(path.read_text())
    default = json.loads(TARGET.read_text())

    def check_service(config, effective, argv, *, native):
        assert config == json.loads(effective.read_text())
        assert LEGACY_KEY not in config["additional_config"]
        assert argv == target_cli.serve_argv(default)
        return 0

    original_apply = target_cli.apply_model_options
    monkeypatch.setattr(target_cli, "apply_model_options", lambda cfg, args=None, **kw: original_apply(cfg, args))
    monkeypatch.setattr(target_cli, "_run_service", check_service)
    assert target_cli.main(["--config", str(path)]) == 0
    assert source == json.loads(path.read_text())
    assert target_cli.serve_argv(source) == target_cli.serve_argv(default)
    env = target_cli.target_env(default, {"OSCAR_PREFILL_KV_QUANT": "deferred"})
    assert "OSCAR_PREFILL_KV_QUANT" not in env
