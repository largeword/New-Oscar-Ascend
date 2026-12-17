import json

import pytest

from tools import probe_c16_current as probe


def test_plan_is_offline_and_covers_all_masks(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["probe", "--plan", "--config", "/not-used"])
    probe.main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["masks"][0] == 63
    assert sorted(plan["masks"]) == list(range(63, 512, 64))
    assert len(plan["cases"]) == len(set(plan["cases"])) == 12
    assert plan["operator"] == "attention_cv_official_pipeline_cluster16_out"
    for spec, _ in probe.cases():
        spec.validate()


def test_fixture_strides_offsets_and_faults():
    torch = pytest.importorskip("torch")
    for shape, fault in probe.cases():
        fixture = probe.inputs(torch, shape, fault)
        cpu = fixture["cpu"]
        if fault:
            key, row, value = fault
            bad = cpu[key][row, 0, 0]
            assert torch.isnan(bad) if value == "nan" else torch.isinf(bad)
        else:
            for key in ("ck", "cv"):
                assert cpu[key].is_contiguous()
                start = sum(shape.qlens[:-1])
                assert cpu[key].view(torch.int16)[start, -1, :6].tolist() == [0, -32768, 1, -32767, 127, -32641]


def test_bitwise_includes_zero_sign_and_nan_payload():
    torch = pytest.importorskip("torch")
    bits = torch.tensor([0, 0x7FC0], dtype=torch.int16)
    ref = {"partial": bits.view(torch.bfloat16)}
    probe.compare(torch, ref, {"partial": ref["partial"].clone()}, "same")
    for index, value in enumerate((-32768, 0x7FC1)):
        changed = bits.clone()
        changed[index] = value
        with pytest.raises(RuntimeError, match="partial byte"):
            probe.compare(torch, ref, {"partial": changed.view(torch.bfloat16)}, "different")


def test_fault_must_hit_expected_task_and_lane():
    torch = pytest.importorskip("torch")
    tasks = torch.zeros(3, 16, dtype=torch.long)
    tasks[:, 1] = 1
    tasks[:, 7] = torch.tensor([1, 2, 2])
    tasks[:, 8] = 96
    tasks[:, 3] = 96
    tasks[:, 4] = torch.tensor([369, 351, 369])
    fault = ("cv", 255, "inf")
    snapshot = {"tasks": tasks, "status": torch.tensor([[0, 0], [0, 0], [0, 2]])}
    probe.check_status(snapshot, fault)
    for i, j, status in ((0, 1, 2), (1, 1, 2), (2, 1, 0), (2, 0, 3)):
        mutated = snapshot["status"].clone()
        mutated[i, j] = status
        with pytest.raises(RuntimeError, match="error domain"):
            probe.check_status(dict(snapshot, status=mutated), fault)
