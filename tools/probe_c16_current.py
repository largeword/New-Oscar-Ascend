"""Opt-in 910B4 C16 current-KV bitwise comparison within one production build."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from oscar_ascend.ops.cv_dispatch import C16_PIPELINE_CV_OP
from . import probe_history_reuse as reuse
from . import probe_official_attention as gate

MASKS = (63, 127, 191, 319, 255, 383, 447, 511)
RAW = ("tasks", "partial", "lse", "status", "cluster_stats")
MERGED = ("pre_inverse", "output_lse", "merge_status", "inverse_result", "bf16", "final_lse", "final_status")


def cases():
    # Exercise both AIV lanes, nonzero request starts and strided ND2NZ.
    for heads, lengths in ((1, (337,)), (2, (15, 16, 17, 255, 256, 257, 529)), (4, (17, 513))):
        yield reuse.Shape(f"hk{heads}", lengths, (96,) * len(lengths), 256, heads, 1,
                          True, recent_tokens=16, padded_tokens=sum(lengths) + 1), None
    # Return to slot zero while a third full tile is still eligible.
    yield reuse.Shape("split3", (17, 2311), (96, 128), 256, 1, 3, True,
                      recent_tokens=16, padded_tokens=2329), None
    for key in ("ck", "cv"):
        for row in (255, 256):
            for value in ("nan", "inf"):
                name = f"{key}_{row}_{value}"
                yield reuse.Shape(name, (273,), (96,), 256, 1, 1, False, recent_tokens=16), (key, row, value)


def inputs(torch, shape, fault):
    from .official_fixture import make_fixture

    fixture = make_fixture(torch, shape)
    if fault:
        key, row, value = fault
        fixture["cpu"][key][row, 0, 0] = float(value)
    else:
        # Preserve BF16 sign and subnormal bits during test construction.
        bits = torch.tensor([0, -32768, 1, -32767, 127, -32641], dtype=torch.int16)
        start = sum(shape.qlens[:-1])
        for key in ("ck", "cv"):
            fixture["cpu"][key].view(torch.int16)[start, -1, :len(bits)] = bits
    return fixture


def compare(torch, expected, actual, label):
    for name, reference in expected.items():
        candidate = actual[name]
        if candidate.shape != reference.shape or candidate.dtype != reference.dtype:
            raise RuntimeError(f"{label} {name} shape or dtype mismatch")
        left, right = (t.contiguous().view(torch.uint8).flatten() for t in (reference, candidate))
        if not torch.equal(left, right):
            offset = int((left != right).to(torch.uint8).argmax())
            raise RuntimeError(f"{label} {name} byte {offset} expected {int(left[offset])} got {int(right[offset])}")


def check_status(snapshot, fault):
    status = snapshot["status"]
    if not fault:
        for key in ("status", "merge_status", "final_status"):
            if snapshot[key].ne(0).any():
                raise RuntimeError(f"healthy input has nonzero {key}")
        return
    _, row, _ = fault
    tasks = snapshot["tasks"]
    live = (tasks[:, 1] > 0) & (tasks[:, 7] == 2)
    begin = tasks[:, 3] - tasks[:, 8]
    end = tasks[:, 4] - tasks[:, 8]
    hit = live & (begin <= row) & (row < end)
    # The owning lane must catch the invalid KV row. A poisoned QK score
    # may also be caught in the other lane. Compare both against mask 63.
    lane = (row % 32) // 16
    if (not hit.any() or status[hit, lane].ne(2).any() or status[~hit].ne(0).any()
            or ((status != 0) & (status != 2)).any()):
        raise RuntimeError(f"{fault} invalid error domain")


def check_padding(torch, snapshot, fixture):
    dead = fixture["cpu"]["slots"] < 0
    for name in ("partial", "pre_inverse", "inverse_result", "bf16"):
        padded = snapshot[name].reshape(len(dead), -1)[dead]
        if padded.view(torch.uint8).ne(0).any():
            raise RuntimeError(f"{name} padding must be positive zero")
    for name in ("lse", "output_lse", "final_lse"):
        if not torch.isneginf(snapshot[name].reshape(len(dead), -1)[dead]).all():
            raise RuntimeError(f"{name} padding must be negative infinity")


def run_case(torch, ops, device, cores, shape, fault, masks):
    fixture = inputs(torch, shape, fault)
    tensors = {name: value.to(device) for name, value in fixture["cpu"].items()}
    buffers = gate.allocate(torch, fixture, device, cores, "c16")
    gate.prepare(torch, ops, tensors, fixture, buffers)
    original_tasks = buffers["tasks"].cpu()
    reference = None
    for mask in masks:
        label = f"{shape.name} mask={mask}"
        print("checking", label, flush=True)
        gate.poison(torch, buffers)
        gate.launch(ops, "c16", tensors, fixture, buffers, cores, dequant_mode=0,
                    merge=not fault, operator=C16_PIPELINE_CV_OP, optimization_mask=mask,
                    merge_bf16_output=True, lazy_acc_init=True)
        torch.npu.synchronize()
        snapshot = {key: buffers[key].cpu() for key in (RAW if fault else RAW + MERGED)}
        compare(torch, {"tasks": original_tasks}, snapshot, label)
        check_status(snapshot, fault)
        if not fault:
            check_padding(torch, snapshot, fixture)
        if reference is None:
            reference = snapshot
        else:
            compare(torch, reference, snapshot, label)
    print(shape.name, "bitwise passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=gate.ROOT / "configs/target.json")
    parser.add_argument("--mask", type=int, choices=MASKS[1:], help="compare just this mask with 63")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    masks = (63, args.mask) if args.mask else MASKS
    print(json.dumps(dict(operator=C16_PIPELINE_CV_OP, masks=masks, cases=[s.name for s, _ in cases()])))
    if args.plan:
        return
    config = json.loads(args.config.read_text())
    reuse._active_device(config)
    torch = gate.require_real_npu()
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    from .build_ops import normalize_soc
    from oscar_ascend.ops.loader import validate_build_artifacts, require_capabilities
    if normalize_soc(torch.npu.get_device_name(0)) != config["soc_version"]:
        raise RuntimeError("unexpected target SoC")
    manifest = validate_build_artifacts()
    require_capabilities({C16_PIPELINE_CV_OP, gate.PREPARE, "merge_lse_bf16_out",
                          "copy_validate_current_out", "status_guard"})
    cores = reuse._core_count(torch, config)
    print(json.dumps(dict(signature=manifest["signature"], sha256=manifest["sha256"],
                          physical_device=config["devices"][0], cores=cores)), flush=True)
    for shape, fault in cases():
        run_case(torch, torch.ops.oscar_ascend_ops, torch.device("npu:0"), cores, shape, fault, masks)
    print("C16 current KV bitwise comparison PASSED")


if __name__ == "__main__":
    main()
