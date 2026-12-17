"""Compare official reader outputs byte for byte with a 0.30 Git baseline.

Uses the existing CANN CPU-debug fixture and its independent oracle. Build
both trees with their own headers, including attention_aligned_unpack.h.
For serving C16, exercise prefilter, early PV and all eight current K/V
combinations on the same port binary. Use --baseline d18426f for mask 63.
No service, device access, modification of a checkout, or timing experiment.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
from threading import Event

from oscar_ascend.ops.cv_dispatch import C16_PIPELINE_FLAGS
from tools.cpu_debug_budget import check_budget, headroom, run_checked
from tools.startup_threads import resolve_workers

ROOT = Path(__file__).resolve().parents[1]
BASE = "6817f82cad1329903774933c6bfb8c3a76a2044f"
EXPERIMENT = Path("csrc/experiments/official_math_20261021")
PIPELINE = Path("csrc/experiments/cluster_pipeline_20261113")
CASES = ("q4:0", "q4:0:full", "q4:1", "q4:0:fault", "q1:0", "q1:1",
         "q1:0:full", "q1:1:full", "q1:1:fault", "c4:0", "c4:1:fault", "c16:0", "c16:1:fault",
         "c4:0:serving", "c16:0:serving", "c16:0:fault:serving",
         "c16:0:hk2:serving", "c16:0:two:serving", "c16:1:multi:serving", "c16:1:multi:fault:serving")


def c16_geometry(case):
    if "hk2" in case.split(":"):
        # The two heads exercise different starting addresses, both with
        # ND row stride 512. The final five query groups also cover KV tails.
        return dict(context=96, clusters=1, cores=2, corrupt_position=80, kv_heads=2)
    # One C16 cluster owns 16 * 21 tokens at GQA6. Use one core for two
    # consecutive clusters so the same flag bank must be reusable at exit.
    if "two" in case.split(":"):
        return dict(context=576, clusters=2, cores=1, corrupt_position=80)
    if "multi" in case.split(":"):
        # Two KV256 rounds plus 64 rows. Corrupt lane 1 in the last round.
        return dict(context=640, clusters=1, cores=2, corrupt_position=592)
    return dict(context=96, clusters=1, cores=2, corrupt_position=80)


def build(root, sdk, arm, cases, baseline=BASE):
    files = [EXPERIMENT / name for name in ("probe.cpp", "cluster_probe.cpp", "CMakeLists.txt")]
    files.extend(Path("csrc/kernels") / f"{name}.cpp" for name in (
        "attention_cv_official_decode", "attention_cv_official_cluster4",
        "attention_cv_official_cluster16", "store_aligned_int2",
        "attention_official_tasks", "merge_lse"))
    serving = any(case.endswith(":serving") for case in cases)
    if serving:
        files.extend([PIPELINE / "CMakeLists.txt", PIPELINE / "tiling_probe.cpp"])
        files.extend(Path("csrc/kernels") / f"attention_cv_official_{kind}.cpp"
                     for kind in ("perf_cluster4", "perf_cluster16", "pipeline_cluster4",
                                  "pipeline_cluster16", "resident_cluster4"))
    for folder in ("csrc/kernels", "csrc/include"):
        files.extend(path.relative_to(ROOT) for path in sorted((ROOT / folder).glob("*.h")))
    hashes = {}
    for path in files:
        data = (subprocess.check_output(["git", "show", f"{baseline}:{path}"], cwd=ROOT)
                if arm == "base" else (ROOT / path).read_bytes())
        target = root / arm / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        hashes[str(path)] = hashlib.sha256(data).hexdigest()
    # Omit the SDK's large instruction traces. Both arms retain all operator
    # guards, fixture status checks and the final binary comparison below.
    include = sdk / f"{platform.machine()}-linux/asc/include"
    def compile_pair(project, folder, *targets):
        output = root / arm / folder
        run_checked(["cmake", "-S", root / arm / project, "-B", output,
                     "-DSOC_VERSION=ascend910b4", f"-DASCEND_HOME_PATH={sdk}",
                     "-DOSCAR_OFFICIAL_CPU_DEBUG=ON",
                     f"-DCMAKE_CXX_FLAGS=-DASCENDC_NPUCHK_OFF -I{include}"])
        run_checked(["cmake", "--build", output, "--parallel", str(resolve_workers()), *targets])
    if any(not case.endswith(":serving") for case in cases):
        compile_pair(EXPERIMENT, "functional")
    if serving:
        # This target links resident C4 and pipeline C16 in the same binary.
        compile_pair(PIPELINE, "serving", "--target", "oscar_cluster_pipeline_resident")
    return hashes


def c16_baseline_mask(variants):
    """Use the C16 features present in the control revision's candidate preset."""
    # Inspect the old preset without importing or executing historical code.
    preset = next(stmt.value for stmt in ast.parse(variants).body
                  if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Dict)
                  and any(isinstance(t, ast.Name) and t.id == "FEATURE_FLAGS" for t in stmt.targets))
    features = {item.value for item in preset.values if isinstance(item, ast.Constant)}
    mask = 15
    for key, bit in C16_PIPELINE_FLAGS.items():
        if key in features:
            mask |= bit
    return mask


def case_arms(case, base_mask=15):
    """Map each output directory to the build and its optional serving mask."""
    if case.startswith("c16:") and case.endswith(":serving"):
        return {"base": ("base", base_mask),
                "port_off": ("port", 15), "port_prefilter": ("port", 31),
                "port_early_pv": ("port", 47),
                **{f"port_mask_{mask}": ("port", mask) for mask in range(63, 511, 64)},
                "port": ("port", 511)}
    mask = 15 if case.endswith(":serving") else None
    return {"base": ("base", mask), "port": ("port", mask)}


def compare(directory, case):
    candidates = [arm for arm in case_arms(case) if arm != "base"]
    names = ["tasks", "partial", "lse", "status"]
    if case.startswith(("c4:", "c16:")):
        names.append("cluster_stats")
    if "fault" not in case.split(":"):
        names += ["output", "output_lse"]
    digests = {}
    for name in names:
        original = (directory / "base" / f"{name}.bin").read_bytes()
        for arm in candidates:
            current = (directory / arm / f"{name}.bin").read_bytes()
            if not original or original != current:
                raise ValueError(f"{directory.name} {arm} {name}: empty or non-identical results")
        digests[name] = hashlib.sha256(original).hexdigest()
    return digests


def check_c16_tasks(output, case="c16:0:serving"):
    # GQA6, split=1. The prepare kernel emits the same count per source.
    # A zero denotes a follower, while a negative count still needs handling.
    geometry = c16_geometry(case)
    context, members = geometry["context"], geometry["clusters"] * 16
    heads = geometry.get("kv_heads", 1)
    tasks = list(struct.iter_unpack("<16q", (output / "tasks.bin").read_bytes()))
    expected = ([21] * (3 * heads) + [0] * (60 * heads)) * members + [1] * (3 * heads) + [-1] * (3 * heads)
    if [task[1] for task in tasks] != expected:
        raise ValueError(f"{output}: C16 leader, follower, tail or padding coverage missing")
    for member in range(members + 1):
        token = member * 21
        count = 21 if member < members else 1
        for head in range(heads):
            idx = (token * heads + head) * 3
            leader = (token, count, head, 64, context, 0, 0, 0, context, 0, 0)
            if tasks[idx][:11] != leader:
                raise ValueError(f"{output}: C16 history range/ownership differs at token {token} head {head}")
            current = (token, count, head, context, context + token + count, 0, 2, 2, context, 0, 0)
            if tasks[idx + 2][:11] != current:
                raise ValueError(f"{output}: C16 current range/ownership differs at token {token} head {head}")


def check_c16_stats(output, case):
    # Counters come from the AIC after IsClusterMember. Task counts alone
    # would not catch a fallback to only independent single-query groups.
    geometry = c16_geometry(case)
    heads = geometry.get("kv_heads", 1)
    clusters = geometry["clusters"] * heads
    tiles = (geometry["context"] - 64 + 255) // 256
    stats = list(struct.iter_unpack("<8q", (output / "cluster_stats.bin").read_bytes()))
    expected = (clusters, 16 * clusters, heads, tiles * clusters, 15 * tiles * clusters,
                heads * tiles, 16 * clusters, clusters)
    if len(stats) != geometry["cores"] or tuple(map(sum, zip(*stats))) != expected:
        raise ValueError(f"{output}: C16 actual cluster/tile counters differ from {expected}")


def check_q1_tiles(inputs, output):
    # Confirm that the emitted tasks actually reach both branches. With
    # recent=8 the cut is 323, so [64,320) is full and [320,330) is partial.
    shape = tuple(map(int, (inputs / "shape.txt").read_text().split()))
    tasks = struct.iter_unpack("<16q", (output / "tasks.bin").read_bytes())
    history = sorted(t[:11] for t in tasks if t[1] > 0 and t[7] == 0)
    expected = [(0, 1, head, 64, 330, 0, 0, 0, 330, 0, 0) for head in range(2)]
    if shape[1:7] != (12, 2, 256, 330, 64, 8) or history != expected:
        raise ValueError(f"{output}: Q1 GQA6 full and partial tile coverage missing")


def prepare_inputs(root, case):
    import torch
    from csrc.experiments.official_math_20261021 import fixture

    family, mode, *extra = case.split(":")
    fault = "fault" in extra
    directory = root / case.replace(":", "-")
    inputs = directory / "input"
    if family in ("q4", "q1"):
        fixture.make_decode(inputs, family, fault)
        if extra == ["full"]:
            # A single fixture split covers a completely visible KV256
            # tile [64,320) followed by a tail. Serving splits do not change.
            shape = inputs / "shape.txt"
            fields = shape.read_text().split()
            fields[14] = "1"
            shape.write_text(" ".join(fields) + "\n")
            spec = inputs / "fixture.pt"
            data = torch.load(spec, weights_only=False)
            data["spec"].splits = 1
            torch.save(data, spec)
    else:
        geometry = c16_geometry(case) if family == "c16" else {}
        fixture.make_cluster(inputs, family, fault, **geometry)


def run_arm(root, case, arm, build_arm, mask, cancel=None):
    from csrc.experiments.official_math_20261021 import fixture

    family, mode, *extra = case.split(":")
    unit = "decode" if family in ("q4", "q1") else "clusters"
    directory = root / case.replace(":", "-")
    inputs = directory / "input"
    out = directory / arm
    out.mkdir()
    binary = root / build_arm / "functional" / f"oscar_official_{unit}_cpu"
    env = os.environ.copy()
    if mask is not None:
        binary = root / build_arm / "serving" / "oscar_cluster_pipeline_resident"
        env.update(OSCAR_TEST_OPT_MASK=str(mask), OSCAR_TEST_LAZY_ACC="1")
    cmd = [binary, family, inputs, out, mode]
    with (out / "cpu.log").open("w") as log:
        options = dict(cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, cancel=cancel)
        run_checked([*cmd, "prepare-only"], **options)
        if family == "c16" and mask is not None:
            check_c16_tasks(out, case)
        fixture.golden(inputs, out, int(mode))
        run_checked(cmd, **options)
    if family == "q1" and extra == ["full"]:
        check_q1_tiles(inputs, out)
    if family == "c16" and mask is not None:
        check_c16_stats(out, case)


def wave_width(case, requested, remaining):
    # Long C16 simulations have exceeded 9 GiB per actor in this SDK.
    # Estimate 12 GiB per actor for these cases. Shorter fixtures have
    # smaller histories. These estimates do not set OS allocation limits.
    long_cluster = case.startswith("c16:") and ("multi" in case or "two" in case or "hk2" in case)
    estimate = (36 if long_cluster else 12) * 1024**3
    if remaining < estimate:
        raise MemoryError(f"{case}: estimated working set exceeds remaining 80% memory budget")
    return min(requested, remaining // estimate)


def verify_cases(root, cases, base_mask, report, path, workers=2):
    for case in cases:
        check_budget()
        prepare_inputs(root, case)
        pending = list(case_arms(case, base_mask).items())
        while pending:
            remaining = headroom()
            count = wave_width(case, min(workers, len(pending)), remaining)
            print(f"{case} workers={count} available_budget_gib={remaining/1024**3:.1f}", flush=True)
            cancel = Event()
            with ThreadPoolExecutor(max_workers=count) as pool:
                try:
                    futures = [pool.submit(run_arm, root, case, arm, build_arm, mask, cancel)
                               for arm, (build_arm, mask) in pending[:count]]
                    for future in futures:
                        future.result()
                finally:
                    cancel.set()
            del pending[:count]
        report["cases"][case] = compare(root / case.replace(":", "-"), case)
        path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"{case} bitwise identical", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for paired builds and fixtures")
    parser.add_argument("--case", action="append", choices=CASES)
    parser.add_argument("--baseline", default=BASE, help="Git revision for the base arm (default 6817f82)")
    parser.add_argument("--workers", type=int, default=2, help="requested CPU Debug concurrency within 80%% of RAM")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    baseline = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", args.baseline + "^{commit}"],
        cwd=ROOT, text=True).strip()
    root = args.output.resolve()
    sdk = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
    root.mkdir(parents=True)
    report = {"baseline": baseline, "sdk": str(sdk), "backend": "CANN CPU debug",
              "sources": {}, "cases": {}, "status": "incomplete"}
    path = root / "pair.json"
    cases = dict.fromkeys(args.case or CASES)
    base_mask = 15
    if any(case.startswith("c16:") and case.endswith(":serving") for case in cases):
        variants = subprocess.check_output(
            ["git", "show", f"{baseline}:tools/serving_variants.py"], cwd=ROOT, text=True)
        base_mask = c16_baseline_mask(variants)
    report["serving_arms"] = {
        case: {arm: {"build": source, "optimization_mask": mask, "lazy_acc_init": 1}
               for arm, (source, mask) in case_arms(case, base_mask).items()}
        for case in cases if case.endswith(":serving")}
    report["c16_geometry"] = {case: c16_geometry(case) for case in cases
                              if case.startswith("c16:") and case.endswith(":serving")}
    path.write_text(json.dumps(report, indent=2) + "\n")
    try:
        for arm in ("base", "port"):
            report["sources"][arm] = build(root, sdk, arm, cases, baseline)
            path.write_text(json.dumps(report, indent=2) + "\n")
        verify_cases(root, cases, base_mask, report, path, args.workers)
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        path.write_text(json.dumps(report, indent=2) + "\n")
        raise
    report["status"] = "passed"
    path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
