"""Compare official reader outputs byte for byte with a 0.30 Git baseline.

Uses the existing CANN CPU-debug fixture and its independent oracle. Build
both trees with their own headers, including attention_aligned_unpack.h.
No service, device access, modification of a checkout, or timing experiment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BASE = "6817f82cad1329903774933c6bfb8c3a76a2044f"
EXPERIMENT = Path("csrc/experiments/official_math_20261021")
PIPELINE = Path("csrc/experiments/cluster_pipeline_20261113")
CASES = ("q4:0", "q4:0:full", "q4:1", "q4:0:fault", "q1:0", "q1:1",
         "q1:0:full", "q1:1:full", "q1:1:fault", "c4:0", "c4:1:fault", "c16:0", "c16:1:fault",
         "c4:0:serving", "c16:0:serving")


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
        subprocess.run(["cmake", "-S", root / arm / project, "-B", output,
                        "-DSOC_VERSION=ascend910b4", f"-DASCEND_HOME_PATH={sdk}",
                        "-DOSCAR_OFFICIAL_CPU_DEBUG=ON",
                        f"-DCMAKE_CXX_FLAGS=-DASCENDC_NPUCHK_OFF -I{include}"], check=True)
        subprocess.run(["cmake", "--build", output, "--parallel", "6", *targets], check=True)
    if any(not case.endswith(":serving") for case in cases):
        compile_pair(EXPERIMENT, "functional")
    if serving:
        # This target links resident C4 and pipeline C16 in the same binary.
        compile_pair(PIPELINE, "serving", "--target", "oscar_cluster_pipeline_resident")
    return hashes


def compare(directory, *, fault):
    names = ["tasks", "partial", "lse", "status"]
    if not fault:
        names += ["output", "output_lse"]
    digests = {}
    for name in names:
        original, current = [(directory / arm / f"{name}.bin").read_bytes()
                             for arm in ("base", "port")]
        if not original or original != current:
            raise ValueError(f"{directory.name} {name}: empty or non-identical results")
        digests[name] = hashlib.sha256(original).hexdigest()
    return digests


def check_q1_tiles(inputs, output):
    # Confirm that the emitted tasks actually reach both branches. With
    # recent=8 the cut is 323, so [64,320) is full and [320,330) is partial.
    shape = tuple(map(int, (inputs / "shape.txt").read_text().split()))
    tasks = struct.iter_unpack("<16q", (output / "tasks.bin").read_bytes())
    history = sorted(t[:11] for t in tasks if t[1] > 0 and t[7] == 0)
    expected = [(0, 1, head, 64, 330, 0, 0, 0, 330, 0, 0) for head in range(2)]
    if shape[1:7] != (12, 2, 256, 330, 64, 8) or history != expected:
        raise ValueError(f"{output}: Q1 GQA6 full and partial tile coverage missing")


def run_case(root, case):
    import torch
    from csrc.experiments.official_math_20261021 import fixture

    family, mode, *extra = case.split(":")
    fault = extra == ["fault"]
    directory = root / case.replace(":", "-")
    inputs = directory / "input"
    if family in ("q4", "q1"):
        unit = "decode"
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
        unit = "clusters"
        fixture.make_cluster(inputs, family, fault)
    for arm in ("base", "port"):
        out = directory / arm
        out.mkdir()
        binary = root / arm / "functional" / f"oscar_official_{unit}_cpu"
        env = os.environ.copy()
        if extra == ["serving"]:
            binary = root / arm / "serving" / "oscar_cluster_pipeline_resident"
            env.update(OSCAR_TEST_OPT_MASK="15", OSCAR_TEST_LAZY_ACC="1")
        cmd = [binary, family, inputs, out, mode]
        with (out / "cpu.log").open("w") as log:
            subprocess.run([*cmd, "prepare-only"], cwd=out, env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
            fixture.golden(inputs, out, int(mode))
            subprocess.run(cmd, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        if family == "q1" and extra == ["full"]:
            check_q1_tiles(inputs, out)
    return compare(directory, fault=fault)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for paired builds and fixtures")
    parser.add_argument("--case", action="append", choices=CASES)
    parser.add_argument("--baseline", default=BASE, help="Git revision for the base arm (default 6817f82)")
    args = parser.parse_args()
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
    for arm in ("base", "port"):
        report["sources"][arm] = build(root, sdk, arm, cases, baseline)
        path.write_text(json.dumps(report, indent=2) + "\n")
    for case in cases:
        report["cases"][case] = run_case(root, case)
        path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"{case} bitwise identical", flush=True)
    report["status"] = "passed"
    path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
