"""Archive #94/#95/#125/#148/#165/#166: preserve actual diagnostic evidence.

Read-only sources, bounded copies into the requested bundle. Include cached
calibration sidecars and nested benchmark predictions; never copy weights or
infer a successful capture/benchmark from a missing file. No remote access.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

FILE_LIMIT = 20 * 1024 * 1024
TOTAL_LIMIT = 512 * 1024 * 1024


def collect(work, bundle, bench_outputs):
    work, bundle, bench_outputs = Path(work), Path(bundle), Path(bench_outputs)
    bundle.mkdir(parents=True, exist_ok=True)
    manifest = {"copied": [], "missing": [], "skipped": [], "bytes": 0,
                "file_limit": FILE_LIMIT, "total_limit": TOTAL_LIMIT}

    def copy(source, target):
        source, target = Path(source), Path(target)
        if source.is_symlink():
            manifest["skipped"].append({"path": str(source), "reason": "symlink"})
            return
        if not source.is_file():
            manifest["missing"].append(str(source))
            return
        size = source.stat().st_size
        if size > FILE_LIMIT or manifest["bytes"] + size > TOTAL_LIMIT:
            manifest["skipped"].append({"path": str(source), "reason": "size_limit", "bytes": size})
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        manifest["bytes"] += size
        manifest["copied"].append({"source": str(source), "path": str(target.relative_to(bundle)),
                                   "bytes": size, "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})

    def tree(source, target, suffixes=None):
        if not source.is_dir():
            manifest["missing"].append(str(source))
            return
        for path in sorted(source.rglob("*")):
            if path.is_file() and (suffixes is None or path.suffix in suffixes):
                copy(path, target / path.relative_to(source))

    service = (work / "service.log").read_text(errors="replace") if (work / "service.log").is_file() else ""
    bench = (work / "bench.log").read_text(errors="replace") if (work / "bench.log").is_file() else ""
    for name in ("service.log", "bench.log", "accuracy-report.json", "accuracy-report.log"):
        copy(work / name, bundle / name)
    tree(work / "accuracy-traces", bundle / "accuracy-traces")
    install = re.search(r"install → build → rotations → serve .*?logs=(\S+)", service)
    if install:
        tree(Path(install[1]), bundle / "install")
    else:
        manifest["missing"].append("install phase directory not found in service.log")
    # ROTATION_ARTIFACT is emitted for the actual loaded PT, including when
    # that PT and its sidecars predate this run. mtime is not an identity gate.
    identities = []
    for line in service.splitlines():
        if "ROTATION_ARTIFACT " not in line:
            continue
        try:
            identities.append(json.loads(line.split("ROTATION_ARTIFACT ", 1)[1]))
        except ValueError:
            manifest["missing"].append("unparseable ROTATION_ARTIFACT line")
    (bundle / "loaded-rotation-identities.json").write_text(json.dumps(identities, indent=2) + "\n")
    seen = set()
    for identity in identities:
        artifact = Path(identity["artifact"])
        if str(artifact) in seen:
            continue
        seen.add(str(artifact))
        label = hashlib.sha256(str(artifact).encode()).hexdigest()[:16]
        destination = bundle / "rotations" / label
        for name in ("clip-impact.json", ".oscar.complete.json"):
            copy(artifact.parent / name, destination / name)
        captures = sorted(artifact.parent.glob("capture-*/capture-manifest.json"))
        found = False
        for path in captures:
            data = json.loads(path.read_text())
            if data.get("prompt_sha256") == identity.get("prompt_sha256"):
                copy(path, destination / path.parent.name / path.name)
                found = True
        if not found:
            manifest["missing"].append(str(artifact.parent / "capture-*/capture-manifest.json"))
    if not identities:
        manifest["missing"].append("loaded rotation identity")
    # Follow exact experiment directories named by THIS benchmark's log.
    # A recursive copy of selected text artifacts includes predictions/model/
    # LongBenchv2.json, which the old maxdepth=1 collection silently omitted.
    runs = set(re.findall(r"Current exp folder:\s*(\S+)", bench))
    if not runs:
        manifest["missing"].append("benchmark experiment directory not found in bench.log")
    for run in sorted(runs):
        path = Path(run)
        if not path.is_absolute():
            parts = path.parts
            if not parts or parts[0] != bench_outputs.name:
                manifest["skipped"].append({"path": run, "reason": "unknown_benchmark_root"})
                continue
            path = bench_outputs.joinpath(*parts[1:])
        try:
            relative = path.resolve().relative_to(bench_outputs.resolve())
        except ValueError:
            manifest["skipped"].append({"path": run, "reason": "outside_benchmark_root"})
            continue
        tree(path, bundle / "ais_bench" / relative,
             {".json", ".jsonl", ".csv", ".txt", ".log", ".md", ".py", ".yaml", ".yml"})
    # Record the benchmark's actual model/dataset configuration scripts.
    for index, source in enumerate(sorted(set(re.findall(r"Loading [^\n]+?:\s*(/[^\n]+\.py)", bench)))):
        copy(Path(source), bundle / "benchmark-configs" / f"{index:02d}-{Path(source).name}")
    manifest["status"] = "complete" if not manifest["missing"] and not manifest["skipped"] else "partial"
    (bundle / "evidence-manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"[diagnose] EVIDENCE status={manifest['status']} files={len(manifest['copied'])} "
          f"missing={len(manifest['missing'])} skipped={len(manifest['skipped'])} bytes={manifest['bytes']}", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--bench-outputs", type=Path, required=True)
    args = parser.parse_args()
    collect(args.work, args.bundle, args.bench_outputs)


if __name__ == "__main__":
    main()
