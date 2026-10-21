"""Archive #111/#126/#148/#164: offline accuracy evidence, never serving.

Summarize bounded real-activation snapshots after the diagnostic service exits.
CPU codec/rotation comparisons are declared-math diagnostics, not NPU replay
or a native full-context attention/logits oracle. No model is loaded here.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def error_metrics(actual, expected):
    import torch
    actual, expected = actual.double(), expected.double()
    valid = torch.isfinite(actual) & torch.isfinite(expected)
    if not bool(valid.all()):
        return {"finite": False, "invalid_elements": int((~valid).sum())}
    delta = actual - expected
    norm = float(torch.linalg.vector_norm(expected))
    return {"finite": True, "max_abs": float(delta.abs().max()),
            "rms": float(delta.square().mean().sqrt()),
            "relative_l2": float(torch.linalg.vector_norm(delta))/norm if norm else None}


def magnitude(value):
    import torch
    x = value.double().abs().flatten()
    finite = torch.isfinite(x)
    if not bool(finite.all()):
        return {"finite": False, "invalid_elements": int((~finite).sum())}
    return {"finite": True, "abs_max": float(x.max()), "abs_mean": float(x.mean()),
            "abs_p99": float(torch.quantile(x, .99)), "rms": float(x.square().mean().sqrt())}


def analyze(path):
    import torch
    from tools.aligned_reference import clip_rows, pack_kv, unpack_kv, rotate_bf16
    from tools.bf16_reference import merge_parts
    from oscar_ascend.ops.reference import AttentionResult
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported accuracy snapshot schema")
    t, metadata = payload["tensors"], payload["metadata"]
    d = t["k"].shape[-1]
    result = {"file": str(path), "metadata": metadata,
              "positions": t["positions"].tolist(), "slots": t["slots"].tolist(),
              "activation_magnitude": {name: magnitude(t[name]) for name in
                                       ("q", "k", "v", "k_rotated", "v_rotated", "output")}}
    if not all(row["finite"] for row in result["activation_magnitude"].values()):
        result["status"] = "nonfinite_sample"
        return result
    expected = pack_kv(t["k_rotated"], t["v_rotated"],
                       metadata["k_clip_ratio"], metadata["v_clip_ratio"])
    actual_meta = t["packed"][..., d//2:].contiguous().view(torch.float32)
    expected_meta = expected[..., d//2:].contiguous().view(torch.float32)
    result["store_comparison"] = {
        "code_bytes_different": int((expected[..., :d//2] != t["packed"][..., :d//2]).sum()),
        "code_bytes_compared": expected[..., :d//2].numel(),
        "metadata": error_metrics(actual_meta, expected_meta),
        "scope": "actual_NPU_stored_bytes_vs_CPU_codec_on_actual_rotated_rows; FP32 arithmetic may differ"}
    decoded = {mode: unpack_kv(t["packed"], d, mode) for mode in (0, 1)}
    result["sides"] = {}
    for side, name in enumerate(("k", "v")):
        rotated = t[name+"_rotated"]
        rotation = t["r"+name]
        clipped = clip_rows(rotated, metadata[name+"_clip_ratio"])
        before, after = rotated.double(), clipped.double()
        total_abs, total_energy = float(before.abs().sum()), float(before.square().sum())
        removed_abs = float((before.abs()-after.abs()).sum())
        removed_energy = float((before.square()-after.square()).sum())
        result["sides"][name] = {
            "rotation_vs_cpu_declared_bf16": error_metrics(rotated, rotate_bf16(t[name], rotation)),
            "rotation_orthogonality_max_abs": float((rotation.float().T @ rotation.float() -
                                                    torch.eye(d, device="cpu")).abs().max()),
            "clip_removed_abs_fraction": removed_abs/total_abs if total_abs else 0.,
            "clip_removed_squared_energy_fraction": removed_energy/total_energy if total_energy else 0.,
            "clip_error": error_metrics(clipped, rotated),
            "prefill_reconstruction_vs_rotated": error_metrics(decoded[0][side], rotated),
            "decode_reconstruction_vs_rotated": error_metrics(decoded[1][side], rotated),
            "prefill_vs_decode_reconstruction": error_metrics(decoded[0][side], decoded[1][side])}
    q = t["q"].float()
    qr = t.get("q_rotated")
    result["query_rotation_source"] = "actual_NPU" if qr is not None else "CPU_declared_math_fresh_suffix"
    qr = rotate_bf16(t["q"], t["rk"]).float() if qr is None else qr.float()
    hq, hk = q.shape[1], t["k"].shape[1]
    heads = torch.arange(hq, device="cpu") // (hq//hk)
    scale = float(metadata.get("attention_scale", d**-.5))
    same_request = t["request_indices"][:, None] == t["request_indices"][None, :]
    causal = t["positions"][None, :] <= t["positions"][:, None]
    visible = (same_request & causal)[:, None, :].expand(-1, hq, -1)
    def scores(query, key):
        all_scores = torch.einsum("qhd,khd->qhk", query, key.float().index_select(1, heads))*scale
        return all_scores[visible]
    original_scores = scores(q, t["k"])
    result["sampled_qk_error"] = {
        "scope": "same-request causal pairs of sampled NEW rows only, not full-context attention or logits",
        "rotation_only": error_metrics(scores(qr, t["k_rotated"]), original_scores),
        "rotation_and_clip": error_metrics(scores(qr, clip_rows(t["k_rotated"], metadata["k_clip_ratio"])), original_scores),
        "prefill_int2": error_metrics(scores(qr, decoded[0][0]), original_scores),
        "decode_int2": error_metrics(scores(qr, decoded[1][0]), original_scores)}
    # Causal miniature attention over these sampled rows from each request is
    # intentionally NOT invented: a sample may span unrelated requests.
    if "partial_lse" in t:
        lse, partial = t["partial_lse"], t["partial"]
        splits = metadata["source_splits"]
        invalid_lse = torch.isnan(lse) | torch.isposinf(lse)
        result["partial_lse_invalid"] = int(invalid_lse.sum())
        if not bool(invalid_lse.any()) and bool(torch.isfinite(lse).any(-1).all()):
            weights = torch.softmax(lse.float(), dim=-1)
            result["last_query_source_weights_per_head"] = {
                name: weights[..., i*splits:(i+1)*splits].sum(-1).tolist()
                for i, name in enumerate(("history_int2", "exact_window", "current"))}
            merged = merge_parts([AttentionResult(partial[:, :, i], lse[:, :, i])
                                  for i in range(3*splits)])
            result["last_query_merge_vs_output"] = error_metrics(
                t["output"][-1:].float(), merged.output.to(t["output"].dtype).float())
        else:
            result["last_query_source_weights_per_head"] = None
    result["status"] = "analyzed_not_model_quality_acceptance"
    return result


def report(trace_dir, output):
    trace_dir, output = Path(trace_dir), Path(output)
    records, errors = [], []
    for path in sorted(trace_dir.glob("worker-*/sample-*.pt.tmp")):
        errors.append({"file": str(path), "error": "incomplete snapshot publication"})
    for path in sorted(trace_dir.glob("worker-*/sample-*.pt")):
        try:
            records.append(analyze(path))
        except Exception as error:
            errors.append({"file": str(path), "error": f"{type(error).__name__}: {error}"})
    worker_events = {}
    for path in sorted(trace_dir.glob("worker-*/events.jsonl")):
        try:
            worker_events[path.parent.name] = [json.loads(line) for line in path.read_text().splitlines()]
        except (OSError, ValueError) as error:
            errors.append({"file": str(path), "error": str(error)})
    result = {"schema_version": 1, "snapshots": len(records), "workers": len(worker_events),
              "status": "errors" if errors else "analyzed" if records else "no_snapshots",
              "coverage": sorted({(r["metadata"]["layer"], r["metadata"]["route"],
                                   r["metadata"]["context_bucket"]) for r in records}),
              "graph_replay": "not_observed", "performance_evidence": False,
              "quality_attribution": "not_established; sampled NEW rows are not a full-model oracle",
              "records": records, "errors": errors, "worker_events": worker_events}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print("[diagnose] ACCURACY_REPORT " + json.dumps({k: result[k] for k in
          ("status", "snapshots", "workers", "graph_replay", "performance_evidence")}) + f" file={output}", flush=True)
    if not records:
        print("[diagnose] No eligible eager snapshots observed; this is missing evidence, not a pass.", flush=True)
    return 1 if errors or not records else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    return report(args.trace_dir, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
