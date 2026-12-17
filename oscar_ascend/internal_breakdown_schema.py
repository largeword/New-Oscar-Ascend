"""Versioned diagnostic counters; raw ticks are never CPU performance evidence."""
V1_SCHEMA_ID = "oscar_internal_cycles_v1"
V2_SCHEMA_ID = "oscar_internal_cycles_v2"
V3_SCHEMA_ID = "oscar_internal_cycles_v3"
PREVIOUS_SCHEMA_ID = V3_SCHEMA_ID
SCHEMA_ID = "oscar_internal_cycles_v4"
C16_OP = "attention_cv_official_pipeline_cluster16_out"
CLOCK_HZ = 50_000_000
CLOCK_SOURCE = "csrc/experiments/c16_timer_20261019/clock_contract.json"
MAX_SAMPLES = 8
ACTORS = 96
STATE_WORDS = 8
HEADER_WORDS = 24
RECORD_WORDS = 128
V1_PHASES = (
    "init", "process_other", "task_metadata", "query_load", "history_load",
    "precise_load", "unpack_k", "unpack_v", "publish_kv", "b1_load", "qk",
    "pv", "softmax_load", "softmax_math", "softmax_publish", "state_restore",
    "state_spill", "normalize", "output_publish", "cross_wait", "bf16_cast",
    "task_other", "cluster_other", "finite_mask", "softmax_tiling",
    "softmax_compute", "alpha_update", "quantize", "pack", "metadata_read",
    "raw_store", "tag_commit", "merge_load", "merge_weights", "merge_reduce",
    "prepare_map", "prepare_publish", "copy_validate", "final_inverse", "reserved",
)
V2_PHASES = V1_PHASES + ("header_read", "first_pass_load")

# v3 keeps the graph bank stride. Only mixed CV launches (header[20] == 1)
# use the otherwise idle writer/prepare slots. Keep merge_reduce for decode PV.
PHASES = V2_PHASES + tuple(f"reserved_{i}" for i in range(42, 52))
CV_PHASES = (
    *V2_PHASES[:5], "precise_window", *V2_PHASES[6:19], "precise_current",
    *V2_PHASES[20:27],
    "wait_kv_first", "wait_kv_next", "wait_p_reuse", "wait_p_tail",
    "wait_p_member", "wait_final", "wait_score", "merge_reduce",
    "wait_round_done", "wait_final_ack", "wait_task_kv_history",
    "wait_task_kv_window", "wait_task_kv_current", "header_read", "first_pass_load",
    "wait_task_p", "wait_task_consumed", "wait_task_final", "wait_task_score",
    "wait_task_pv", "wait_history_p", "wait_history_score", "wait_history_pv",
    "bf16_history_kv", "bf16_probability",
)
WAIT_PHASES = tuple(name for name in CV_PHASES if name.startswith("wait_"))
assert len(PHASES) == len(CV_PHASES) == (RECORD_WORDS - HEADER_WORDS) // 2


# v4 header[21] identifies the pipeline C16 layout. No other kernel reuses
# these counters. The two engines never share a physical record.
def _c16_slots(base=CV_PHASES, **aliases):
    names = tuple(aliases.get(key, key) for key in base)
    assert aliases.keys() <= set(base) and len(set(names)) == len(base)
    return names


C16_AIC_PHASES = _c16_slots(
    wait_task_kv_current="wait_task_kv_current_first", wait_p_member="wait_task_kv_current_next",
    wait_task_p="wait_task_p_other", wait_task_consumed="wait_task_consumed_other",
    wait_history_p="wait_task_p_current", wait_history_score="wait_task_consumed_current",
)
C16_AIV_PHASES = _c16_slots(
    precise_current="current_prepare", normalize="current_dma", merge_reduce="current_cast_fp32",
    wait_history_score="current_finite", wait_history_p="current_cast_bf16",
    wait_history_pv="current_publish",
)

# header[21] distinguishes the extended v4 records from earlier captures.
# The count-only slots remain at zero ticks. All original timed slots keep
# their physical index, except for the previously idle AIC V readiness slot.
C16_CURRENT_LAYOUT = 0xC16
C16_CURRENT_AIC = _c16_slots(
    C16_AIC_PHASES, wait_history_pv="wait_task_v_current",
    wait_task_score="current_direct_blocks", wait_task_pv="current_pipeline_blocks",
)
C16_CURRENT_AIV = _c16_slots(
    C16_AIV_PHASES, wait_task_kv_history="current_direct_blocks",
    wait_task_kv_window="current_pipeline_blocks", wait_task_kv_current="current_zero_skip",
)


def current_kv_blocks(row):
    """Return the current KV256 count for this actor, including a partial tile."""
    counts = row.get("phase_counts")
    engine = row.get("engine")

    def count(name):
        value = counts.get(name) if isinstance(counts, dict) else None
        if type(value) is not int or value < 0:
            raise ValueError(f"invalid current KV counter {name}")
        return value

    cube = engine in (0, "AIC")
    counters = ("current_direct_blocks", "current_pipeline_blocks")
    if not cube:
        counters += ("current_zero_skip",)
    layout = row.get("current_layout", 1)
    if type(layout) is not int or layout not in (1, C16_CURRENT_LAYOUT):
        raise ValueError("invalid current KV layout")
    extended = layout == C16_CURRENT_LAYOUT
    direct = pipeline = 0
    if extended:
        direct, pipeline = map(count, counters[:2])
        ticks = row.get("phase_ticks")
        if not isinstance(ticks, dict) or any(ticks.get(key) != 0 for key in counters):
            raise ValueError("invalid timing in count-only current KV slot")
    elif isinstance(counts, dict) and any(key in counts for key in counters):
        raise ValueError("missing extended current KV layout")

    if cube:
        first = count("wait_task_kv_current_first")
        blocks = first + count("wait_task_kv_current_next")
        if ((blocks and not first) or count("wait_task_p_current") != blocks
                or count("wait_task_consumed_current") != blocks):
            raise ValueError("unbalanced current KV waits")
        if (direct > blocks or pipeline not in (0, blocks)
                or extended and count("wait_task_v_current") != (blocks - direct if pipeline else 0)):
            raise ValueError("unbalanced current KV pipeline or direct waits")
        return blocks
    if engine not in (1, 2, "AIV0", "AIV1"):
        raise ValueError("unknown current KV engine")
    # Each lane handles 8 subtiles x (K,V). Even empty tails publish zeros.
    calls = count("current_prepare")
    loads = count("current_dma")
    empty, rows = row.get("current_empty"), row.get("current_rows")
    published = calls - 16 * direct
    skipped = count("current_zero_skip") if extended else 0
    # Direct KV blocks require sixteen full loads per lane. P0 also skips
    # zeroing only on a full load. Every other nonempty DMA has >= 1 row.
    full = max(skipped, 16 * direct)
    if (type(empty) is not int or type(rows) is not int or empty < 0
            or calls % 16 or count("current_cast_bf16") != published or count("current_publish") != published
            or pipeline not in (0, calls // 16) or skipped % 2
            or full * 16 + (loads - full) > rows
            or (skipped and (skipped < full or rows > skipped * 16 + (loads - skipped) * 15))
            or count("current_cast_fp32") != loads or count("current_finite") != loads
            or loads + empty > calls or not loads <= rows <= 16 * loads
            or any(value % 2 for value in (loads, empty, rows))):
        raise ValueError("inconsistent current KV subtiles or rows")
    return calls // 16


def bank_words(samples=MAX_SAMPLES):
    if type(samples) is not int or not 1 <= samples <= MAX_SAMPLES:
        raise ValueError("samples must be in [1,8]")
    # Fixed physical stride is part of the graph ABI; samples only limits writes.
    return ACTORS * (STATE_WORDS + MAX_SAMPLES * RECORD_WORDS)


def decode_bank(raw, samples, epoch, *, expected_mixed=None, expected_c16=None):
    if len(raw) != bank_words(samples):
        raise ValueError("diagnostic counter bank size mismatch")
    records, issues = [], []
    stride = STATE_WORDS + MAX_SAMPLES * RECORD_WORDS
    for actor in range(ACTORS):
        base = actor * stride
        if raw[base] != epoch:
            continue
        count = raw[base + 1]
        if not 0 <= count <= samples:
            issues.append(f"actor {actor}: invalid count {count}")
            continue
        for sample in range(count):
            start = base + STATE_WORDS + sample * RECORD_WORDS
            row = raw[start:start + RECORD_WORDS]
            magic, version, identity, engine, core, lane, total, summed, flags, ready = row[:10]
            names = {1: V1_PHASES, 2: V2_PHASES}.get(version, CV_PHASES if row[20] == 1 else PHASES)
            c16 = version == 4 and row[21] in (1, C16_CURRENT_LAYOUT)
            if c16 and row[21] == C16_CURRENT_LAYOUT:
                names = C16_CURRENT_AIC if engine == 0 else C16_CURRENT_AIV
            elif c16:
                names = C16_AIC_PHASES if engine == 0 else C16_AIV_PHASES
            phases = row[HEADER_WORDS:HEADER_WORDS + 2 * len(names):2]
            calls = row[HEADER_WORDS + 1:HEADER_WORDS + 2 * len(names):2]
            identity_ok = (row[20] == 1 and 0 <= core < 32 and engine in (0,1,2)
                           and actor == core*3+engine and lane == (-1 if engine==0 else engine-1)) or (
                           row[20] == 0 and 0 <= core < ACTORS and actor == core and engine==1 and lane==0)
            valid = (magic == 0x4f534349 and version in (1, 2, 3, 4) and identity == actor and identity_ok
                     and (expected_mixed is None or (version >= 3 and row[20] == int(expected_mixed)))
                     and (expected_c16 is None or (version == 4 and c16 == expected_c16))
                     and (version != 4 or (row[21] in (0, 1, C16_CURRENT_LAYOUT) and (not c16 or row[20] == 1)
                          and ((c16 and engine != 0) or row[22] == row[23] == 0)))
                     and ready == 1 and flags == 0 and row[11] == 0
                     and total > 0 and 0 < sum(phases) == summed <= total
                     and row[13] - row[12] == total and row[14] == epoch
                     and row[15] > 0 and row[16] >= 0 and row[17] == samples
                     and row[18] == len(names) and row[19] == RECORD_WORDS
                     and all(v >= 0 for v in phases + calls))
            record = dict(actor=actor, sample=sample, core=core, engine=engine,
                node_id=row[15], batch=row[16], total_ticks=total, other_ticks=total-summed,
                begin_ticks=row[12], end_ticks=row[13], valid=valid,
                phase_ticks=dict(zip(names, phases)), phase_counts=dict(zip(names, calls)))
            if not valid:
                issues.append(f"actor {actor} sample {sample}: invalid accounting/header")
            if c16:
                record["current_layout"] = row[21]
                if engine != 0:
                    record.update(current_empty=row[22], current_rows=row[23])
                try:
                    current_kv_blocks(record)
                except ValueError as exc:
                    record["valid"] = False
                    issues.append(f"actor {actor} sample {sample}: {exc}")
            records.append(record)
    return dict(actors=records, counters_valid=bool(records) and not issues, issues=issues,
                coverage="observed" if records else "not_observed",
                sample_semantics="first bounded invocations independently per actor; not complete kernel executions")
