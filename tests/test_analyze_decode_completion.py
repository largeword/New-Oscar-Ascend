"""Archive #132-135/#145: synthetic CAModel-format streams for parser tests."""
from copy import deepcopy
import gzip

import pytest

from tools.experiments import analyze_decode_completion as audit

ACTOR = "core0.cubecore0"


def _trace(tmp_path, filename, events):
    path = tmp_path / (filename + ".dump.gz")
    with gzip.open(path, "wt") as out:
        for cycle, pipe, op, operands in sorted(events):
            out.write(f"[info] [{cycle}] (PC: 0x110) {pipe} : (Binary: 0x1) {op} {operands}\n")
    return path


@pytest.fixture
def trace_pair(tmp_path):
    # Popped order can differ from completion order. Include ordinal-only
    # events as well as unique per-pipeline instruction IDs.
    # The second MMAD finishes before the first at the same PC. An ordinal
    # pairing would attach the wrong end cycle to both instructions.
    events = [(6705, 7238, "CUBE", "MMAD", "id: 1242"),
              (6805, 7201, "CUBE", "MMAD", "id: 1243")]
    events += [(6705 + i * 100, 7238 + i * 100, "CUBE", "MMAD", f"id: {1242 + i}")
               for i in range(2, 16)]
    events += [(7012, 9985, "FIX", "FIX_L0C_TO_DST", "id: 13"),
               (6900, 7200, "SCALAR", "WAIT_FLAG", "UIMM:0x1"),
               (8100, 8550, "SCALAR", "WAIT_FLAG", "UIMM:0x1")]
    return [audit.read_trace(_trace(tmp_path, name, [(e[i], *e[2:]) for e in events]), ACTOR)
            for i, name in enumerate(("popped", "completed"))]


@pytest.fixture
def decode_trace(tmp_path):
    def marker(cycle, tag):
        return cycle, "SCALAR", "MOV_XD_XN", f"XD:X0={tag:#x}"

    events = [marker(100000, 0x5A77C01D0000032E), marker(300000, 0x5A77C01D0000032F),
              (170668, "CUBE", "MMAD", "id: 42"),
              (171149, "SCALAR", "SET_CROSS_CORE", "XT:X1=0x921")]
    for cycle in (120000, 156308, 180000, 225000, 270000):
        events.extend((marker(cycle, 0x5A77C01D0000001C),
                       marker(cycle + 7039, 0x5A77C01D0000001D)))
    return _trace(tmp_path, "decode", events)


def test_popped_completion_ids_keep_observed_latency_not_busy(trace_pair):
    paired = audit.pair_instructions(*trace_pair)
    first_mmad = next(row for row in paired if row.op == "MMAD")
    assert (first_mmad.ident, first_mmad.cycle, first_mmad.complete) == (1242, 6705, 7238)
    second = next(row for row in paired if row.op == "MMAD" and row.ident == 1243)
    assert (second.cycle, second.complete) == (6805, 7201)
    first_fix = next(row for row in paired if row.op == "FIX_L0C_TO_DST")
    assert (first_fix.ident, first_fix.cycle, first_fix.complete) == (13, 7012, 9985)
    assert sum(row.op == "MMAD" for row in paired) == 16
    assert audit.instruction_summary([first_fix], 8000)["duration_semantics"] == (
        "queue_plus_dependencies_plus_service_not_busy")


def test_decode_markers_close_but_do_not_mean_math_completed(decode_trace):
    rows = audit.read_trace(decode_trace, ACTOR)
    scopes = audit.scalar_scopes(rows)
    qk = [scope for scope in scopes if scope["source"] == 0 and scope["field"] == 14]
    assert len(qk) == 5
    assert (qk[1]["start"], qk[1]["end"]) == (156308, 163347)
    late = next(row for row in rows if row.op == "MMAD" and row.cycle == 170668)
    assert late.cycle > qk[1]["end"]
    ready = next(row for row in rows if row.op == "SET_CROSS_CORE" and row.cycle == 171149)
    assert (ready.flag, ready.mode) == (9, 2)


@pytest.mark.parametrize("damage", ["duplicate_id", "missing_completion", "wrong_pc", "flag_count"])
def test_pair_rejects_ambiguity_and_missing_witness(trace_pair, damage):
    popped, completed = trace_pair
    i = next(i for i, row in enumerate(completed) if row.op == "MMAD")
    if damage == "duplicate_id":
        popped.append(deepcopy(next(row for row in popped if row.op == "MMAD")))
        completed.append(deepcopy(completed[i]))
    elif damage == "missing_completion":
        completed.pop(i)
    elif damage == "wrong_pc":
        completed[i].pc += 4
    else:
        completed.pop(next(i for i, row in enumerate(completed) if row.op == "WAIT_FLAG"))
    with pytest.raises(audit.TraceError):
        audit.pair_instructions(popped, completed)


def test_truncated_line_and_unclosed_markers_fail(tmp_path, decode_trace):
    with gzip.open(decode_trace, "rt") as stream:
        first = next(stream)
    truncated = tmp_path / "trace.txt"
    truncated.write_text(first[:-1])
    with pytest.raises(audit.TraceError, match="trailing partial"):
        audit.read_trace(truncated, ACTOR)
    rows = audit.read_trace(decode_trace, ACTOR)
    end = next(i for i, row in enumerate(rows) if row.marker == (3, 23, True))
    with pytest.raises(audit.TraceError, match="truncated"):
        audit.scalar_scopes(rows[:end])
