#!/usr/bin/env bash
# One-command LongBench accuracy diagnosis for the BF16/W8A8 OSCAR gap.
#
# Usage (single command, everything else is automatic):
#   bash scripts/diagnose_longbench.sh                     # default candidate, auto-detect /path/to/example/run_acc.sh
#   bash scripts/diagnose_longbench.sh --bench-cmd 'bash /path/to/example/run_acc.sh'
#   bash scripts/diagnose_longbench.sh --model /path/W8A8 --quantization ascend
#   bash scripts/diagnose_longbench.sh [install_serve.sh args...] -- bash /path/to/example/run_acc.sh
#
# What it does, in order: git pull --ff-only; install+build+rotations+serve via the
# unchanged fixed entry scripts/install_serve.sh (output tee'd live to terminal AND
# captured); wait for /health; run the benchmark once; stop the service; bundle all
# accuracy-attribution evidence (service log, install phase logs, launch/runtime/
# rotation identity JSON, clip-impact report, ais_bench outputs of this session)
# into reports/longbench_diagnosis_<stamp>.tar.gz. No probes are added to the
# formal service; nothing numerical changes. Deployment output stays realtime on
# this terminal (archive #94/#95/#125).
set -uo pipefail

TASK_ROOT="${BASH_SOURCE[0]%/*}/.."
cd -- "${TASK_ROOT}"
export PYTHONUNBUFFERED=1

BENCH_CMD="${OSCAR_BENCH_CMD:-}"
BENCH_OUTPUTS="${OSCAR_BENCH_OUTPUTS:-/path/to/benchmark/outputs}"
HEALTH_TIMEOUT="${OSCAR_DIAG_TIMEOUT:-5400}"
INSTALL_ARGS=()

while [ $# -gt 0 ]; do
    case "$1" in
        --bench-cmd) BENCH_CMD="$2"; shift 2 ;;
        --bench-cmd=*) BENCH_CMD="${1#*=}"; shift ;;
        --) shift; if [ $# -gt 0 ]; then BENCH_CMD="$*"; fi; break ;;
        *) INSTALL_ARGS+=("$1"); shift ;;
    esac
done

if [ -z "$BENCH_CMD" ]; then
    for candidate in /path/to/example/run_acc.sh ./run_acc.sh; do
        if [ -x "$candidate" ]; then BENCH_CMD="bash $candidate"; break; fi
    done
fi
if [ -z "$BENCH_CMD" ]; then
    echo "[diagnose] no benchmark command: pass --bench-cmd '...' or export OSCAR_BENCH_CMD" >&2
    exit 2
fi

PORT="${OSCAR_DIAG_PORT:-}"
if [ -z "$PORT" ]; then
    for arg in "${INSTALL_ARGS[@]:-}"; do
        [ "$arg" = "--rear-cards" ] && PORT=7878
    done
fi
if [ -z "$PORT" ]; then
    PORT=$(python3 - <<'PY'
import json
try:
    print(json.load(open("configs/target.json"))["port"])
except Exception:
    print(8989)
PY
)
fi

# Never benchmark a stale service that is still bound to the port.
if python3 -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:$PORT/health', timeout=3).status in (200,204) else 1)" 2>/dev/null; then
    echo "[diagnose] port $PORT is already serving; stop the existing service first" >&2
    exit 2
fi

STAMP=$(date +%Y%m%d_%H%M%S)
WORK="logs/diagnose_$STAMP"
BUNDLE="reports/longbench_diagnosis_$STAMP"
mkdir -p "$WORK" "$BUNDLE"
MARKER="$WORK/marker"; touch "$MARKER"

SVC_PID=""; PGID=""
OUR_PGID=$(ps -o pgid= -p $$ | tr -d ' ')
service_alive() { [ -n "$SVC_PID" ] && kill -0 "$SVC_PID" 2>/dev/null; }

stop_service() {
    if [ -z "$SVC_PID" ]; then return 0; fi
    if ! service_alive; then echo "[diagnose] service already stopped"; return 0; fi
    echo "[diagnose] stopping service pid=$SVC_PID"
    kill -INT "$SVC_PID" 2>/dev/null || true
    for _ in $(seq 1 60); do
        service_alive || { echo "[diagnose] service stopped"; return 0; }
        sleep 2
    done
    echo "[diagnose] service did not exit; sending SIGTERM"
    kill -TERM "$SVC_PID" 2>/dev/null || true
    sleep 10
    # Group kill only when setsid gave the service its own group distinct
    # from this script's group, so the wrapper can never signal itself.
    PGID=$(ps -o pgid= -p "$SVC_PID" 2>/dev/null | tr -d ' ')
    if [ -n "$PGID" ] && [ "$PGID" != "$OUR_PGID" ]; then
        kill -KILL -- "-$PGID" 2>/dev/null || true
    else
        kill -KILL "$SVC_PID" 2>/dev/null || true
    fi
}

bundle() {
    echo "[diagnose] bundling evidence into $BUNDLE"
    cp -f "$WORK/service.log" "$BUNDLE/" 2>/dev/null || true
    [ -f "$WORK/bench.log" ] && cp -f "$WORK/bench.log" "$BUNDLE/" 2>/dev/null || true
    # install_serve prints its phase log directory on this line.
    INSTALL_LOGS=$(grep -o 'logs=[^ ]*' "$WORK/service.log" 2>/dev/null | head -1 | cut -d= -f2 || true)
    if [ -n "$INSTALL_LOGS" ] && [ -d "$INSTALL_LOGS" ]; then
        mkdir -p "$BUNDLE/install"
        cp -r "$INSTALL_LOGS"/. "$BUNDLE/install/" 2>/dev/null || true
    fi
    # Runtime/rotation identity JSON and calibration sidecars created this session.
    find logs -maxdepth 1 \( -name 'oscar-runtime-*.json' -o -name 'oscar-launch-diagnostics.json' \) \
        -newer "$MARKER" -exec cp -f {} "$BUNDLE/" \; 2>/dev/null || true
    find artifacts/rotations \( -name 'clip-impact.json' -o -name 'capture-manifest.json' \
        -o -name '.oscar.complete.json' \) -newer "$MARKER" 2>/dev/null | while read -r path; do
        rel=${path#artifacts/rotations/}
        mkdir -p "$BUNDLE/rotations/$(dirname "$rel")"
        cp -f "$path" "$BUNDLE/rotations/$rel" 2>/dev/null || true
    done
    # ais_bench run folders produced while the service was up (predictions + summaries).
    if [ -d "$BENCH_OUTPUTS" ]; then
        find "$BENCH_OUTPUTS" -mindepth 2 -maxdepth 2 -type d -newer "$MARKER" 2>/dev/null | while read -r run; do
            [ -d "$run/summary" ] || [ -n "$(find "$run" -maxdepth 1 -name '*.json*' 2>/dev/null)" ] || continue
            mkdir -p "$BUNDLE/ais_bench/$(basename "$run")"
            cp -r "$run/summary" "$BUNDLE/ais_bench/$(basename "$run")/" 2>/dev/null || true
            find "$run" -maxdepth 1 \( -name '*.json*' -o -name '*.csv' -o -name '*.txt' \) \
                -size -20M -exec cp -f {} "$BUNDLE/ais_bench/$(basename "$run")/" \; 2>/dev/null || true
        done
    fi
    python3 - "$BUNDLE" "$STAMP" "$PORT" "$BENCH_CMD" "${INSTALL_ARGS[*]:-}" <<'PY'
import json, subprocess, sys, time
bundle, stamp, port, bench, install_args = sys.argv[1:6]
meta = {"stamp": stamp, "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "git_branch": subprocess.run(["git", "branch", "--show-current"], capture_output=True, text=True).stdout.strip(),
        "git_dirty": subprocess.run(["git", "status", "--short"], capture_output=True, text=True).stdout.splitlines()[:20],
        "port": port, "bench_cmd": bench, "install_args": install_args,
        "purpose": "BF16/W8A8 OSCAR LongBench accuracy-gap attribution evidence"}
open(f"{bundle}/meta.json", "w").write(json.dumps(meta, indent=2, sort_keys=True) + "\n")
PY
    tar czf "$BUNDLE.tar.gz" -C "$BUNDLE" . 2>/dev/null || true
    echo "[diagnose] bundle ready: $BUNDLE.tar.gz"
    echo "[diagnose] key lines:"
    grep -h "ROTATION_ARTIFACT" "$WORK/service.log" 2>/dev/null | head -1
    grep -h "rotation_clip_impact" "$WORK/service.log" 2>/dev/null | head -2
    grep -h "LAUNCH_NUMERIC" "$WORK/service.log" 2>/dev/null | head -1 | cut -c1-400
    grep -o "'accuracy': [0-9.]*" "$WORK/bench.log" 2>/dev/null | tail -10
}

on_exit() { rc=$?; stop_service; bundle; exit "$rc"; }
trap on_exit EXIT INT TERM

echo "[diagnose] git pull --ff-only"
git pull --ff-only || { echo "[diagnose] git pull failed; refusing to continue" >&2; exit 1; }

echo "[diagnose] starting install+serve: scripts/install_serve.sh ${INSTALL_ARGS[*]:-}"
echo "[diagnose] benchmark command: $BENCH_CMD  (ais_bench outputs: $BENCH_OUTPUTS)"
setsid bash scripts/install_serve.sh ${INSTALL_ARGS[@]+"${INSTALL_ARGS[@]}"} \
    > >(tee "$WORK/service.log") 2>&1 &
SVC_PID=$!
echo "[diagnose] service pid=$SVC_PID log=$WORK/service.log"

START=$(date +%s)
while true; do
    if ! service_alive; then
        echo "[diagnose] service exited before becoming healthy; last output:" >&2
        tail -40 "$WORK/service.log" >&2
        exit 1
    fi
    if python3 -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:$PORT/health', timeout=5).status in (200,204) else 1)" 2>/dev/null; then
        echo "[diagnose] service healthy on port $PORT after $(( $(date +%s) - START ))s"
        break
    fi
    ELAPSED=$(( $(date +%s) - START ))
    if [ "$ELAPSED" -ge "$HEALTH_TIMEOUT" ]; then
        echo "[diagnose] service not healthy after ${ELAPSED}s; aborting" >&2
        exit 1
    fi
    if [ $(( ELAPSED % 60 )) -eq 0 ]; then
        echo "[diagnose] waiting for health... ${ELAPSED}s elapsed"
    fi
    sleep 5
done
sleep 5

echo "[diagnose] running benchmark: $BENCH_CMD"
bash -c "$BENCH_CMD" 2>&1 | tee "$WORK/bench.log"
BENCH_RC=${PIPESTATUS[0]}
echo "[diagnose] benchmark finished rc=$BENCH_RC"

stop_service
echo "[diagnose] done; exit code reflects the benchmark result"
exit "$BENCH_RC"
