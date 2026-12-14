"""Import torch_npu exports from vLLM --profiler-config without OSCAR manifests."""
import json
import logging
import re
from pathlib import Path


def captures(root):
    root = Path(root).resolve()
    found = set()
    if root.name == 'ASCEND_PROFILER_OUTPUT':
        found.add(root.parent)
    for path in root.rglob('ASCEND_PROFILER_OUTPUT'):
        if path.is_dir():
            found.add(path.parent)
    for path in [root, *root.rglob('*_ascend_pt')]:
        if path.is_dir() and (path.name.endswith('_ascend_pt') or (path / 'FRAMEWORK').is_dir()):
            found.add(path)
    # Also accept an explicitly selected standalone CANN device export.
    # Never infer its rank from directory names or device IDs.
    if not found and (any(root.glob('kernel_details*.csv')) or any(root.glob('op_summary*.csv'))):
        found.add(root)
    return sorted(found)


def capture_rank(source):
    # torch_npu's profiler_info_<rank>.json is explicit distributed-rank metadata.
    # PID, device ID and directory traversal order are NOT rank identifiers.
    ranks = set()
    for path in source.glob('profiler_info*.json'):
        match = re.fullmatch(r'profiler_info_(\d+)\.json', path.name)
        if match:
            ranks.add(int(match[1]))
        try:
            info = json.loads(path.read_text())
            value = info.get('rank_id')
            if type(value) is int and value >= 0:
                ranks.add(value)
        except (ValueError, OSError, AttributeError) as exc:
            logging.getLogger(__name__).warning('Cannot read rank metadata from %s: %s', path, exc)
    return next(iter(ranks)) if len(ranks) == 1 else None


def evidence(root, rank=None, skip_trace=False, window=None):
    from tools.profile_report import device_windows, shapes
    from tools.profile_stages import parse_stages
    missing = ['native vLLM capture: workload completion, request/cache/MTP statistics and step shapes unavailable',
               'native capture is an unsegmented interval; not a verified decode/prefill window; no normalized comparison']
    result = dict(run={'source': 'vllm_profiler_config'}, windows=[], missing=missing,
                  transfers={}, transfer_bytes={}, status='PARTIAL')
    sources = captures(root)
    if not sources:
        missing.append('no Ascend captures found; supply torch_profiler_dir or an *_ascend_pt directory')
    for source in sources:
        identity = capture_rank(source)
        if rank is not None and identity != rank:
            if identity is None:
                missing.append(f'{source.name}: rank unknown; omitted by --rank; omit --rank to inspect')
            continue
        reasons = ['step count, shape and host scope metadata unavailable']
        output = source / 'ASCEND_PROFILER_OUTPUT'
        trace = output / 'trace_view.json'
        trace_tasks = []
        if skip_trace:
            reasons.append('trace stage attribution deferred (--skip-trace)')
        elif trace.exists():
            trace_tasks = parse_stages(trace, reasons)
        else:
            reasons.append('trace_view.json missing')
        # A CANN op_summary may live beside ASCEND_PROFILER_OUTPUT under PROF_*.
        for device in device_windows(source, trace_tasks, reasons):
            result['windows'].append(dict(rank=identity, source=str(source),
                window='native', status='PARTIAL', batches=[], steps=None, decode_steps=None,
                shape=shapes([]), host_inclusive_ms={}, host_exclusive_ms={}, **device))
    if rank is not None and not result['windows']:
        missing.append(f'no capture with verified rank={rank}')
    return result


def analyze(root, rank=None, timeout=1800):
    """Reuse bounded SDK export machinery without creating fake capture manifests."""
    from tools.profile_recovery import export_capture
    sources = captures(root)
    if not sources:
        raise ValueError('no Ascend raw captures found')
    for source in sources:
        if rank is not None and capture_rank(source) != rank:
            continue
        export_capture(source, source / 'offline-analysis.log', timeout)
