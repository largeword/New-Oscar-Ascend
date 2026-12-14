"""Offline bounded text report. Missing evidence is never interpreted as zero cost."""
import argparse
import json
import math
import re
import subprocess
from collections import defaultdict
from pathlib import Path


def gauges(text):
    result = {}
    for line in str(text).splitlines():
        match = re.match(r'^(vllm:num_requests_(?:running|waiting))(?:\{[^}]*\})?\s+([0-9.eE+-]+)', line)
        if match:
            result[match[1]] = result.get(match[1], 0) + float(match[2])
    return result


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def reconcile(tasks, traces):
    from tools.summarize_timer import _join_key, _compatible
    if not traces:
        stages = {'unknown': math.fsum(t['duration_ms'] for t in tasks)} if tasks else {}
        return stages, dict(tasks=len(tasks), matched=0)
    lookup = defaultdict(list)
    for row in traces:
        if (key := _join_key(row)) is not None:
            lookup[key].append(row)
    owners = defaultdict(list)
    for row in tasks:
        owners[_join_key(row)].append(row)
    stages = defaultdict(float)
    matched = 0
    for row in tasks:
        matches = [t for t in lookup.get(_join_key(row), []) if _compatible(row, t)]
        if len(matches) == 1 and sum(_compatible(t, matches[0]) for t in owners[_join_key(row)]) != 1:
            matches = []
        phase = matches[0]['phase'] if len(matches) == 1 else 'unknown'
        matched += len(matches) == 1
        stages[phase] += row['duration_ms']
    return dict(stages), dict(tasks=len(tasks), matched=matched)


def interval_stats(tasks):
    """Task, union and >=2-active duration on a single device clock, in ms."""
    result = dict(busy_union_ms=None, overlap_ms=None, span_ms=None)
    if not tasks or tasks[0].get('device_id') is None:
        return result
    device = tasks[0]['device_id']
    intervals = []
    origin = None
    for row in tasks:
        if row.get('start_ms') is None or row.get('device_id') != device:
            return result
        start = row.get('start_ns')
        if start is None:
            start = round(row['start_ms'] * 1e6)
        if origin is None:
            origin = start
        offset = (start - origin) / 1e6
        intervals.append((offset, offset + row['duration_ms']))
    intervals.sort()
    end = overlap_end = intervals[0][0]
    union = overlap = 0.0
    for start, stop in intervals:
        if start < end:
            # Intersect this interval with the preceding union, counting
            # triple or higher overlap just once.
            common = min(stop, end)
            overlap += max(0.0, common - max(start, overlap_end))
            overlap_end = max(overlap_end, common)
        union += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return dict(busy_union_ms=union, overlap_ms=overlap, span_ms=end - intervals[0][0])


def kernel_stats(tasks, span_ms=None):
    from tools.summarize_timer import _counter_stats
    groups = defaultdict(list)
    for row in tasks:
        groups[row['name']].append(row)
    result = {}
    for name, rows in groups.items():
        values = sorted(r['duration_ms'] for r in rows)
        def percentile(q):
            index = (len(values)-1)*q
            lo = int(index)
            return values[lo]+(values[min(lo+1,len(values)-1)]-values[lo])*(index-lo)
        total = math.fsum(values)
        timing = interval_stats(rows)
        union = timing['busy_union_ms']
        result[name] = dict(count=len(rows), total_ms=total, mean_ms=total/len(rows),
                            p50_ms=percentile(.5), p95_ms=percentile(.95), max_ms=values[-1],
                            window_coverage_pct=100 * union / span_ms if span_ms and union is not None else None,
                            counters=_counter_stats(rows), **timing)
    return result


def device_windows(directory, traces, reasons):
    """Share one export selection, identity and time basis across both importers."""
    from tools.profile_engines import read_tasks, task_exports, audit, aicpu_exports, unique_tasks
    reasons = list(reasons)
    files = task_exports(directory, reasons)
    if len(files) != 1:
        reasons.append(f'expected one usable device export, found {len(files)}; use --analyze for raw data')
    primary = files[0] if len(files) == 1 else None
    groups = defaultdict(list)
    if primary:
        for row in read_tasks(primary, reasons):
            groups[row['device_id']].append(row)
    auxiliary = aicpu_exports(directory, files, reasons)
    cpu_traces = [row for row in traces if row.get('placement', {}).get('engine') == 'AI_CPU']
    for row in [*auxiliary, *cpu_traces]:
        groups.setdefault(row.get('device_id'), [])
    if not groups:
        groups[None] = []
    for device, rows in groups.items():
        missing = list(reasons)
        tasks = unique_tasks(rows)
        timeline = interval_stats(tasks)
        if timeline['busy_union_ms'] is None:
            missing.append('device/timestamp coverage incomplete; busy union unavailable')
        if not any(t['counters'] for t in tasks):
            missing.append('numeric PMU counters missing')
        stages, attribution = reconcile(tasks, traces)
        if not stages or stages.get('unknown', 0):
            missing.append('target/draft device attribution incomplete')
        families = defaultdict(float)
        for task in tasks:
            families[task['phase']] += task['duration_ms']
        stats = kernel_stats(tasks, timeline['span_ms'])
        yield dict(device_id=device, task_export=str(primary) if primary else None,
                   task_sum_ms=math.fsum(t['duration_ms'] for t in tasks) if tasks else None,
                   task_records=len(tasks), duplicates_excluded=len(rows) - len(tasks),
                   kernels={k:v['total_ms'] for k,v in stats.items()}, kernel_stats=stats,
                   attribution=attribution, families=dict(families), stages=stages,
                   placement=audit(rows, [t for t in cpu_traces if t.get('device_id') == device],
                                   [t for t in auxiliary if t.get('device_id') == device], primary=tasks),
                   missing=missing, **timeline)


def shapes(steps):
    buckets = defaultdict(int)
    fields = defaultdict(list)
    inconsistent = 0
    for step in steps:
        meta = step.get('metadata', {})
        buckets[meta.get('bucket', 'unknown')] += 1
        for key in ('request_count', 'context_min', 'context_max', 'scheduled_prompt_tokens', 'scheduled_decode_requests'):
            if meta.get(key) is not None:
                fields[key].append(meta[key])
        inconsistent += bool(meta.get('bucket') == 'decode' and meta.get('scheduled_prompt_requests'))
    return dict(buckets=dict(buckets), fields={k:dict(min=min(v),max=max(v),samples=len(v)) for k,v in fields.items()},
                inconsistent_steps=inconsistent, exact_shape_match='unverified')


def evidence(root, rank=None, skip_trace=False, window=None):
    from tools.profile_recovery import exclusive_scopes as _exclusive_scopes
    from tools.profile_stages import parse_stages
    root = Path(root)
    captures = root if root.name == 'profiles' else root / 'profiles'
    if not any(captures.glob('rank*/**/window.json')) and not (captures.parent / 'run.json').exists():
        from tools.profile_native import evidence as native_evidence
        result = native_evidence(root, rank, skip_trace, window)
        owner = read(captures.parent / 'kernel-breakdown-run.json', {})
        if owner:
            result['diagnostic_run'] = owner
            from tools.profile_breakdown import evidence as internal_evidence
            result['internal'] = internal_evidence(captures.parent, owner, rank)
        return result
    run = read(captures.parent / 'run.json', {})
    result = dict(run=run, windows=[], missing=[], transfers={})
    if run.get('status') != 'finished':
        result['missing'].append('workload not confirmed finished')
    selected_window = window
    for path in sorted(captures.glob('rank*/**/window.json')):
        if selected_window not in (None, 'all') and path.parent.name != selected_window:
            continue
        raw = read(path)
        if not isinstance(raw, dict):
            result['missing'].append(f'unreadable manifest: {path}')
            continue
        if rank is not None and raw.get('rank') != rank:
            continue
        print(f'[profile-report] reading {path.parent}', flush=True)
        missing = []
        recorded = [s for s in raw.get('steps', []) if s.get('recorded')]
        for pattern in ('op_statistic*.csv', 'api_statistic*.csv'):
            files = list(path.parent.rglob(pattern))
            if not any(p.stat().st_size > 0 for p in files):
                missing.append(pattern + ' missing')
        traces = sorted(path.parent.rglob('trace_view.json'))
        trace_tasks = []
        if skip_trace:
            missing.append('trace stage attribution deferred (--skip-trace)')
        elif len(traces) != 1:
            missing.append(f'expected one trace_view export, found {len(traces)}')
        else:
            trace_tasks = parse_stages(traces[0], missing)
        if raw.get('status') != 'captured':
            missing.append('capture status: '+str(raw.get('status', 'unknown')))
        if path.parent.name == 'early' and sum(s.get('metadata', {}).get('bucket') in ('prefill', 'mixed') for s in recorded) < 8:
            missing.append('early_quota_unmet: mixed window, not clean prefill')
        for flag in ('unexpected_graph_capture', 'error', 'dropped_scopes'):
            if any(s.get(flag) for s in raw.get('steps', [])):
                missing.append(flag)
        host, exclusive = defaultdict(float), defaultdict(float)
        for step in recorded:
            for name, value in _exclusive_scopes(step.get('scopes', [])).items():
                exclusive[name] += value
            # Host scopes have independent monotonic timestamps and are not device time.
            for scope in step.get('scopes', []):
                if 'end_ns' in scope:
                    host[scope['phase']] += (scope['end_ns']-scope['start_ns'])/1e6
        for device in device_windows(path.parent, trace_tasks, missing):
            window = dict(
                rank=raw['rank'], window=path.parent.name, status='PARTIAL' if device['missing'] else 'captured',
                batches=[s.get('batch_id') for s in recorded], steps=len(recorded),
                decode_steps=sum(s['metadata']['bucket'] == 'decode' and
                                 s['metadata'].get('scheduled_decode_requests', 0) >= s.get('min_decode_requests', 24)
                                 for s in recorded),
                shape=shapes(recorded), host_inclusive_ms=dict(host), host_exclusive_ms=dict(exclusive),
                setup_ms=raw.get('setup_ms'), finalize_ms=raw.get('finalize_ms'), **device)
            result['windows'].append(window)
    if run.get('mode') != 'control':
        for name in ('early', 'decode'):
            windows = [w for w in result['windows'] if w['window'] == name]
            if {w['rank'] for w in windows} != set(range(run.get('expected_ranks', 4))):
                result['missing'].append(name + ': incomplete rank coverage')
            if windows and any(w['batches'] != windows[0]['batches'] for w in windows):
                result['missing'].append(name + ': rank batch IDs differ')
    for path in captures.glob('rank*/transfers.json'):
        result['transfers'][path.parent.name] = read(path, {})
    result['transfer_bytes'] = {}
    seen = set()
    cutoff_time = run.get('workload', {}).get('cutoff_wall_time', float('inf'))
    for path in (captures.parent / 'service' / 'offload').glob('*.jsonl'):
        for line in path.open():
            try:
                row = json.loads(line)
            except ValueError:
                result['missing'].append('truncated offload journal')
                continue
            if row.get('event') != 'TRANSFER_COMPLETE' or row.get('wall_time', 0) > cutoff_time:
                continue
            identity = (row.get('rank'), row.get('event_id'))
            if identity in seen:
                continue
            seen.add(identity)
            key = f"rank{row.get('rank')}:{row.get('operation')}"
            value = result['transfer_bytes'].setdefault(key, dict(count=0, bytes=0, file_restore_bytes=0))
            for field in ('bytes', 'file_restore_bytes'):
                value[field] += row.get(field, 0)
            value['count'] += 1
    cutoff = read(captures / 'statistics-cutoff.json')
    stats = captures.parent / 'service' / 'statistics'
    if cutoff and stats.exists():
        combined = captures.parent / 'benchmark-statistics.jsonl'
        cached = {}
        with combined.open('w') as output:
            for path in sorted(stats.glob('*.jsonl')):
                for line in path.open():
                    try:
                        row = json.loads(line)
                    except ValueError:
                        result['missing'].append('truncated statistics journal')
                        continue
                    if row.get('run_id') == cutoff['run_id'] and row.get('sequence', 0) <= cutoff['sequence']:
                        output.write(json.dumps(row)+'\n')
                        if row.get('event') == 'REQUEST_COMPLETE':
                            cached[row.get('request_key')] = row.get('cached_tokens')
        from tools.analyze_cache_reuse import analyze as cache
        from tools.analyze_mtp import analyze as mtp
        result['cache'] = cache(combined)
        result['cache_hit_check'] = dict(status='violated' if any(v and v > 0 for v in cached.values()) else 'verified' if cached and all(v is not None for v in cached.values()) else 'unknown', requests=len(cached), cached_tokens=sum(v or 0 for v in cached.values()))
        result['mtp'] = mtp(combined)
    else:
        result['missing'].append('pre-flush statistics cutoff missing')
    result['status'] = 'PARTIAL' if result['missing'] or any(w['missing'] for w in result['windows']) else 'COMPLETE'
    return result


def attach_internal(result, directory, rank):
    """Explicit sidecar selection is independent evidence, never a task join."""
    from tools.profile_breakdown import evidence as internal_evidence
    directory = Path(directory)
    owner_root = directory.parent if directory.name == 'internal' else directory
    owner = read(owner_root / 'kernel-breakdown-run.json', {})
    result['internal'] = internal_evidence(owner_root, owner, rank)
    result['internal']['source_run'] = str(owner_root)
    result['internal']['source_capture_id'] = owner.get('capture_id')


def _time(value):
    return f'{value:.6f}' if value is not None else 'unknown'


def _window_times(window):
    return (f"device={window.get('device_id')} busy_union_ms={_time(window['busy_union_ms'])} "
            f"overlap_ms={_time(window.get('overlap_ms'))} span_ms={_time(window.get('span_ms'))} "
            f"records={window.get('task_records')} duplicates_excluded={window.get('duplicates_excluded')}")


def report(root, rank=None, top=10, section='all', skip_trace=False, kernel=None, call=None, actor=None,
           breakdown_dir=None, engine=None):
    result = evidence(root, rank, skip_trace)
    if breakdown_dir is not None:
        attach_internal(result, breakdown_dir, rank)
    root = Path(root)
    destination = root.parent if root.name == 'profiles' else root
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'profile-report.json').write_text(json.dumps(result, indent=2))
    lines = ['OSCAR_PROFILE_SUMMARY_BEGIN', result['status'] + ': instrumented capture; task sums are not wall time.']
    if rank is not None:
        lines.append(f'ANALYSIS_SCOPE rank={rank}; other ranks not analyzed; full-rank conclusions deferred.')
    if skip_trace:
        lines.append('ANALYSIS_SCOPE trace processing skipped; target/MTP device attribution deferred.')
        lines.append('ENGINE_SCOPE CSV evidence only; trace-only AiCPU coverage unavailable.')
    run = result['run']
    lines.append('WORKLOAD ' + json.dumps(run.get('workload', {}), separators=(',', ':')))
    config = run.get('config', {})
    lines.append('CONFIG ' + json.dumps({k:config.get(k) for k in ('devices', 'max_num_batched_tokens', 'speculative_config')}, separators=(',', ':')))
    offload = config.get('oscar_kv_offload', {})
    lines.append('OFFLOAD ' + (json.dumps({'enabled': None, 'status': 'unknown'}) if run.get('source') == 'vllm_profiler_config' else json.dumps(dict(enabled=bool(offload.get('enabled')), **({k:offload.get(k) for k in ('load_async', 'host_pool_gib', 'file_cache')} if offload.get('enabled') else {})), separators=(',', ':'))))
    if section in ('all', 'reuse') and 'cache' in result:
        cache = result['cache']
        if run.get('scene') == 'accuracy':
            lines.append('NO_HIT_ASSUMPTION '+json.dumps(result.get('cache_hit_check', {'status':'unknown'})))
        lines.append('REUSE '+json.dumps(dict(groups=cache['registered_token_groups'], lookup=cache['lookup_attempt_outcomes']))[:1000])
        for name, values in sorted(cache.get('cohorts', {}).items()):
            means = {metric: values.get(metric, {}).get('mean') for metric in ('ttft_s', 'e2e_s', 'tpot_s')}
            lines.append(f"COHORT {name} n={values['N']} mean=" + json.dumps(means))
        mtp = result.get('mtp', {})
        lines.append('MTP '+json.dumps({k:mtp.get(k) for k in ('accepted', 'drafted', 'events', 'acceptance', 'mean_acceptance_length', 'position_acceptance', 'decode_only', 'warnings')})[:1200])
    for item in result['missing']:
        lines.append('MISSING ' + item)
    windows = [w for w in result['windows'] if rank is None or w['rank'] == rank]
    for w in windows:
        lines.append(f"COVERAGE rank={w['rank']} {w['window']} {w['status']} steps={w['steps']} decode={w['decode_steps']}")
        if w.get('task_export'):
            lines.append(f"  DEVICE_EXPORT {w['task_export']} device={w.get('device_id')}")
        if w.get('source'):
            lines.append(f"  SOURCE {w['source']} device={w.get('device_id')}")
        if w['missing']:
            lines.append('  MISSING ' + '; '.join(w['missing']))
    if section in ('all', 'placement'):
        from tools.profile_engines import lines as placement_lines
        for w in windows:
            lines.append(f"ENGINE_SCOPE rank={w['rank']} window={w['window']} source={w.get('source', 'managed')}")
            lines.extend(placement_lines(w.get('placement', {}), top if section == 'placement' else 3, kernel, engine))
    if section == 'breakdown' or section == 'all' and 'internal' in result:
        from tools.profile_breakdown import lines as internal_lines, evidence as internal_evidence
        data = result.get('internal') or internal_evidence(destination, result.get('diagnostic_run', {}), rank)
        lines.extend(internal_lines(data, top, kernel, call, actor))
    if section in ('all', 'kernels', 'host', 'stages'):
        windows = [w for w in windows if w['task_sum_ms'] is not None]
        # Default details: rank with highest task sum per window, never sum ranks.
        selected = windows if rank is not None or run.get('source') == 'vllm_profiler_config' else [max([w for w in windows if w['window'] == name], key=lambda w:w['task_sum_ms']) for name in sorted({w['window'] for w in windows})]
        for w in selected:
            lines.append(f"DETAIL rank={w['rank']} {w['window']} task_sum_ms={w['task_sum_ms']:.3f} {_window_times(w)}")
            if w.get('source'):
                lines.append(f"  SOURCE {w['source']} device={w.get('device_id')}")
            for key in (['stages', 'families', 'host_exclusive_ms'] if section == 'all' else ['stages'] if section == 'stages' else ['host_exclusive_ms', 'host_inclusive_ms'] if section == 'host' else []):
                lines.append('  '+key+' '+json.dumps({k:round(v,3) for k,v in sorted(w[key].items(), key=lambda x:-x[1])[:top]}))
            if section in ('all', 'kernels'):
                for name, duration in sorted(((n,v) for n,v in w['kernels'].items() if kernel is None or kernel in n), key=lambda x:-x[1])[:top]:
                    stats = w['kernel_stats'][name]
                    lines.append(f"  {duration:.3f} task-ms {name} records={stats['count']} "
                                 f"mean_ms={_time(stats['mean_ms'])} p50_ms={_time(stats['p50_ms'])} "
                                 f"p95_ms={_time(stats['p95_ms'])} union_ms={_time(stats['busy_union_ms'])} "
                                 f"coverage_pct={_time(stats['window_coverage_pct'])}")
    if section in ('all', 'transfers'):
        lines.append('TRANSFER unknown: native capture has no transfer journal' if run.get('source') == 'vllm_profiler_config' else 'TRANSFER disabled/not applicable' if not offload.get('enabled') else 'TRANSFER host elapsed; nested/overlapping phases must not be summed.')
        if section == 'transfers':
            lines.append('TRANSFER_BYTES '+json.dumps({k:v for k,v in result['transfer_bytes'].items() if rank is None or k.startswith(f'rank{rank}:')}))
        for name, phases in sorted(result['transfers'].items()):
            if rank is not None and name != f'rank{rank}':
                continue
            for phase, data in sorted(phases.items(), key=lambda x:-x[1]['total_s'])[:(top if section == 'transfers' else 3)]:
                lines.append(f"  {name} {phase} n={data['count']} total_s={data['total_s']:.3f} max_s={data['max_s']:.3f} failures={data['failed']}")
    return bounded_text(lines, 'OSCAR_PROFILE_SUMMARY_END')


def bounded_text(lines, end, max_lines=200, max_bytes=50*1024):
    out = []
    for line in lines:
        if len(out) >= max_lines-3 or len(('\n'.join(out+[line,end])).encode()) > max_bytes-128:
            out.append('Details omitted; full evidence retained in JSON. Narrow --section/--rank/--kernel.')
            break
        out.append(line)
    return '\n'.join(out+[end])


def compare(candidate, baseline, rank=0, skip_trace=True, top=8, window='decode', pmu=False,
            breakdown_dir=None, kernel=None, call=None, actor=None, engine=None):
    results = {name:evidence(path, rank, skip_trace, window) for name,path in
               (('baseline', baseline), ('oscar', candidate))}
    if breakdown_dir is not None:
        attach_internal(results['oscar'], breakdown_dir, rank)
    lines = ['OSCAR_PROFILE_COMPARISON_BEGIN',
             f'rank={rank}; instrumented task sums, not wall time; exact shapes unverified']
    if skip_trace:
        lines.append('ENGINE_SCOPE CSV evidence only; trace-only AiCPU coverage unavailable.')
    for label, result in results.items():
        for reason in result['missing']:
            lines.append(f'MISSING {label}: {reason}')
        for w in result['windows']:
            if w['task_sum_ms'] is None:
                lines.append(f"MISSING_CAPTURE {label} source={w.get('source', w['window'])}: " + '; '.join(w['missing']))
                continue
            lines.append(f"HEADLINE {label} {w['window']} steps={w['steps']} task_ms={w['task_sum_ms']:.3f} {_window_times(w)}")
    for cw in results['oscar']['windows']:
        matches = [w for w in results['baseline']['windows'] if w['window']==cw['window']]
        peers = [w for w in results['oscar']['windows'] if w['window']==cw['window']]
        device = cw.get('device_id')
        if len(matches) > 1 or len(peers) > 1:
            matches = [w for w in matches if device is not None and w.get('device_id') == device]
            if len(matches) != 1 or sum(w.get('device_id') == device for w in peers) != 1:
                lines.append(f"UNPAIRED {cw['window']} device={device} no unique device match")
                continue
        bw = matches[0] if len(matches) == 1 else None
        if bw:
            from tools.profile_engines import compare_placement
            devices = f"device={device} baseline_device={bw.get('device_id')}"
            cw['baseline_device_id'] = bw.get('device_id')
            cw['placement_comparison'] = compare_placement(cw.get('placement', {}), bw.get('placement', {}))
            lines.append(f'PLACEMENT_COMPARE {devices} exact shape/dtype/format evidence retained; role/mode matching unverified; no inferred Cube requirement.')
        if bw and cw['window'] != 'native' and cw['task_sum_ms'] is not None and bw['task_sum_ms'] is not None:
            names = set(bw['families']) | set(cw['families'])
            delta = {n:round(cw['families'].get(n,0)-bw['families'].get(n,0),3) for n in names}
            lines.append(f"FAMILY_DELTA {cw['window']} {devices} "+json.dumps(delta))
    for label, result in results.items():
        for w in result['windows']:
            if w['task_sum_ms'] is None:
                continue
            lines.append(f"{label} {w['window']} steps={w['steps']} task_ms={w['task_sum_ms']:.3f} busy_ms={w['busy_union_ms']}")
            if w.get('source'):
                lines.append(f"  SOURCE {w['source']} device={w.get('device_id')}")
            from tools.profile_engines import lines as placement_lines
            lines.extend(placement_lines(w.get('placement', {}), 2, kernel, engine))
            lines.append('  FAMILIES '+json.dumps({k:round(v,3) for k,v in sorted(
                w['families'].items(), key=lambda item:-item[1])[:max(1,min(top,20))]}, separators=(',', ':')))
            for name, stats in sorted(((n,v) for n,v in w['kernel_stats'].items() if kernel is None or kernel in n), key=lambda item:-item[1]['total_ms'])[:max(1,min(top,20))]:
                compact = {k:(round(v,6) if isinstance(v, float) else v) for k,v in stats.items() if k != 'counters'}
                lines.append('  '+name+' '+json.dumps(compact, separators=(',', ':')))
    for label, result in results.items():
        if 'internal' in result:
            from tools.profile_breakdown import lines as internal_lines
            lines.append('INTERNAL_SOURCE '+label+' '+str(result['internal'].get('source_run','owned diagnostic run')))
            lines.extend(internal_lines(result['internal'], top, kernel, call, actor))
    # Both sides' operator summaries precede verbose coverage/PMU diagnostics.
    for label, result in results.items():
        for w in result['windows']:
            if w['task_sum_ms'] is None:
                continue
            lines.append(f"DETAIL {label} {w['window']} source={w.get('source', 'managed')}")
            lines.append('  SHAPE '+json.dumps(w['shape'], separators=(',', ':')))
            lines.append('  COVERAGE '+json.dumps(w['missing']))
            lines.append('  STAGES '+json.dumps(w['stages']))
            lines.append('  HOST inclusive elapsed (not CPU time) '+json.dumps(w['host_inclusive_ms']))
            lines.append('  HOST scope coverage '+json.dumps(sorted(w['host_exclusive_ms'])))
            if not pmu:
                continue
            for name, stats in sorted(((n,v) for n,v in w['kernel_stats'].items() if kernel is None or kernel in n), key=lambda item:-item[1]['total_ms'])[:max(1,min(top,20))]:
                counters = [(n,v) for n,v in stats['counters'].items() if 'ratio' in n.lower() and any(k in n.lower() for k in ('mac','vec','scalar','mte'))]
                if counters:
                    lines.append('    PMU '+name+' '+json.dumps(dict(counters), separators=(',', ':')))
    lines.append('Full distributions, PMU counters and coverage retained in profile-comparison.json; use --pmu for terminal counters.')
    destination = Path(candidate)
    if destination.name == 'profiles':
        destination = destination.parent
    (destination/'profile-comparison.json').write_text(json.dumps(results, indent=2))
    return bounded_text(lines, 'OSCAR_PROFILE_COMPARISON_END', 80, 16384)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--window', choices=['decode','early','load','all'], default='decode')
    parser.add_argument('--compare-baseline', type=Path, help='compare existing exports at the same rank (default 0)')
    parser.add_argument('--rank', type=int, choices=range(4))
    parser.add_argument('--top', type=int, default=10)
    parser.add_argument('--pmu', action='store_true', help='append comparison PMU details after both operator summaries')
    parser.add_argument('--section', choices=['all','kernels','stages','host','transfers','reuse','placement','breakdown'], default='all')
    parser.add_argument('--kernel', help='substring filter for placement/internal kernel detail')
    parser.add_argument('--call', '--call-id', dest='call', help='exact internal call site ID')
    parser.add_argument('--actor', help='exact internal actor label, e.g. AIC or AIV0')
    parser.add_argument('--engine', help='measured engine filter (also selects internal actor when --actor is omitted)')
    parser.add_argument('--breakdown-dir', type=Path, help='explicit detailed pass root or its internal directory; never joined by time')
    parser.add_argument('--engine-audit', action='store_true', help='show measured engine placement (alias for --section placement)')
    parser.add_argument('--analyze', action='store_true')
    parser.add_argument('--skip-trace', action='store_true', help='fast CSV/host report; stage attribution explicitly deferred')
    parser.add_argument('--analysis-timeout', type=int, default=1800, help='seconds per raw capture, not for the whole run')
    args = parser.parse_args()
    if args.engine_audit:
        args.section = 'placement'
    if args.compare_baseline is not None:
        if args.analyze:
            parser.error('export each run with --analyze first; comparison reuses existing exports')
        print(compare(args.directory, args.compare_baseline, 0 if args.rank is None else args.rank, args.skip_trace,
            args.top, args.window, args.pmu, args.breakdown_dir, args.kernel, args.call, args.actor or args.engine, args.engine))
        return
    captures = args.directory if args.directory.name == 'profiles' else args.directory / 'profiles'
    if args.analyze:
        run = read(captures.parent / 'run.json', {})
        if not run and not any(captures.glob('rank*/**/window.json')):
            from tools.profile_native import analyze
            if args.analysis_timeout <= 0:
                parser.error('--analysis-timeout must be positive')
            try:
                analyze(args.directory, args.rank, args.analysis_timeout)
            except (ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
                print(f'[profile-analysis] incomplete: {error}; raw data retained', flush=True)
            print(report(args.directory, args.rank, max(1, min(args.top, 20)), args.section, args.skip_trace,
                args.kernel, args.call, args.actor or args.engine, args.breakdown_dir, args.engine))
            return
        if not run.get('lifecycle', {}).get('cleanup_complete') or run.get('resource_release', {}).get('status') != 'passed':
            parser.error('offline SDK analysis requires confirmed owned-service cleanup and NPU memory release')
        from tools.profile_recovery import resume
        if args.analysis_timeout <= 0:
            parser.error('--analysis-timeout must be positive')
        try:
            resume(captures, rank=args.rank, timeout=args.analysis_timeout)
        except (RuntimeError, subprocess.TimeoutExpired) as error:
            print(f'[profile-analysis] incomplete: {error}; raw data retained; rerun the same command', flush=True)
    print(report(args.directory, args.rank, max(1, min(args.top, 20)), args.section, args.skip_trace,
        args.kernel, args.call, args.actor or args.engine, args.breakdown_dir, args.engine))


if __name__ == '__main__':
    main()
