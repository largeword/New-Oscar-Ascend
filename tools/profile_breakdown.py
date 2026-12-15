"""Read explicitly identified diagnostic sidecars; never guess task joins."""
import json
import re
from pathlib import Path
from statistics import median

from oscar_ascend.internal_breakdown_schema import (
    CLOCK_HZ, CLOCK_SOURCE, SCHEMA_ID, V1_SCHEMA_ID, V2_SCHEMA_ID, WAIT_PHASES,
)
from tools.summarize_profile import _percentile

SCAN_PHASES = ('header_read', 'first_pass_load')
KV_PHASES = ('precise_window', 'precise_current', 'bf16_history_kv', 'bf16_probability', 'bf16_cast')


def evidence(root, run, rank=None):
    result={'schema_id':'oscar_internal_report_v1','sessions':[], 'nodes':[], 'missing':[],
            'task_join':'unavailable: no exact exported launch ID mapping',
            'overhead':'unavailable: matched uninstrumented/instrumented call durations required'}
    directory=Path(root)/'internal'
    session_id,capture_id=run.get('session_id'),run.get('capture_id')
    paths=sorted(directory.glob('rank-*-pid-*/session-*.json'))
    if not paths:
        result['missing'].append('no internal sidecars; native closed operator phases are unavailable')
        return result
    for path in paths:
        try:
            data=json.loads(path.read_text())
        except (OSError,ValueError):
            result['missing'].append('unreadable sidecar: '+str(path));continue
        if (not session_id or not capture_id or data.get('session_id')!=session_id
                or data.get('capture_id')!=capture_id):
            result['missing'].append('unlinked sidecar identity: '+str(path));continue
        if rank is not None and data.get('rank')!=rank:
            continue
        if data.get('schema_id') not in (V1_SCHEMA_ID, V2_SCHEMA_ID, SCHEMA_ID):
            result['missing'].append('unsupported internal schema: '+str(path));continue
        result['sessions'].append({k:data.get(k) for k in ('session_id','capture_id','rank','pid','status','source_sha256','clock_hz')})
        if data.get('status')!='complete':
            result['missing'].append('internal capture incomplete: '+str(path))
        nodes=data.get('nodes',[])
        if not isinstance(nodes,list):
            result['missing'].append('invalid node list: '+str(path));continue
        for node in nodes:
            if not isinstance(node,dict):
                result['missing'].append('invalid node record: '+str(path));continue
            valid=node.get('counters_valid') is True and data.get('status')=='complete'
            issues=list(node.get('issues',[]))
            actors=node.get('actors',[])
            if not isinstance(actors,list) or any(not isinstance(a,dict) for a in actors):
                actors=[];valid=False;issues.append('invalid actor records')
            for actor in actors:
                total,other=actor.get('total_ticks'),actor.get('other_ticks')
                phases=actor.get('phase_ticks')
                if (type(total) is not int or total<0 or type(other) is not int or other<0
                        or not isinstance(phases,dict)
                        or any(type(v) is not int or v<0 for v in phases.values())
                        or isinstance(phases,dict) and sum(phases.values())+other!=total
                        or actor.get('valid') is False):
                    valid=False;issues.append('actor phase closure/clock invalid')
            # A valid record must identify a source and call site; time proximity
            # is never used to connect it to native profiler kernels.
            if not node.get('site_id') or not re.fullmatch('[0-9a-f]{64}',str(node.get('source_sha256',''))):
                valid=False;issues.append('source/call identity missing')
            record = dict(node,rank=data.get('rank'),pid=data.get('pid'),
                schema_id=data['schema_id'],
                session_id=session_id,capture_id=capture_id,counters_valid=valid,issues=issues,
                actors=actors,clock_hz=data.get('clock_hz'),clock_source=data.get('clock_source'),sidecar=str(path))
            if valid and str(node.get('op', '')).startswith('attention_cv_'):
                record['wait_breakdown'] = {
                    engine: _wait_samples(record, rows) for engine, rows in _actor_groups(record).items()
                }
            result['nodes'].append(record)
    return result


def _scan_samples(node, rows):
    # Report the sum of the two intervals *within* each actor sample before
    # taking a median. Different cores can have different worst-case samples.
    if node.get('schema_id') not in (V2_SCHEMA_ID, SCHEMA_ID):
        return 'unavailable (legacy counters)'
    for row in rows:
        counts = row.get('phase_counts')
        if not isinstance(counts, dict) or any(
                key not in row['phase_ticks'] or type(counts.get(key)) is not int
                or counts[key] < 0 for key in SCAN_PHASES):
            return 'unavailable (missing or invalid scan counters)'
    values = {key: {
        'median_calls': median(row['phase_counts'][key] for row in rows),
        'median_ticks': median(row['phase_ticks'][key] for row in rows),
    } for key in SCAN_PHASES}
    values['median_combined_ticks'] = median(
        sum(row['phase_ticks'][key] for key in SCAN_PHASES) for row in rows)
    return json.dumps(values, separators=(',', ':'))


def _actor_groups(node):
    groups = {}
    for row in node.get('actors', []):
        raw = row.get('engine', 'UNKNOWN')
        engine = {0: 'AIC', 1: 'AIV0', 2: 'AIV1'}.get(raw, str(raw))
        groups.setdefault(engine, []).append(row)
    return groups


def _clock_verified(node):
    return node.get('clock_hz') == CLOCK_HZ and node.get('clock_source') == CLOCK_SOURCE


def _active_rows(node, rows):
    # Q1 may have no real work in the first bounded launches. Do not fold
    # the cost of those empty actors into the useful Q1 latency distribution.
    if node.get('op') != 'attention_cv_official_decode_q1_out':
        return rows
    # At Q1/GQA6 only AIV0 has active softmax rows. AIV1 still loads,
    # dequantizes and publishes its half of the same KV tile.
    work = ('qk', 'pv', 'softmax_compute', 'softmax_math', 'publish_kv', 'unpack_k', 'unpack_v',
            'precise_load', 'precise_window', 'precise_current')
    return [row for row in rows if isinstance(row.get('phase_counts'), dict)
            and any(type(row['phase_counts'].get(k)) is int and row['phase_counts'][k] > 0
                    for k in work)]


def _wait_samples(node, rows):
    active = _active_rows(node, rows)
    result = dict(samples=len(rows), active_samples=len(active))
    if not active:
        return dict(result, status='not_observed', reason='no sampled Q1 computation')
    if node.get('schema_id') != SCHEMA_ID:
        return dict(result, status='unavailable', reason='legacy counters')

    def measured(key):
        for row in active:
            counts = row.get('phase_counts')
            if (row['total_ticks'] <= 0 or not isinstance(counts, dict)
                    or key not in row['phase_ticks'] or type(counts.get(key)) is not int
                    or counts[key] < 0 or (not counts[key] and row['phase_ticks'][key])):
                return False
        return True

    if not all(measured(key) for key in WAIT_PHASES):
        return dict(result, status='unavailable', reason='missing or invalid wait counters')

    def describe(keys):
        # Compute total wait and share within each sample before taking any
        # quantile. This derived total is deliberately outside phase_ticks.
        calls = [sum(row['phase_counts'][key] for key in keys) for row in active]
        ticks = [sum(row['phase_ticks'][key] for key in keys) for row in active]
        share = [value / row['total_ticks'] for value, row in zip(ticks, active)]
        values = {'samples_with_calls': sum(value > 0 for value in calls)}
        for label, fraction in (('p50', .5), ('p90', .9)):
            duration = _percentile(ticks, fraction)
            values[label + '_calls'] = round(_percentile(calls, fraction), 3)
            values[label + '_ticks'] = round(duration, 3)
            values[label + '_share'] = round(_percentile(share, fraction), 6)
            if _clock_verified(node):
                values[label + '_us'] = round(duration * 1_000_000 / CLOCK_HZ, 6)
        return values

    return dict(result, status='observed', cross_wait_total=describe(WAIT_PHASES),
                phases={key: describe((key,)) for key in WAIT_PHASES},
                kv_phases={key: describe((key,)) if measured(key) else None for key in KV_PHASES})


def lines(result, top=10, kernel=None, call=None, actor=None):
    output=['INTERNAL diagnostic actor cycles; sampled instrumentation perturbs pipeline overlap.',
        '  Task joins: '+result['task_join'], '  Instrumentation overhead: '+result['overhead']]
    if result.get('source_run'):
        output.append('  SIDECAR_SOURCE independent diagnostic pass '+result['source_run']+' capture='+str(result.get('source_capture_id')))
    output.extend('  MISSING '+value for value in result['missing'])
    nodes=[n for n in result['nodes'] if (kernel is None or kernel in str(n.get('op','')))
           and (call is None or call==str(n.get('site_id')))]
    for node in nodes[:top]:
        output.append(f"  NODE rank={node['rank']} op={node.get('op')} mode={node.get('mode')} site={node.get('site_id')} valid={node['counters_valid']}")
        if not node['counters_valid']:
            output.append('    INVALID '+json.dumps(node['issues']));continue
        for engine, rows in _actor_groups(node).items():
            if actor is not None and actor!=engine:
                continue
            if str(node.get('op', '')).startswith('attention_cv_'):
                summary = node.get('wait_breakdown', {}).get(engine) or _wait_samples(node, rows)
                if summary.get('phases'):
                    # The JSON report also retains phases with no calls.
                    summary = dict(summary, phases={key: stats for key, stats in summary['phases'].items()
                                                    if stats['samples_with_calls']})
                output.append('    WAIT_BREAKDOWN '+engine+' '+json.dumps(summary, separators=(',', ':')))
                rows = _active_rows(node, rows)
                if not rows:
                    continue
            # Phase shares of sampled actor work, never critical-path latency.
            total=sum(r['total_ticks'] for r in rows)
            phases={};samples={}
            for row in rows:
                for key,value in dict(row['phase_ticks'],other=row['other_ticks']).items():
                    phases[key]=phases.get(key,0)+value
                    samples.setdefault(key,[]).append(value)
            units={k:{'mean_ticks':round(sum(v)/len(v),3),'max_ticks':max(v)} for k,v in samples.items()}
            if _clock_verified(node):
                for values in units.values():
                    values['mean_us']=round(values['mean_ticks']*1_000_000/CLOCK_HZ,6)
                    values['max_us']=values['max_ticks']*1_000_000/CLOCK_HZ
            output.append('    ACTOR '+engine+' '+json.dumps({'records':len(rows),
                'max_actor_ticks':max(r['total_ticks'] for r in rows),
                'phase_work_share':{k:round(v/total,5) if total else None for k,v in phases.items()}},separators=(',',':')))
            if node.get('op') == 'attention_cv_official_pipeline_cluster16_out':
                output.append('    C16_SCAN '+engine+' '+_scan_samples(node, rows))
            output.append('    PHASE_PER_ACTOR '+json.dumps(units,separators=(',',':')))
    output.append('  Full per-core samples/source identities retained in JSON; closed native operators expose placement/PMU only.')
    return output
