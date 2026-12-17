"""Read explicitly identified diagnostic sidecars; never guess task joins."""
import json
import re
from pathlib import Path
from statistics import median

from oscar_ascend.internal_breakdown_schema import (
    C16_AIC_PHASES, C16_AIV_PHASES, C16_CURRENT_AIC, C16_CURRENT_AIV,
    C16_CURRENT_LAYOUT, C16_OP, CLOCK_HZ, CLOCK_SOURCE, SCHEMA_ID,
    V1_SCHEMA_ID, V2_SCHEMA_ID, V3_SCHEMA_ID, WAIT_PHASES, current_kv_blocks,
)
from tools.summarize_profile import _percentile

SCAN_PHASES = ('header_read', 'first_pass_load')
KV_PHASES = ('precise_window', 'precise_current', 'bf16_history_kv', 'bf16_probability',
             'bf16_cast', 'publish_kv')
CURRENT_AIC = ('wait_task_kv_current_first', 'wait_task_kv_current_next',
               'wait_task_p_current', 'wait_task_consumed_current')
CURRENT_AIV = ('current_prepare', 'current_dma', 'current_cast_fp32', 'current_finite',
               'current_cast_bf16', 'current_publish')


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
        if data.get('schema_id') not in (V1_SCHEMA_ID, V2_SCHEMA_ID, V3_SCHEMA_ID, SCHEMA_ID):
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
                groups = _actor_groups(record)
                if node.get('op') == C16_OP:
                    try:
                        record['current_kv_breakdown'] = _current_kv_samples(record, groups)
                    except ValueError as exc:
                        record['counters_valid'] = False
                        record['issues'].append(str(exc))
                if record['counters_valid']:
                    record['wait_breakdown'] = {
                        engine: _wait_samples(record, engine, rows) for engine, rows in groups.items()
                    }
            result['nodes'].append(record)
    return result


def _scan_samples(node, rows):
    # Report the sum of the two intervals *within* each actor sample before
    # taking a median. Different cores can have different worst-case samples.
    if node.get('schema_id') not in (V2_SCHEMA_ID, V3_SCHEMA_ID, SCHEMA_ID):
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


def _measured(rows, keys):
    for row in rows:
        counts = row.get('phase_counts')
        if row['total_ticks'] <= 0 or not isinstance(counts, dict):
            return False
        for key in keys:
            if (key not in row['phase_ticks'] or type(counts.get(key)) is not int
                    or counts[key] < 0 or (not counts[key] and row['phase_ticks'][key])):
                return False
    return True


def _describe(node, rows, keys, *, count_keys=None, blocks=None, loaded_rows=None):
    # Aggregate and normalize within one actor sample before computing quantiles.
    count_keys = count_keys or keys
    calls = [sum(row['phase_counts'][key] for key in count_keys) for row in rows]
    ticks = [sum(row['phase_ticks'][key] for key in keys) for row in rows]
    share = [value / row['total_ticks'] for value, row in zip(ticks, rows)]
    values = {'samples_with_calls': sum(value > 0 for value in calls)}
    normalized = {}
    if blocks is not None:
        # A sample can contain several first blocks and no subsequent block.
        # Divide by actual calls before taking quantiles over actor samples.
        for unit, sizes in (('block', blocks), ('call', calls), ('row', loaded_rows)):
            if sizes is not None:
                normalized[unit] = [value / size for value, size in zip(ticks, sizes) if size > 0]
    for label, fraction in (('p50', .5), ('p90', .9)):
        duration = _percentile(ticks, fraction)
        values[label + '_calls'] = round(_percentile(calls, fraction), 3)
        values[label + '_ticks'] = round(duration, 3)
        values[label + '_share'] = round(_percentile(share, fraction), 6)
        if _clock_verified(node):
            values[label + '_us'] = round(duration * 1_000_000 / CLOCK_HZ, 6)
        for unit, distribution in normalized.items():
            if not distribution:
                continue
            per_unit = _percentile(distribution, fraction)
            values[f'{label}_ticks_per_{unit}'] = round(per_unit, 6)
            if _clock_verified(node):
                values[f'{label}_us_per_{unit}'] = round(per_unit * 1_000_000 / CLOCK_HZ, 6)
    return values


def _wait_samples(node, engine, rows):
    active = _active_rows(node, rows)
    result = dict(samples=len(rows), active_samples=len(active))
    if not active:
        return dict(result, status='not_observed', reason='no sampled Q1 computation')
    if node.get('schema_id') not in (V3_SCHEMA_ID, SCHEMA_ID):
        return dict(result, status='unavailable', reason='legacy counters')

    waits = WAIT_PHASES
    wait_groups = {}
    kv_groups = {key: (key,) for key in KV_PHASES}
    if node['schema_id'] == SCHEMA_ID and node.get('op') == C16_OP:
        if active[0].get('current_layout') == C16_CURRENT_LAYOUT:
            layout = C16_CURRENT_AIC if engine == 'AIC' else C16_CURRENT_AIV
        else:
            layout = C16_AIC_PHASES if engine == 'AIC' else C16_AIV_PHASES
        waits = tuple(key for key in layout if key.startswith('wait_'))
        # Keep the v3 aggregates only in the report, never in phase_ticks.
        if engine == 'AIC':
            wait_groups = {
                'wait_task_kv_current': CURRENT_AIC[:2],
                'wait_task_p': ('wait_task_p_current', 'wait_task_p_other'),
                'wait_task_consumed': ('wait_task_consumed_current', 'wait_task_consumed_other'),
            }
        else:
            kv_groups['precise_current'] = CURRENT_AIV[:4]
            kv_groups['bf16_cast'] = ('bf16_cast', 'current_cast_bf16')
            kv_groups['publish_kv'] = ('publish_kv', 'current_publish')
    if not _measured(active, waits):
        return dict(result, status='unavailable', reason='missing or invalid wait counters')
    grouped = {key for keys in wait_groups.values() for key in keys}
    wait_groups.update({key: (key,) for key in waits if key not in grouped})
    kv = {}
    for key, keys in kv_groups.items():
        # Each LoadPrecise has a single parent and up to three inner scopes.
        count_keys = keys[:1] if key == 'precise_current' else keys
        kv[key] = (_describe(node, active, keys, count_keys=count_keys)
                   if _measured(active, keys) else None)
    return dict(result, status='observed', cross_wait_total=_describe(node, active, waits),
                phases={k: _describe(node, active, keys) for k, keys in wait_groups.items()},
                kv_phases=kv)


def _matched_blocks(groups, sizes):
    # A group belongs to just one rank/session/node. Independent sampling caps
    # can leave incomplete triples. Never join actors by proximity or list order.
    candidates = {}
    matched = 0
    for engine, rows in groups.items():
        for row, blocks in zip(rows, sizes[engine]):
            key = tuple(row.get(k) for k in ('node_id', 'core', 'batch', 'sample'))
            if all(type(v) is int and v >= 0 for v in key):
                candidates.setdefault(key, []).append((engine, row, blocks))
    for entries in candidates.values():
        if len(entries) != 3 or {e for e, _, _ in entries} != {'AIC', 'AIV0', 'AIV1'}:
            continue
        ranges = [(r.get('begin_ticks'), r.get('end_ticks')) for _, r, _ in entries]
        if not all(type(a) is int and type(b) is int and 0 <= a < b for a, b in ranges):
            continue
        if max(a for a, _ in ranges) >= min(b for _, b in ranges):
            continue
        if len({count for _, _, count in entries}) != 1:
            raise ValueError('matched C16 actors disagree on current KV block count')
        for key in ('current_direct_blocks', 'current_pipeline_blocks'):
            if len({r['phase_counts'].get(key) for _, r, _ in entries}) != 1:
                raise ValueError('matched C16 actors disagree on ' + key)
        matched += 1
    return matched


def _current_kv_samples(node, groups):
    if node.get('schema_id') != SCHEMA_ID:
        return {e: dict(status='unavailable', reason='legacy counters') for e in groups}
    layouts = [row.get('current_layout', 1) for rows in groups.values() for row in rows]
    if any(layout != layouts[0] for layout in layouts):
        raise ValueError('inconsistent C16 current KV layout')
    extended = C16_CURRENT_LAYOUT in layouts
    aic_keys = CURRENT_AIC + (('wait_task_v_current',) if extended else ())
    sizes = {}
    for engine, rows in groups.items():
        keys = aic_keys if engine == 'AIC' else CURRENT_AIV
        if not _measured(rows, keys):
            raise ValueError('missing or invalid current KV counters')
        sizes[engine] = [current_kv_blocks(row) for row in rows]
    matched = _matched_blocks(groups, sizes)

    result = {}
    for engine, rows in groups.items():
        blocks = [n for n in sizes[engine] if n]
        active = [row for row, n in zip(rows, sizes[engine]) if n]
        summary = dict(samples=len(rows), active_samples=len(active),
                       matched_samples=matched, unmatched_samples=len(rows)-matched)
        result[engine] = summary
        if not active:
            summary.update(status='not_observed', reason='no sampled current KV blocks')
            continue

        metrics = {'blocks': blocks}
        counts = [row['phase_counts'] for row in active]
        if extended:
            metrics['direct_blocks'] = [c['current_direct_blocks'] for c in counts]
            metrics['pipeline_blocks'] = [c['current_pipeline_blocks'] for c in counts]
            metrics['staged_blocks'] = [n - d for n, d in zip(blocks, metrics['direct_blocks'])]
        if engine == 'AIC':
            summary['first_only_samples'] = sum(c['wait_task_kv_current_next'] == 0 for c in counts)
        else:
            if extended:
                metrics['zero_skip'] = [c['current_zero_skip'] for c in counts]
            # Out-of-range token errors skip DMA without taking the empty-row branch.
            metrics['loaded'] = [c['current_dma'] for c in counts]
            metrics['empty'] = [r['current_empty'] for r in active]
            metrics['skipped'] = [c['current_prepare'] - c['current_dma'] - r['current_empty']
                                  for r, c in zip(active, counts)]
            metrics['rows'] = [r['current_rows'] for r in active]
        for name, values in metrics.items():
            summary[name] = dict(p50=round(_percentile(values, .5), 3),
                                 p90=round(_percentile(values, .9), 3))
        keys = aic_keys if engine == 'AIC' else CURRENT_AIV
        summary.update(status='observed', phases={})
        for key in keys:
            # Each live row is checked. Direct blocks bypass publication.
            loaded_rows = metrics['rows'] if key in ('current_dma', 'current_cast_fp32', 'current_finite') else None
            summary['phases'][key] = _describe(node, active, (key,), blocks=blocks, loaded_rows=loaded_rows)
        # Keep separate from the non-overlapping phases. A faster K-ready
        # signal can shift wait time to V-ready. Compare the sum per actor.
        if engine == 'AIC':
            kv_waits = CURRENT_AIC[:2] + (('wait_task_v_current',) if extended else ())
            summary['kv_wait_total'] = _describe(node, active, kv_waits, blocks=blocks)
        else:
            summary['producer_total'] = _describe(node, active, CURRENT_AIV,
                                                  count_keys=('current_prepare',), blocks=blocks)
    return result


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
                if node.get('op') == C16_OP:
                    current = node.get('current_kv_breakdown', {}).get(
                        engine, dict(status='unavailable', reason='missing current KV breakdown'))
                    output.append('    CURRENT_KV_BREAKDOWN '+engine+' '+json.dumps(current, separators=(',', ':')))
                summary = node.get('wait_breakdown', {}).get(engine) or _wait_samples(node, engine, rows)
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
            if node.get('op') == C16_OP:
                output.append('    C16_SCAN '+engine+' '+_scan_samples(node, rows))
            output.append('    PHASE_PER_ACTOR '+json.dumps(units,separators=(',',':')))
    output.append('  Full per-core samples/source identities retained in JSON; closed native operators expose placement/PMU only.')
    return output
