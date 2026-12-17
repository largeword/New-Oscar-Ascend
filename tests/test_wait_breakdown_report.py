"""Host-only v3/v4 report checks with independent actor samples."""
import json

import pytest

from oscar_ascend.internal_breakdown_schema import (
    C16_AIC_PHASES, C16_AIV_PHASES, C16_CURRENT_AIC, C16_CURRENT_AIV,
    C16_CURRENT_LAYOUT, CLOCK_HZ, CLOCK_SOURCE, SCHEMA_ID,
    V1_SCHEMA_ID, V2_SCHEMA_ID, V3_SCHEMA_ID, WAIT_PHASES,
)
from tools.profile_breakdown import evidence, lines


C16 = 'attention_cv_official_pipeline_cluster16_out'
Q1 = 'attention_cv_official_decode_q1_out'


def _actor(a=0, b=0, total=100, engine=0, active=True):
    ticks = dict.fromkeys(WAIT_PHASES, 0)
    ticks.update(header_read=0, first_pass_load=0, qk=0, pv=0, softmax_compute=0)
    ticks[WAIT_PHASES[0]], ticks[WAIT_PHASES[1]] = a, b
    if active:
        ticks['qk' if engine == 0 else 'softmax_compute'] = 1
    return dict(core=0, engine=engine, total_ticks=total, other_ticks=total-sum(ticks.values()),
                phase_ticks=ticks, phase_counts={k: int(v > 0) for k, v in ticks.items()})


def _load(tmp_path, actors, op=C16, schema=SCHEMA_ID, clock_source=CLOCK_SOURCE):
    path = tmp_path/'internal/rank-0-pid-1/session-a.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    node = dict(op=op, mode='eager', site_id='node-1', source_sha256='f'*64,
                counters_valid=True, actors=actors, issues=[])
    path.write_text(json.dumps(dict(
        schema_id=schema, session_id='a', capture_id='b', rank=0, pid=1, status='complete',
        clock_hz=CLOCK_HZ, clock_source=clock_source, nodes=[node])))
    return evidence(tmp_path, dict(session_id='a', capture_id='b'))


def _wait(result, engine='AIC'):
    prefix = f'    WAIT_BREAKDOWN {engine} '
    line, = [line for line in lines(result, actor=engine) if line.startswith(prefix)]
    return json.loads(line[len(prefix):])


def test_wait_distribution_pairs_ticks_and_counts_within_actor(tmp_path):
    # Marginal medians are both 10 while median(total) is 80. Median share
    # is .4, distinct from the ratio of median ticks to median total.
    actors = [_actor(80, 0, 100), _actor(0, 80, 200), _actor(10, 10, 100),
              _actor(5, 0, 100, engine=1)]
    result = _load(tmp_path, actors, schema=V3_SCHEMA_ID)
    summary = _wait(result)
    assert summary['samples'] == 3
    assert summary['cross_wait_total'] == dict(
        samples_with_calls=3, p50_ticks=80, p90_ticks=80, p50_us=1.6, p90_us=1.6,
        p50_share=.4, p90_share=.72, p50_calls=1, p90_calls=1.8)
    first = summary['phases'][WAIT_PHASES[0]]
    assert (first['p50_ticks'], first['p90_ticks'], first['samples_with_calls']) == (10, 66, 2)
    assert _wait(result, 'AIV0')['cross_wait_total']['p50_ticks'] == 5
    node, = result['nodes']
    assert node['wait_breakdown']['AIC']['phases'][WAIT_PHASES[-1]]['p90_ticks'] == 0
    assert node['actors'] == actors
    assert summary['kv_phases']['publish_kv'] is None
    assert 'cross_wait_total' not in node['actors'][0]['phase_ticks']
    assert 'C16_SCAN AIC {' in '\n'.join(lines(result))
    assert _current(result)['status'] == 'unavailable'


def test_precise_and_cast_counters_remain_outside_wait_total(tmp_path):
    actor = _actor(20, 0, engine=1)
    actor['phase_ticks'].update(precise_window=10, precise_current=15, bf16_history_kv=30,
                                bf16_probability=5, bf16_cast=8, publish_kv=4)
    actor['phase_counts'].update(precise_window=1, precise_current=1, bf16_history_kv=4,
                                 bf16_probability=1, bf16_cast=2, publish_kv=3)
    actor['other_ticks'] = actor['total_ticks'] - sum(actor['phase_ticks'].values())
    summary = _wait(_load(tmp_path, [actor], schema=V3_SCHEMA_ID), 'AIV0')
    assert summary['cross_wait_total']['p50_ticks'] == 20
    assert summary['kv_phases']['precise_window']['p50_us'] == .2
    assert summary['kv_phases']['precise_current']['p50_us'] == .3
    assert summary['kv_phases']['bf16_history_kv']['p90_calls'] == 4
    assert summary['kv_phases']['bf16_probability']['p90_share'] == .05
    assert summary['kv_phases']['bf16_cast']['p90_ticks'] == 8
    assert summary['kv_phases']['publish_kv']['p50_ticks'] == 4
    assert summary['kv_phases']['publish_kv']['p90_calls'] == 3


@pytest.mark.parametrize('schema', [V1_SCHEMA_ID, V2_SCHEMA_ID])
def test_legacy_wait_components_unavailable_without_losing_scan(tmp_path, schema):
    actor = dict(engine=0, total_ticks=20, other_ticks=5, phase_ticks={'cross_wait': 15},
                 phase_counts={'cross_wait': 5})
    if schema == V2_SCHEMA_ID:
        actor['phase_ticks'].update(header_read=0, first_pass_load=0)
        actor['phase_counts'].update(header_read=0, first_pass_load=0)
    result = _load(tmp_path, [actor], schema=schema)
    assert _wait(result)['status'] == 'unavailable'
    text = '\n'.join(lines(result))
    assert ('C16_SCAN AIC {' in text) == (schema == V2_SCHEMA_ID)
    assert '"cross_wait":0.75' in text


@pytest.mark.parametrize('op', ['attention_cv_official_resident_cluster4_out',
                                'attention_cv_official_decode_out'])
def test_unverified_clock_exposes_raw_ticks_only(tmp_path, op):
    summary = _wait(_load(tmp_path, [_actor(4, 5)], op=op, clock_source='unknown'))
    assert summary['cross_wait_total']['p50_ticks'] == 9
    assert 'p50_us' not in summary['cross_wait_total']


def test_invalid_wait_counter_is_not_zero_and_support_has_no_wait_report(tmp_path):
    actor = _actor()
    del actor['phase_counts'][WAIT_PHASES[0]]
    assert _wait(_load(tmp_path, [actor], schema=V3_SCHEMA_ID))['status'] == 'unavailable'
    result = _load(tmp_path, [actor], op='store_aligned_int2_out')
    assert 'wait_breakdown' not in result['nodes'][0]
    assert 'WAIT_BREAKDOWN' not in '\n'.join(lines(result))


@pytest.mark.parametrize('phase', ['unpack_k', 'publish_kv', 'softmax_math', 'precise_window', 'precise_current'])
def test_q1_second_vector_lane_can_publish_kv_without_softmax(tmp_path, phase):
    worker = _actor(7, engine=2, active=False)
    worker['phase_counts'][phase] = worker['phase_ticks'][phase] = 1
    worker['other_ticks'] -= 1
    result = _load(tmp_path, [_actor(engine=2, active=False), worker], op=Q1)
    summary = _wait(result, 'AIV1')
    assert (summary['samples'], summary['active_samples']) == (2, 1)
    assert summary['cross_wait_total']['p50_ticks'] == 7


def test_empty_q1_samples_do_not_dilute_useful_work(tmp_path):
    empty = _actor(total=2, active=False)
    result = _load(tmp_path, [empty], op=Q1)
    assert _wait(result)['status'] == 'not_observed'
    assert 'PHASE_PER_ACTOR' not in '\n'.join(lines(result))
    result = _load(tmp_path, [empty, _actor(80), _actor(50, engine=1)], op=Q1)
    summary = _wait(result)
    assert (summary['samples'], summary['active_samples']) == (2, 1)
    assert summary['cross_wait_total']['p50_ticks'] == 80
    assert _wait(result, 'AIV0')['cross_wait_total']['p50_ticks'] == 50
    assert len(result['nodes'][0]['actors']) == 3


def _current(result, engine='AIC'):
    prefix = f'    CURRENT_KV_BREAKDOWN {engine} '
    line, = [line for line in lines(result, actor=engine) if line.startswith(prefix)]
    return json.loads(line[len(prefix):])


def _v4(engine, blocks=1, *, empty=0, skipped=0, sample=0):
    counts = dict.fromkeys(C16_AIC_PHASES if engine == 0 else C16_AIV_PHASES, 0)
    row = dict(core=0, node_id=1, sample=sample, engine=engine, batch=4, total_ticks=1000,
               begin_ticks=1000, end_ticks=2000, phase_counts=counts)
    if engine == 0:
        counts.update(wait_task_kv_current_first=int(blocks > 0),
                      wait_task_kv_current_next=max(0, blocks-1),
                      wait_task_p_current=blocks, wait_task_consumed_current=blocks,
                      wait_task_p_other=2, wait_task_consumed_other=3)
    else:
        attempts = blocks * 16
        valid = attempts - empty - skipped
        counts.update(current_prepare=attempts, current_dma=valid, current_cast_fp32=valid,
                      current_finite=valid, current_cast_bf16=attempts, current_publish=attempts,
                      bf16_cast=2, publish_kv=4, wait_round_done=1)
        row.update(current_empty=empty, current_rows=valid*16)
    return dict(row, phase_ticks=counts.copy(), other_ticks=1000-sum(counts.values()))


def _extended(engine, direct=1):
    row = _v4(engine, blocks=2)
    row["current_layout"] = C16_CURRENT_LAYOUT
    names = C16_CURRENT_AIC if not engine else C16_CURRENT_AIV
    counts = {key: row["phase_counts"].get(key, 0) for key in names}
    if not engine:
        counts["wait_task_v_current"] = 2 - direct
    else:
        counts.update(current_publish=16*(2-direct), current_cast_bf16=16*(2-direct))
    ticks = counts.copy()
    counts.update(current_pipeline_blocks=2, current_direct_blocks=direct)
    if engine:
        counts["current_zero_skip"] = 32
    return dict(row, phase_counts=counts, phase_ticks=ticks, other_ticks=1000-sum(ticks.values()))


def test_current_extended_pairs_direct_and_pipeline_and_splits_waits(tmp_path):
    result = _load(tmp_path, [_extended(e) for e in (0, 1, 2)])
    cube, lane = _current(result), _current(result, "AIV1")
    assert cube["matched_samples"] == 1
    assert cube["phases"]["wait_task_v_current"]["p50_calls"] == 1
    assert cube["kv_wait_total"]["p50_ticks_per_block"] == 1.5
    assert _wait(result)["cross_wait_total"]["p50_ticks"] == 12
    assert [cube[key]["p50"] for key in ("pipeline_blocks", "direct_blocks", "staged_blocks")] == [2, 1, 1]
    assert lane["zero_skip"]["p50"] == 32
    assert lane["phases"]["current_finite"]["p50_calls"] == 32
    assert lane["phases"]["current_publish"]["p50_calls"] == 16
    assert lane["producer_total"]["p50_ticks_per_block"] == 80


def test_current_extended_rejects_inconsistent_direct_blocks(tmp_path):
    actors = [_extended(0), _extended(1, direct=2), _extended(2)]
    node, = _load(tmp_path, actors)["nodes"]
    assert not node["counters_valid"] and "current_direct_blocks" in str(node["issues"])


@pytest.mark.parametrize("error", ["layout", "clock", "zero_skip", "finite", "publish", "direct"])
def test_invalid_current_routes_cannot_claim_reduced_work(tmp_path, error):
    actor = _extended(2)
    if error == "layout":
        actor["current_layout"] = []
    elif error == "clock":
        actor["phase_ticks"]["current_direct_blocks"] = 1
        actor["other_ticks"] -= 1
    elif error == "zero_skip":
        actor["phase_counts"]["current_zero_skip"] = 30
    elif error == "finite":
        actor["phase_counts"]["current_finite"] = 16
    elif error == "publish":
        actor["phase_counts"]["current_publish"] = 32
    else:
        del actor["phase_counts"]["current_direct_blocks"]
    result = _load(tmp_path, [actor])
    assert not result["nodes"][0]["counters_valid"]
    assert "CURRENT_KV_BREAKDOWN" not in "\n".join(lines(result))


def test_current_wait_and_load_totals_keep_legacy_call_semantics(tmp_path):
    actors = [_v4(0, 2), _v4(1, 2, empty=10, skipped=2), _v4(2, 2, empty=12)]
    result = _load(tmp_path, actors)
    node, = result['nodes']
    assert node['actors'] == actors
    current = _current(result)
    assert current['matched_samples'] == 1 and current['unmatched_samples'] == 0
    assert current['blocks']['p50'] == 2
    assert 'direct_blocks' not in current and 'wait_task_v_current' not in current['phases']
    first = current['phases']['wait_task_kv_current_first']
    assert first['p50_calls'] == first['p90_ticks'] == 1
    waits = _wait(result)
    assert waits['phases']['wait_task_kv_current']['p50_ticks'] == 2
    assert waits['phases']['wait_task_p']['p50_calls'] == 4
    assert waits['phases']['wait_task_consumed']['p50_calls'] == 5
    assert waits['cross_wait_total']['p50_calls'] == 11
    lane = _current(result, 'AIV0')
    assert [lane[k]['p50'] for k in ('loaded', 'empty', 'skipped', 'rows')] == [20, 10, 2, 320]
    assert lane['phases']['current_dma']['p50_us_per_block'] == .2
    assert lane['phases']['current_dma']['p50_us_per_call'] == .02
    assert lane['phases']['current_cast_fp32']['p50_ticks_per_row'] == .0625
    assert lane['phases']['current_finite']['p90_us_per_row'] == .00125
    assert 'p50_ticks_per_row' not in lane['phases']['current_publish']
    assert lane['phases']['current_publish']['p90_ticks_per_block'] == 16
    assert lane['phases']['current_finite']['p50_share'] == .02
    assert _current(result, 'AIV1')['skipped']['p50'] == 0
    waits = _wait(result, 'AIV0')
    assert waits['cross_wait_total']['p50_ticks'] == 1
    assert waits['kv_phases']['precise_current']['p50_ticks'] == 32+3*20
    assert waits['kv_phases']['precise_current']['p50_calls'] == 32
    assert waits['kv_phases']['bf16_cast']['p50_calls'] == 34
    assert waits['kv_phases']['publish_kv']['p50_calls'] == 36
    assert waits['kv_phases']['publish_kv']['p90_ticks'] == 36
    assert actors[1]['phase_ticks']['publish_kv'] == 4


def test_current_normalizes_before_quantiles_and_excludes_zero_block_samples(tmp_path):
    actors = [_v4(0, n, sample=i) for i, n in enumerate((0, 1, 2, 4))]
    for actor, value in zip(actors[1:], (50, 100, 40)):
        actor['phase_ticks']['wait_task_kv_current_first'] = value
        actor['other_ticks'] -= value - 1
    result = _load(tmp_path, actors, clock_source='unknown')
    summary = _current(result)
    assert (summary['samples'], summary['active_samples']) == (4, 3)
    assert summary['first_only_samples'] == 1
    assert summary['unmatched_samples'] == 4
    first = summary['phases']['wait_task_kv_current_first']
    assert first['p50_ticks'] == 50 and first['p50_ticks_per_block'] == 50
    assert summary['phases']['wait_task_kv_current_next']['p50_ticks_per_call'] == 1
    assert 'p50_us' not in first and 'p90_us_per_block' not in first
    assert _current(_load(tmp_path, [actors[0]]))['status'] == 'not_observed'
    empty = _current(_load(tmp_path, [_v4(2, empty=16)]), 'AIV1')
    assert empty['status'] == 'observed' and empty['loaded']['p50'] == 0
    assert 'p50_ticks_per_row' not in empty['phases']['current_dma']
    assert 'p50_ticks_per_call' not in empty['phases']['current_dma']
    assert empty['phases']['current_publish']['p50_calls'] == 16


@pytest.mark.parametrize('change', ['ambiguous', 'sample', 'core', 'node_id', 'batch', 'disjoint',
                                    'no_intervals', 'missing_end'])
def test_current_does_not_join_incomplete_or_ambiguous_samples(tmp_path, change):
    actors = [_v4(0), _v4(1, 2), _v4(2)]
    if change == 'ambiguous':
        actors.append(_v4(1))
    elif change == 'disjoint':
        actors[1].update(begin_ticks=2000, end_ticks=3000)
    elif change == 'no_intervals':
        for actor in actors:
            del actor['begin_ticks'], actor['end_ticks']
    elif change == 'missing_end':
        del actors[1]['end_ticks']
    else:
        actors[1][change] += 1
    result = _load(tmp_path, actors)
    assert _current(result)['matched_samples'] == 0
    assert _current(result, 'AIV0')['blocks']['p90'] > 1


@pytest.mark.parametrize('error', ['mismatch', 'missing', 'load', 'publish', 'token', 'empty'])
def test_invalid_current_samples_are_never_reported_as_zero(tmp_path, error):
    actor = _v4(1)
    if error == 'mismatch':
        actor = _v4(1, 2)
    elif error == 'missing':
        del actor['phase_counts']['current_finite']
    elif error == 'load':
        actor['phase_counts']['current_dma'] = 14
    elif error == 'publish':
        actor['phase_counts']['current_publish'] = 17
    elif error == 'token':
        actor['current_rows'] = 257
    else:
        del actor['current_empty']
    result = _load(tmp_path, [_v4(0), actor, _v4(2)])
    node, = result['nodes']
    assert not node['counters_valid'] and node['issues']
    assert 'CURRENT_KV_BREAKDOWN' not in '\n'.join(lines(result))
