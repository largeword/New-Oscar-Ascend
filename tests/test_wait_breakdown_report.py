"""Host-only v3 report checks with independent actor samples."""
import json

import pytest

from oscar_ascend.internal_breakdown_schema import (
    CLOCK_HZ, CLOCK_SOURCE, SCHEMA_ID, V1_SCHEMA_ID, V2_SCHEMA_ID, WAIT_PHASES,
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
    result = _load(tmp_path, actors)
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
    assert 'cross_wait_total' not in node['actors'][0]['phase_ticks']
    assert 'C16_SCAN AIC {' in '\n'.join(lines(result))


def test_precise_and_cast_counters_remain_outside_wait_total(tmp_path):
    actor = _actor(20, 0, engine=1)
    actor['phase_ticks'].update(precise_window=10, precise_current=15, bf16_history_kv=30,
                                bf16_probability=5, bf16_cast=8)
    actor['phase_counts'].update(precise_window=1, precise_current=1, bf16_history_kv=4,
                                 bf16_probability=1, bf16_cast=2)
    actor['other_ticks'] = actor['total_ticks'] - sum(actor['phase_ticks'].values())
    summary = _wait(_load(tmp_path, [actor]), 'AIV0')
    assert summary['cross_wait_total']['p50_ticks'] == 20
    assert summary['kv_phases']['precise_window']['p50_us'] == .2
    assert summary['kv_phases']['precise_current']['p50_us'] == .3
    assert summary['kv_phases']['bf16_history_kv']['p90_calls'] == 4
    assert summary['kv_phases']['bf16_probability']['p90_share'] == .05
    assert summary['kv_phases']['bf16_cast']['p90_ticks'] == 8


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
    assert _wait(_load(tmp_path, [actor]))['status'] == 'unavailable'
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
