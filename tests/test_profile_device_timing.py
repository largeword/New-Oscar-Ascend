"""Offline CSV regressions shared by managed and native profile reports."""
import json

import pytest

from tools.profile_engines import task_exports
from tools.profile_report import evidence, report


Q4 = 'oscar_attention_cv_official_decode_kernel_32'
Q1 = 'oscar_attention_cv_official_decode_q1_kernel'
BF16 = 'oscar_attention_cv_bf16_decode_kernel'


@pytest.mark.parametrize('devices,base_devices,expected', [
    ([0, 1], [0], {0: 0}),
    ([1], [0, 1], {1: 1}),
    ([0, 1], [1, 0], {0: 0, 1: 1}),
    ([4], [0], {4: 0}),
])
def test_comparison_matches_unambiguous_devices(tmp_path, devices, base_devices, expected):
    from tools.profile_report import compare

    candidate = tmp_path / 'candidate'
    baseline = tmp_path / 'baseline'
    for root, ids in ((candidate, devices), (baseline, base_devices)):
        export(root, True).write_text(
            'Name,Duration(ms),Start Time(ms),Device Id\n'
            + ''.join(f'{Q4},{device + 1},10,{device}\n' for device in ids))
    text = compare(candidate, baseline)
    rows = json.loads((candidate / 'profile-comparison.json').read_text())['oscar']['windows']
    assert len(rows) == len(devices)
    assert text.count('FAMILY_DELTA') == len(expected)
    for row in rows:
        device = int(row['device_id'])
        assert ('placement_comparison' in row) == (device in expected)
        if device in expected:
            assert row['baseline_device_id'] == str(expected[device])
            assert f'FAMILY_DELTA decode device={device} baseline_device={expected[device]}' in text
        else:
            assert f'UNPAIRED decode device={device}' in text


def export(root, managed):
    if managed:
        source = root / 'profiles/rank0/decode'
        source.mkdir(parents=True)
        (source / 'window.json').write_text(json.dumps(dict(rank=0, status='captured', steps=[])))
    else:
        source = root / 'worker_ascend_pt'
        source.mkdir()
        (source / 'profiler_info_0.json').write_text('{}')
    output = source / 'ASCEND_PROFILER_OUTPUT'
    output.mkdir()
    return output / 'kernel_details.csv'


@pytest.mark.parametrize('managed', [True, False])
def test_dedup_preserves_component_context_device_and_overlapping_time(tmp_path, managed):
    path = export(tmp_path, managed)
    path.write_text(
        'Name,Task Type,Duration(ms),Start Time(ms),Device Id,Stream Id,Task Id,Context Id\n'
        f'{Q4},MIX_AIC,3,100,0,1,2,3\n'
        f'{Q4},MIX_AIC,3,100,0,1,2,3\n'
        f'{Q4},MIX_AIV,3,100,0,1,2,3\n'
        f'{Q4},MIX_AIV,3,100,0,1,2,4\n'
        f'{Q1},AI_CORE,2,102,0,1,3,3\n'
        f'{BF16},AI_CORE,1,105,0,2,3,3\n'
        f'{Q4},MIX_AIC,3,100,1,1,2,3\n')
    a, b = evidence(tmp_path, rank=0, skip_trace=True)['windows']
    assert (a['device_id'], b['device_id']) == ('0', '1')
    assert a['duplicates_excluded'] == a['placement']['duplicates_excluded'] == 1
    assert a['task_records'] == a['placement']['records'] == a['attribution']['tasks'] == 5
    assert a['task_sum_ms'] == a['families']['oscar.history_window_attention'] == 12
    assert a['busy_union_ms'] == 5 and a['span_ms'] == 6
    assert a['overlap_ms'] == 3  # >=2 simultaneous tasks counted once even with three streams.
    assert a['kernel_stats'][Q4]['count'] == 3
    assert a['kernel_stats'][Q4]['window_coverage_pct'] == 50
    assert a['kernel_stats'][Q1]['window_coverage_pct'] == pytest.approx(100 / 3)
    assert b['task_sum_ms'] == b['busy_union_ms'] == 3
    text = report(tmp_path, rank=0, section='kernels', skip_trace=True, kernel='official_decode')
    assert f'{Q4} records=3 mean_ms=3.000000' in text and Q1 in text and BF16 not in text
    assert 'overlap_ms=3.000000' in text


@pytest.mark.parametrize('managed', [True, False])
@pytest.mark.parametrize('primary', ['', 'Name,Duration(us)\n', 'Name,Duration\na,7\n'])
def test_fallback_per_task_summary_name_units_and_epoch_precision(tmp_path, managed, primary):
    path = export(tmp_path, managed)
    path.write_text(primary)
    summary = path.parent.parent / 'PROF_123/device_0/summary/op_summary_0.csv'
    summary.parent.mkdir(parents=True)
    summary.write_text(
        'Op Name,Kernel Name,Duration(ms),Task Duration(us),aicore_time(us),Task Start Time(ns),'
        'Device_id,Stream Id,Task Id,aiv_scalar_ratio\n'
        f'host_wrapper,{Q4},15,0.100,500,1796785498743000000,0,1,2,70\n'
        f'host_wrapper,{Q4},16,0.100,500,1796785498743000050,0,1,2,60\n'
        f'host_wrapper,{Q1},17,0.100,500,1796785498743000100,0,1,3,50\n')
    assert task_exports(path.parent.parent) == [summary]
    window, = evidence(tmp_path, 0, True)['windows']
    assert window['task_export'] == str(summary)
    assert window['task_sum_ms'] == pytest.approx(0.000300)
    assert window['busy_union_ms'] == pytest.approx(0.000200)
    assert window['overlap_ms'] == pytest.approx(0.000100)
    assert window['kernel_stats'][Q4]['counters']['aiv_scalar_ratio']['duration_weighted_mean'] == 65
    assert window['kernel_stats'][Q4]['window_coverage_pct'] == pytest.approx(75)
    assert set(window['kernels']) == {Q4, Q1}
    # A second view must never be added to a valid primary.
    path.write_text('Name,Duration(ns),Start Time(s),Device Id\nMatMul,7000000,2,0\n')
    window, = evidence(tmp_path, 0, True)['windows']
    assert window['kernels'] == {'MatMul': 7}
    assert window['task_export'] == str(path)


@pytest.mark.parametrize('managed', [True, False])
def test_missing_duration_and_aggregate_are_not_zero_device_time(tmp_path, managed):
    path = export(tmp_path, managed)
    path.write_text('Name,aicore_time(us)\nMatMul,500\n')
    (path.parent / 'op_summary.csv').write_text('Op Name,Calls,Duration(us)\nMatMul,99,5000\n')
    window, = evidence(tmp_path, 0, True)['windows']
    assert window['task_sum_ms'] is window['busy_union_ms'] is window['overlap_ms'] is None
    assert window['task_export'] is None and not window['kernels']
    assert 'empty or invalid device export' in ' '.join(window['missing'])


@pytest.mark.parametrize('managed', [True, False])
def test_incomplete_identity_keeps_observations_but_withholds_union(tmp_path, managed):
    path = export(tmp_path, managed)
    path.write_text('Name,Duration(ms),Start Time(ms),Device Id\nMatMul,2,4,0\nMatMul,2,4,0\nMatMul,1,,0\n')
    window, = evidence(tmp_path, 0, True)['windows']
    assert window['task_sum_ms'] == 5 and window['duplicates_excluded'] == 0
    assert window['busy_union_ms'] is window['overlap_ms'] is window['span_ms'] is None
    assert window['kernel_stats']['MatMul']['window_coverage_pct'] is None
    (path.parent / 'kernel_details_2.csv').write_text(path.read_text())
    window, = evidence(tmp_path, 0, True)['windows']
    assert window['task_sum_ms'] is None
    assert 'found 2' in ' '.join(window['missing'])


def test_standalone_cann_task_export_and_conflicting_engine_labels(tmp_path):
    path = tmp_path / 'op_summary_0.csv'
    path.write_text(
        'Op Name,Accelerator Core,Task Type,Task Duration(µs),Task Start Time(us),Device Id,Stream Id,Task Id\n'
        f'{Q4},AI_CORE,MIX_AIC,4000,10,3,6,9\n'
        f'{Q4},AI_CORE,MIX_AIV,4000,10,3,6,9\n')
    window, = evidence(tmp_path, skip_trace=True)['windows']
    assert window['rank'] is None and window['device_id'] == '3'
    assert window['task_sum_ms'] == 8
    assert window['busy_union_ms'] == window['overlap_ms'] == 4
    assert window['placement']['engines']['CONFLICT']['records'] == 2
