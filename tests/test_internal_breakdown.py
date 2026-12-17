"""Archive #176/#180. Host diagnostic ABI and lifecycle checks."""
import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace
import threading

import pytest

from oscar_ascend import internal_breakdown as internal, plugin
from oscar_ascend.internal_breakdown_schema import (
    ACTORS, HEADER_WORDS, MAX_SAMPLES, PHASES, RECORD_WORDS,
    C16_AIC_PHASES, C16_AIV_PHASES, C16_CURRENT_AIC, C16_CURRENT_AIV,
    C16_CURRENT_LAYOUT, SCHEMA_ID, current_kv_blocks,
    STATE_WORDS, V1_PHASES, V2_PHASES, CV_PHASES, WAIT_PHASES, bank_words, decode_bank,
)

ROOT=Path(__file__).resolve().parents[1]


def raw_bank(actor=0, mixed=True, samples=8, node=1):
    raw=[0]*bank_words(samples)
    base=actor*(STATE_WORDS+MAX_SAMPLES*RECORD_WORDS)
    core,engine,lane=(actor//3,actor%3,actor%3-1) if mixed else (actor,1,0)
    raw[base:base+2]=[3,1]
    start=base+STATE_WORDS
    raw[start:start+HEADER_WORDS]=[0x4f534349,3,actor,engine,core,lane,100,80,0,1,
                                  2,0,1000,1100,3,node,4,samples,len(PHASES),RECORD_WORDS,int(mixed),0,0,0]
    raw[start+HEADER_WORDS:start+HEADER_WORDS+2]=[80,1]
    return raw


@pytest.mark.parametrize('actor,mixed',[(0,True),(1,True),(2,True),(95,True),(0,False),(63,False),(95,False)])
def test_actor_accounting_and_fixed_graph_stride(actor,mixed):
    for cap in (1,8):
        result=decode_bank(raw_bank(actor,mixed,cap),cap,3)
        assert result['counters_valid'] and result['actors'][0]['other_ticks']==20
        assert result['actors'][0]['core']==(actor//3 if mixed else actor)
    assert bank_words(1)==bank_words(8)
    assert bank_words()*8*24<64*1024**2


def test_v1_never_reports_new_phases_and_v2_counts_are_separate():
    raw = raw_bank()
    raw[STATE_WORDS + 1] = 2
    raw[STATE_WORDS + 18] = len(V2_PHASES)
    offset = STATE_WORDS + HEADER_WORDS
    raw[offset] = 50
    start = offset + 2 * PHASES.index("header_read")
    raw[start:start + 4] = [10, 2, 20, 5]
    decoded = decode_bank(raw, 8, 3)
    assert decoded["counters_valid"]
    actor = decoded["actors"][0]
    assert actor["phase_counts"]["header_read"] == 2
    assert actor["phase_ticks"]["first_pass_load"] == 20
    assert actor["phase_counts"]["first_pass_load"] == 5
    assert actor["phase_ticks"]["task_metadata"] == 0
    raw[STATE_WORDS + 1] = 1
    assert not decode_bank(raw, 8, 3)["counters_valid"]
    raw[STATE_WORDS + 18] = len(V1_PHASES)
    raw[offset] = 80
    old = decode_bank(raw, 8, 3)
    assert old["counters_valid"]
    assert "header_read" not in old["actors"][0]["phase_counts"]


def c16_bank(actor):
    raw = raw_bank(actor)
    start = actor * (STATE_WORDS + MAX_SAMPLES * RECORD_WORDS) + STATE_WORDS
    raw[start + 1] = 4
    raw[start + 21] = 1
    if actor % 3 == 0:
        names = C16_AIC_PHASES
        counts = dict(wait_task_kv_current_first=1, wait_task_kv_current_next=1,
                      wait_task_p_current=2, wait_task_consumed_current=2)
    else:
        names = C16_AIV_PHASES
        counts = dict(current_prepare=32, current_dma=18, current_cast_fp32=18,
                      current_finite=18, current_cast_bf16=32, current_publish=32)
        raw[start + 22:start + 24] = [14, 258]
    for name, count in counts.items():
        raw[start + HEADER_WORDS + 2 * names.index(name) + 1] = count
    return raw, start


@pytest.mark.parametrize("actor", [0, 1, 2, 93, 94, 95])
def test_v4_c16_header_layout_and_actor_stride(actor):
    raw, start = c16_bank(actor)
    decoded = decode_bank(raw, 8, 3, expected_mixed=True, expected_c16=True)
    assert decoded["counters_valid"], decoded["issues"]
    row, = decoded["actors"]
    assert current_kv_blocks(row) == 2
    assert ("current_rows" in row) == bool(actor % 3)
    assert not decode_bank(raw, 8, 3, expected_c16=False)["counters_valid"]
    raw[start + 21] = 0
    assert not decode_bank(raw, 8, 3, expected_c16=True)["counters_valid"]
    assert not decode_bank(raw_bank(actor), 8, 3, expected_c16=True)["counters_valid"]


@pytest.mark.parametrize("actor,slot,value", [
    (0, 22, 1), (0, 23, 8), (1, 21, 2), (1, 22, 15), (2, 23, 290),
    (0, "wait_task_kv_current_first", 0), (0, "wait_task_consumed_current", 1),
    (1, "current_finite", 16), (2, "current_publish", 31), (2, "current_cast_bf16", 33),
])
def test_v4_c16_rejects_inconsistent_header_and_counts(actor, slot, value):
    raw, start = c16_bank(actor)
    if isinstance(slot, str):
        names = C16_AIC_PHASES if actor == 0 else C16_AIV_PHASES
        slot = HEADER_WORDS + 2 * names.index(slot) + 1
    raw[start + slot] = value
    result = decode_bank(raw, 8, 3, expected_c16=True)
    assert not result["counters_valid"] and result["issues"]
    assert not result["actors"][0]["valid"]


@pytest.mark.parametrize("actor", [0, 1, 2])
@pytest.mark.parametrize("mask", range(8))
def test_extended_current_slots_preserve_mixed_tail_and_wait_balance(actor, mask):
    raw, start = c16_bank(actor)
    raw[start + 21] = C16_CURRENT_LAYOUT
    names = C16_CURRENT_AIC if actor == 0 else C16_CURRENT_AIV
    # One complete block and one short tail. Both lanes in this synthetic
    # example load 16 full and 2 partial K/V subtiles (258 rows total).
    direct = int(bool(mask & 4))
    pipeline = 2 if mask & 2 else 0
    counts = dict(current_pipeline_blocks=pipeline, current_direct_blocks=direct)
    if actor == 0:
        counts.update(wait_task_v_current=2-direct if pipeline else 0)
    else:
        counts.update(current_zero_skip=16 if mask & 1 else 0,
                      current_cast_bf16=32-16*direct, current_publish=32-16*direct)
    for name, count in counts.items():
        raw[start + HEADER_WORDS + 2 * names.index(name) + 1] = count
    decoded = decode_bank(raw, 8, 3, expected_mixed=True, expected_c16=True)
    assert decoded["counters_valid"], decoded["issues"]
    row, = decoded["actors"]
    assert current_kv_blocks(row) == 2
    assert counts.items() <= row["phase_counts"].items()
    key = "wait_task_v_current" if actor == 0 else "current_zero_skip"
    raw[start + HEADER_WORDS + 2 * names.index(key) + 1] += 1
    assert not decode_bank(raw, 8, 3)["counters_valid"]


def test_v4_c16_generated_scopes_and_slot_map(tmp_path, generated):
    from tools import generate_internal_v4 as v4
    manifest = v4.generate(tmp_path)
    assert manifest["schema_id"] == SCHEMA_ID
    old, old_dir = generated
    assert manifest["operators"] == old["operators"]
    for op, src in manifest["operator_sources"].items():
        assert src["source_sha256"] == old["operator_sources"][op]["source_sha256"]
    header = Path(manifest["timer_header"]).read_text()
    assert "0x4f534349,4,actor" in header
    assert f"pipelineC16?{C16_CURRENT_LAYOUT}:0" in header
    fields = header.split("enum Phase {")[1].split(",kPhases")[0].replace("\n", "").split(",")
    fields = [name.strip() for name in fields]
    aliases = dict(re.findall(r"(\w+)=(\w+)", header.split("enum CvPhase {")[1].split("struct Recorder")[0]))
    for names in (C16_CURRENT_AIC, C16_CURRENT_AIV):
        for index, name in enumerate(names):
            if "current" not in name:
                continue
            symbol = "".join(word.capitalize() for word in name.split("_"))
            if name.endswith("_blocks"):
                symbol = symbol.replace("Current", "Cube" if names is C16_CURRENT_AIC else "Vector")
            while symbol in aliases:
                symbol = aliases[symbol]
            assert fields[index] == symbol
    for source in manifest["sources"]:
        path = Path(source["generated"])
        text = path.read_text()
        original = (old_dir / path.name).read_text().replace(
            str(v4.v3.HERE / "timer.h"), manifest["timer_header"])
        if path.name != v4.C16:
            assert text == original
            continue
        assert text.count("op.timer.pipelineC16=true;") == text.count("op.timer.Start(") > 0
        assert "start==kvbegin?oscar_internal::WaitTaskKvCurrentFirst" in text
        assert "kind==2?oscar_internal::CurrentPublish" in text
        assert "kind==2?oscar_internal::CurrentCastBf16" in text
        assert "oscar_internal::WaitTaskVCurrent,oscar_internal::None);CrossCoreWaitFlag(kCurrentValueReady)" in text
        assert "if(skipZero)++timer.counts[oscar_internal::CurrentZeroSkip]" in text
        for engine in ("Cube", "Vector"):
            for pred in ("direct", "pipeline"):
                assert text.count(f"if({pred})++timer.counts[oscar_internal::{engine}{pred.capitalize()}Blocks]") == 1
        load = text.split("void LoadCurrentB(", 1)[1].split("}", 1)[0]
        assert "oscar_internal::B1Load" in load
        stages = ["++timer.currentEmpty", "timer.currentRows+=rows", "Scope diagDma(",
                  "DataCopyPad(batch,cv[off]", "diagDma.Stop()", "Scope diagCast(",
                  "diagCast.Stop()", "Scope diagFinite(", "FiniteRows256(check,dst"]
        positions = [text.index(key) for key in stages]
        assert positions == sorted(positions)
        with pytest.raises(ValueError, match="anchor changed"):
            v4._instrument_current(original.replace("if(rows==0)return;", "if(!rows)return;"))


@pytest.mark.parametrize('offset,value',[(0,0),(2,2),(3,8),(4,100),(5,3),(6,0),(7,81),(8,1),
                                       (9,0),(11,1),(13,1101),(14,5),(15,0),(17,9),(18,39),(20,5)])
def test_invalid_counter_header_never_claims_valid(offset,value):
    raw=raw_bank();raw[STATE_WORDS+offset]=value
    result=decode_bank(raw,8,3)
    assert not result['counters_valid'] and result['issues']
    assert result['actors'], 'invalid raw records must remain available'


def test_empty_bank_and_invalid_sample_limits():
    result=decode_bank([0]*bank_words(),8,1)
    assert not result['counters_valid'] and result['coverage']=='not_observed'
    for cap in (0,9,True,1.5):
        with pytest.raises(ValueError):bank_words(cap)


@pytest.fixture(scope='module')
def generated(tmp_path_factory):
    spec=importlib.util.spec_from_file_location('diag_generator',ROOT/'csrc/experiments/internal_breakdown/generate.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    target=tmp_path_factory.mktemp('internal-generated')
    return module.generate(target),target


def test_generated_clones_cover_current_kernel_routes(generated):
    data,target=generated
    c16 = (target / 'attention_cv_official_pipeline_cluster16.cpp').read_text()
    header = c16.split('uint32_t TaskHeaderMask(', 1)[1].split('void LoadTask(', 1)[0]
    assert header.index('return 0xFU;') < header.index('oscar_internal::HeaderRead') < header.index('DataCopy(')
    assert c16.count('LoadTask(id,oscar_internal::FirstPassLoad);') == 1
    assert c16.count('LoadTask(id);') == 1 and 'LoadTask(candidateId);' in c16
    assert 'int diagPhase=oscar_internal::TaskMetadata' in c16
    assert 'Scope diagScope(timer,diagPhase,oscar_internal::None)' in c16
    assert len(data['sources'])==10 and len(data['operators'])==12
    assert len(set(data['operators']))==12
    for name in ('attention_cv_official_decode_out','attention_cv_official_decode_q1_out',
                 'attention_cv_official_pipeline_cluster4_out','attention_cv_official_resident_cluster4_out',
                 'attention_cv_official_pipeline_cluster16_out','prepare_official_attention_tasks_out'):
        assert name in data['operators']
        assert data['operator_sources'][name]['source_sha256']
    for source in data['sources']:
        text=Path(source['generated']).read_text()
        assert 'op.timer.Start(' in text and 'op.timer.Finish()' in text
        assert 'diagTicks' in text and source['source_sha256'] in text
        if 'attention_cv' in source['source']:
            for stage in ('diagLoad.Stop()', 'diagMask.Stop()', 'diagTiling.Stop()', 'diagAlpha.Stop()',
                          'oscar_internal::SoftmaxCompute','oscar_internal::WaitTaskKvWindow'):
                assert stage in text
    bindings='\n'.join(Path(p).read_text() for p in data['bindings'])
    assert 'TORCH_LIBRARY_FRAGMENT(oscar_internal_ops' in bindings
    assert 'diagTicks.numel()==96*(8+8*128)' in bindings
    assert 'Tensor(z!) diag_ticks, Tensor diag_selector, int diag_node' in bindings
    assert 'status_guard' not in '\n'.join(data['kernels'])


def test_cv_phase_slots_match_device_enum_and_never_alias_writer_records():
    timer = (ROOT / "csrc/experiments/internal_breakdown/timer.h").read_text()
    enum = timer.split("enum Phase {")[1].split(",kPhases")[0]
    fields = [item.strip() for item in enum.split(",")]
    aliases = dict(re.findall(r"(\w+)=(\w+)", timer.split("enum CvPhase {")[1].split("};")[0]))
    assert len(fields) == len(CV_PHASES) == len(set(CV_PHASES)) == 52
    assert len(WAIT_PHASES) == 20
    for name in (*WAIT_PHASES, "precise_window", "precise_current", "bf16_history_kv", "bf16_probability"):
        symbol = "".join(word.capitalize() for word in name.split("_"))
        assert fields[CV_PHASES.index(name)] == aliases.get(symbol, symbol)
    for mixed, expected in [(True, "wait_kv_first"), (False, "quantize")]:
        raw = raw_bank(mixed=mixed)
        offset = STATE_WORDS + HEADER_WORDS
        raw[offset] = 60
        count = offset + 2 * CV_PHASES.index("wait_kv_first")
        raw[count:count+2] = [20, 1]
        result = decode_bank(raw, 8, 3, expected_mixed=mixed)
        assert result["counters_valid"]
        assert result["actors"][0]["phase_ticks"][expected] == 20
        assert not decode_bank(raw, 8, 3, expected_mixed=not mixed)["counters_valid"]


def test_cv_site_classification_is_exhaustive_and_rejects_drift(generated):
    from csrc.experiments.internal_breakdown.generate import split_cv_calls
    data, directory = generated
    for name in data["kernels"]:
        path = Path(name)
        if not path.name.startswith("attention_cv_"):
            continue
        source = path.read_text()
        assert "oscar_internal::CrossWait" not in source
        assert "oscar_internal::PreciseCurrent" in source
        assert "oscar_internal::Bf16HistoryKv" in source
        assert "oscar_internal::Bf16Probability" in source
        assert "oscar_internal::WaitKvFirst" in source and "oscar_internal::WaitKvNext" in source
        if "cluster16" in path.name:
            assert source.count("oscar_internal::WaitPReuse") == 1
            # The mutually exclusive group and per-member tail sites are
            # the same metric. The non-pipeline control has only one site.
            assert source.count("oscar_internal::WaitPTail") == (2 if "pipeline" in path.name else 1)
        elif "cluster4" in path.name:
            assert "oscar_internal::WaitPMember" in source
        else:
            assert "oscar_internal::WaitHistoryP" in source and "oscar_internal::WaitHistoryPv" in source
    source_file = ROOT / "csrc/kernels/attention_cv_official_pipeline_cluster16.cpp"
    original = source_file.read_text()
    with pytest.raises(ValueError, match="wait anchors changed"):
        split_cv_calls(original.replace("CrossCoreWaitFlag(kVectorReady);", "", 1), source_file.name)
    with pytest.raises(ValueError, match="unclassified"):
        split_cv_calls(original + "\nvoid Unknown() {CrossCoreWaitFlag(kUnknown);}", source_file.name)


def test_both_aligned_writers_reach_their_instrumented_launch_once(generated):
    data, target = generated
    binding = (target / 'aligned_store_bindings.cpp').read_text()
    assert 'std::nullopt,diagTicks,diagSelector,diagNode)' in binding
    for name in ('store_aligned_int2', 'store_aligned_int2_runs'):
        op = name + '_out'
        assert op in data['operators']
        assert data['operator_sources'][op]['source'] == f'csrc/kernels/{name}.cpp'
        assert binding.count(f'oscar_ascend::{name}_launch_diagnostic(') == 1
        assert f'{name}_launch(' not in binding
        kernel = (target / (name + '.cpp')).read_text()
        assert kernel.count('quant_.diagnosticRecorder=&timer;') == 1
        assert 'oscar_internal::Quantize' in kernel and 'oscar_internal::Pack' in kernel
    assert 'Tensor(f!)? counters, *, Tensor(z!) diag_ticks' in binding
    assert 'counters.has_value()?counters->data_ptr():status.data_ptr()' in binding
    assert 'StoreAlignedImpl<true>' in binding


def test_cleanup_retains_secondary_and_initial_errors(tmp_path):
    observer = lightweight_observer(tmp_path)
    observer.session = {'session_id': 's'}
    def fail():
        raise OSError('bad file')
    observer.close = fail
    observer.end_step(ValueError('model failed'))
    assert observer.errors == ['ValueError: model failed', 'diagnostic cleanup failed: bad file']


def lightweight_observer(tmp_path):
    value=internal.Observer.__new__(internal.Observer)
    value.directory=tmp_path;value.lock=threading.RLock();value.control_key=None
    value.session=None;value.epoch=0;value.batch=0;value.mode='eager';value.stream=None
    value.device='npu:0';value.errors=[]
    value.events=[]
    value.torch=SimpleNamespace(npu=SimpleNamespace(synchronize=lambda d:value.events.append('sync'),
                current_stream=lambda:SimpleNamespace(npu_stream=7)))
    value._publish=lambda enabled:value.events.append(('enable',enabled))
    value.flush=lambda:value.events.append('flush')
    return value


def test_idle_start_stop_does_not_need_another_batch(tmp_path):
    value=lightweight_observer(tmp_path)
    (tmp_path/'control.json').write_text(json.dumps({'command':'idle'}))
    value.begin_step()
    assert value.events==[] and value.session is None
    value.control('start','session','capture')
    assert value.events==['sync',('enable',True),'sync']
    with pytest.raises(RuntimeError,match='mismatch'):value.control('stop','session','other')
    value.control('stop','session','capture')
    assert value.events[-3:]==[('enable',False),'sync','flush'] and value.session is None


def test_modes_and_stream_safety(tmp_path):
    value=lightweight_observer(tmp_path)
    with value.graph_scope(True):
        assert value.mode=='graph'
    assert value.mode=='eager'
    value._stream();value.torch.npu.current_stream=lambda:SimpleNamespace(npu_stream=9)
    with pytest.raises(RuntimeError,match='one submission stream'):value._stream()


def test_control_stream_is_not_submission_stream(tmp_path):
    value=lightweight_observer(tmp_path)
    value.stream=1  # stale warmup identity from older observer lifecycle
    value.control('start','s','c')  # RPC stream 7
    assert value.stream is None
    value.torch.npu.current_stream=lambda:SimpleNamespace(npu_stream=9)
    value.begin_step()
    assert value.stream==9
    value.torch.npu.current_stream=lambda:SimpleNamespace(npu_stream=10)
    with pytest.raises(RuntimeError,match='one submission stream'):value.begin_step()
    value.control('stop','s','c')  # control stream 10 is allowed after draining
    assert value.events[-4:]==['sync',('enable',False),'sync','flush']
    assert value.stream is None


def test_failed_publication_does_not_install_session(tmp_path):
    value=lightweight_observer(tmp_path)
    def publish(enabled):
        value.events.append(('enable',enabled))
        if enabled:raise RuntimeError('publication failed')
    value._publish=publish
    with pytest.raises(RuntimeError,match='publication failed'):value.control('start','s','c')
    assert value.session is None
    assert value.events[-2:]==[('enable',False),'sync']


@pytest.mark.parametrize('boolean_api',[True,False])
def test_worker_idle_rpc_and_stop_finally(tmp_path,monkeypatch,boolean_api):
    plugin.unregister()
    events=[]
    diagnostic=SimpleNamespace(directory=tmp_path,control=lambda *args:events.append(args))
    monkeypatch.setenv('OSCAR_INTERNAL_BREAKDOWN_DIR',str(tmp_path))
    monkeypatch.setattr(internal,'observer',lambda:diagnostic)
    class Worker:pass
    if boolean_api:
        Worker.profile=lambda self,is_start=True,profile_prefix=None:events.append(('native',is_start))
    else:
        Worker.start_profile=lambda self:events.append(('native',True))
        Worker.stop_profile=lambda self:events.append(('native',False))
    plugin._patch_internal_profile_rpc(SimpleNamespace(NPUWorker=Worker))
    worker=Worker()
    def invoke(start):
        return worker.profile(start) if boolean_api else (worker.start_profile() if start else worker.stop_profile())
    (tmp_path/'control.json').write_text(json.dumps({'command':'start','session_id':'s','capture_id':'c'}))
    invoke(True)
    assert events==[('native',True),('start','s','c')]
    (tmp_path/'control.json').write_text(json.dumps({'command':'stop','session_id':'s','capture_id':'c'}))
    invoke(False)
    assert events[-2:]==[('stop','s','c'),('native',False)]
    (tmp_path/'control.json').write_text('{broken')
    with pytest.raises(ValueError):invoke(False)
    assert events[-1]==('native',False)
    with pytest.raises(ValueError):invoke(True)
    assert events[-2:]==[('native',True),('native',False)]
    plugin.unregister()


def test_flush_sidecar_per_node_identity_and_report_join(tmp_path):
    from tools.profile_breakdown import evidence
    value=lightweight_observer(tmp_path/'internal')
    value.rank=0;value.pid=123;value.run_id='r';value.epoch=3;value.samples=8;value.pool_bytes=bank_words()*8
    value.session=dict(session_id='s',capture_id='c');value.errors=[]
    value.nodes={1:dict(node_id=1,op='op',mode='graph')}
    value.build={'source_sha256':{'kernel.cpp':'a'*64},'signature':'build',
                 'generation':{'operator_sources':{'op':{'source':'kernel.cpp','source_sha256':'a'*64}}}}
    class Bank:
        def cpu(self):return self
        def tolist(self):
            raw = raw_bank(mixed=False)
            raw[STATE_WORDS + 1] = 4
            return raw
    value.banks={('op','graph'):Bank()}
    result=internal.Observer.flush(value)
    assert result['nodes'][0]['site_id']=='node-1'
    assert result['nodes'][0]['actor_set_complete'] is False
    joined=evidence(tmp_path,{'session_id':'s','capture_id':'c'})
    assert joined['nodes'][0]['counters_valid']


def test_disabled_wrapper_does_no_work(monkeypatch):
    monkeypatch.delenv('OSCAR_INTERNAL_BREAKDOWN_DIR',raising=False)
    source=object()
    assert internal.wrap_ops(source) is source


def test_fake_graph_replays_fixed_buffers_without_duplicate_store(tmp_path,monkeypatch):
    value=lightweight_observer(tmp_path)
    class Tensor:
        shape=(4,256);dtype='bfloat16'
        def data_ptr(self):return 1234
    cache=Tensor();mutations=[];launches=[]
    def diagnostic(*args, **kwargs):
        mutations.append(args[0]);launches.append((args, kwargs))
    value.torch.Tensor=Tensor
    value.torch.ops=SimpleNamespace(oscar_internal_ops=SimpleNamespace(store_aligned_int2_out=diagnostic))
    name='store_aligned_int2_out'
    value.operators={name};value.banks={(name,'graph'):object(),(name,'eager'):object()}
    value.selectors={'graph':object(),'eager':object()};value.nodes={};value.node_keys={}
    monkeypatch.setattr(internal,'observer',lambda:value)
    class Production:
        def store_aligned_int2_out(self,*args):raise AssertionError('production twin must not execute')
    proxy=internal.OpsProxy(Production())
    with value.graph_scope(True):proxy.store_aligned_int2_out(cache)
    captured=launches[-1]
    assert captured[1]['diag_ticks'] is value.banks[name,'graph']
    assert captured[1]['diag_selector'] is value.selectors['graph']
    # Fake native graph replays retain the captured addresses and node ID.
    for _ in range(2):diagnostic(*captured[0], **captured[1])
    assert len(mutations)==3 and all(args[1] == captured[1] for args in launches)
    proxy.store_aligned_int2_out(cache)
    assert len(mutations)==4 and launches[-1][1]['diag_ticks'] is value.banks[name,'eager']
    assert launches[-1][1]['diag_node']!=captured[1]['diag_node']


def test_all_generated_schemas_register_and_prepare_defaults_dispatch(generated):
    import torch
    from tools.build_internal_breakdown import validate_schemas
    data, _ = generated
    schemas = validate_schemas(data)
    lib = torch.library.Library('oscar_diag_schema_regression', 'DEF')
    for schema in schemas:
        lib.define(schema)
    calls=[]
    def prepare(*args, **kwargs):
        calls.append((args, kwargs))
    lib.impl('prepare_official_attention_tasks_out', prepare, 'CPU')
    tensor=torch.empty(0)
    op=torch.ops.oscar_diag_schema_regression.prepare_official_attention_tasks_out
    op(tensor,tensor,tensor,tensor,tensor,4,1,64,256,1,
       diag_ticks=tensor,diag_selector=tensor,diag_node=7)
    assert calls[-1][1]['diag_node']==7
    op(tensor,tensor,tensor,tensor,tensor,4,1,64,256,1,None,False,
       diag_ticks=tensor,diag_selector=tensor,diag_node=8)
    assert len(calls)==2 and calls[-1][1]['diag_node']==8
