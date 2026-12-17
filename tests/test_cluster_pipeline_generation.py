"""Existing arithmetic/control protection for the new pipeline variants."""
import re

import pytest

from tools.generate_cluster_perf_attention import candidate as control
from tools.generate_cluster_pipeline_attention import candidate, outputs


def method(source, name):
    match = re.search(r'  __aicore__ (?:void|bool) ' + name + r'\(', source)
    assert match is not None, name
    start = match.start()
    opening = source.index('{', match.end())
    depth = 1
    end = opening + 1
    while depth:
        depth += (source[end] == '{') - (source[end] == '}')
        end += 1
    return source[start:end]


def test_generated_pipeline_sources_are_current():
    for path, source in outputs().items():
        assert path.read_text() == source


@pytest.mark.parametrize('size,resident', [(4, False), (16, False), (4, True)])
def test_arithmetic_guards_and_independent_path_unchanged(size, resident):
    old, new = control(size), candidate(size, resident=resident)
    for name in ('Softmax', 'Unpack', 'LoadQueries', 'LoadQueriesBatched', 'PublishRows',
                 'PublishRowsBatched', 'PublishStatus', 'VectorTask', 'LoadClusterKv',
                 'SpillState', 'RestoreState', 'IsClusterMember', 'LoadTask'):
        before, after = method(old, name), method(new, name)
        if name == "VectorTask" and size == 16:
            # P1 moves current K/V preparation only. Compare the actual
            # accumulator update, normalization and status publication.
            first = "      // P is fully consumed"
            assert after[:after.index("    const bool pipeline")] == before[:before.index("    for(int64_t start")]
            after = after[after.index(first):]
            before = before[before.index(first):]
            ack = "      CrossCoreSetFlag<2,PIPE_MTE2>"
            assert after[:after.index("      // A separate acknowledgement")] == before[:before.index(ack)]
            assert after[after.index("    Fence<HardEvent::V_S>();"):] == before[before.index("    Fence<HardEvent::V_S>();"):]
            continue
        assert after == before, name
    process = method(new, 'Process')
    if size == 16:
        # Reverse only the new first-pass header read and zero-count fast path.
        # Keep checking the entire rest of Process, including all of pass two.
        header = """      const int64_t tokenEnd=Min64(tokenBegin+scheduleTile,g.tokens);
      const uint32_t mask=TaskHeaderMask(schedule.TaskId(workId,tokenBegin),perToken,
          static_cast<int32_t>(tokenEnd-tokenBegin));
      for(int64_t token=tokenBegin;token<tokenEnd;++token) {
        const int64_t id=schedule.TaskId(workId,token);
        if((mask & (1U<<(token-tokenBegin)))==0) {
          if ASCEND_IS_AIV {PublishStatus(id,0);}
          continue;
        }"""
        assert process.count(header) == 1
        process = process.replace(header, """      for(int64_t token=tokenBegin;token<Min64(tokenBegin+scheduleTile,g.tokens);++token) {
        const int64_t id=schedule.TaskId(workId,token);""")
        assert 'pipe.InitBuffer(headerBuf,128)' in new
        assert 'kUbBytes==165568 && kUbBytes<=184*1024' in new
    else:
        assert 'TaskHeaderMask' not in new and 'headerBuf' not in new
    assert process == method(old, 'Process')
    old_cluster, new_cluster = method(old, 'VectorCluster'), method(new, 'VectorCluster')
    # Preserve final atomic readback, normalization, publication and completion.
    final = old_cluster[old_cluster.index('    // No final next-KV token;'):]
    assert new_cluster.endswith(final)
    assert 'if(g.lazyAccInit && start==first)' in new_cluster
    assert new_cluster.count('SpillState(member);') == 2
    # The first writable GM accumulator is still completed before PReady.
    assert re.search(r'SpillState\(member\);\n        CrossCoreSetFlag<2,PIPE_MTE3>\(kClusterP0', new_cluster)


@pytest.mark.parametrize('size', [4, 16])
def test_lazy_variant_cube_protocol_is_identical(size):
    for name in ('CubeTask', 'CubeCluster', 'Matmul', 'MatmulAtomic'):
        old = method(control(size), name)
        new = method(candidate(size), name)
        if name == "CubeTask" and size == 16:
            # Compare the legacy staged paths after discarding current-only branches.
            def compact(s):
                return re.sub(r"\s+", "", re.sub(r"//[^\n]*", "", s))
            old, new = compact(old), compact(new)
            for path in ("constboolpipeline=kind==2&&(g.optimizationMask&128)!=0;",
                         "constbooldirect=DirectCurrent(start);",
                         "if(pipeline)SelectClusterSlots(static_cast<int32_t>(((start-kvbegin)/kKvRows)&1),0);",
                         "if(direct){LoadCurrentB(start,false);MatmulResidentB(qOffset,scoreOffset,rows,kKvRows,D);}else",
                         "if(pipeline&&!direct)CrossCoreWaitFlag(kCurrentValueReady);",
                         "if(direct)LoadCurrentB(start,true);else",
                         "pipeline?kCurrentConsumed:", "if(pipeline)SelectClusterSlots(0,0);"):
                assert new.count(path) == 1
                new = new.replace(path, "")
        if name == "CubeCluster" and size == 16:
            # Account for both sites explicitly, then compare the entire
            # baseline method including all the original ownership fences.
            compact = lambda text: re.sub(r"\s+", "", re.sub(r"//[^\n]*", "", text))
            new, old = compact(new), compact(old)
            flag = "constboolearlyPv=(g.optimizationMask&32)!=0;"
            group = "for(int32_tslot=0;slot<4;++slot)CrossCoreWaitFlag(kClusterP0+slot);"
            off = "if(!earlyPv){" + group + "}"
            on = "if(earlyPv&&member>=12)CrossCoreWaitFlag(kClusterP0+member-12);"
            assert all(new.count(statement) == 1 for statement in (flag, off, on))
            assert new.index(off) < new.index("LoadResidentB(vOffset)") < new.index(on)
            assert on + "SelectClusterSlots(buffer,member);MatmulResidentB(ProbabilityOffset" in new
            new = new.replace(flag, "").replace(off, group).replace(on, "")
        assert new == old


def test_c16_p_ready_tokens_and_accumulator_ownership():
    source = candidate(16)
    cube = method(source, "CubeCluster")
    vector = method(source, "VectorCluster")
    assert "if(member>=4)CrossCoreWaitFlag(kClusterP0+member%4)" in cube
    assert vector.index("SpillState(member);", vector.index("Softmax(")) < vector.index(
        "CrossCoreSetFlag<2,PIPE_MTE3>(kClusterP0+member%4)")
    assert cube.index("ProbabilityOffset(") < cube.index("CrossCoreSetFlag<2,PIPE_FIX>(kClusterRoundDone)")
    assert vector.index("CrossCoreWaitFlag(kClusterRoundDone)") < vector.rindex("RestoreState(member)")
    # Each PV must read the member's own probability and accumulate into
    # that member's FP32 state, independent of the four shared flag slots.
    assert "ProbabilityOffset(member*kQueryRows*D),accStateOffset+member*kQueryRows*D" in cube
    assert cube.count("CrossCoreWaitFlag(kClusterP0+") == 3
    assert vector.count("CrossCoreSetFlag<2,PIPE_MTE3>(kClusterP0+") == 1
    assert vector.index("LoadClusterKv(first)") < vector.index("CrossCoreSetFlag<2,PIPE_MTE3>(kClusterKvReady)")


def test_resident_variant_preserves_cross_core_order_and_bounds():
    old, new = control(4), candidate(4, resident=True)
    flags = r'CrossCore(?:SetFlag<[^>]+>|WaitFlag)\([^;]+;'
    for name in ('CubeTask', 'CubeCluster', 'VectorCluster'):
        assert re.findall(flags, method(old, name)) == re.findall(flags, method(new, name))
    cube = method(new, 'CubeCluster')
    assert cube.count('LoadResidentB(kOffset,0);LoadResidentB(vOffset,1);') == 1
    assert 'QK0,QK1,PV0,QK2,PV1,QK3,PV2,PV3' in cube
    assert 'shareL1Size+256*1024<=512*1024' in new
    assert 'pipe.InitBuffer(residentB,256*1024)' in new
    load = method(new, 'LoadResidentB')
    assert load.index('MTE1_MTE2') < load.index('DataCopy(') < load.index('MTE2_MTE1')
    assert 'slot*kKvRows*D' in load
    assert 'static_cast<uint8_t>(1)' in cube


def test_uniform_abi_has_exactly_three_variants():
    generated = outputs()
    kernels = [path for path in generated if path.parent.name == 'kernels']
    assert len(kernels) == 3
    binding = next(text for path, text in generated.items() if path.name == 'official_pipeline_attention_bindings.cpp')
    assert binding.count('bool lazy_acc_init) -> ()') == 3
    assert 'optimizationMask>=0 && optimizationMask<=(ClusterSize==16?511:15)' in binding


def test_current_tile_preserves_validation_padding_and_b1_stride():
    source = candidate(16)
    current = method(source, "DirectCurrent")
    assert "kind!=2" in current and "kvend-start<kKvRows" in current
    assert "g.hk>65535/D" in current and "start-context<=g.tokens-requestBegin-kKvRows" in current
    load = method(source, "LoadCurrentB")
    assert "(token*g.hk+kvhead)*D" in load
    assert "srcDValue=static_cast<uint16_t>(g.hk*D)" in load
    assert load.index("MTE1_MTE2") < load.index("cv[off]") < load.index("ck[off]") < load.index("MTE2_MTE1")
    precise = method(source, "LoadPrecise")
    assert "kind==2 && (g.optimizationMask&64) && rows==kHalfKv" in precise
    assert "token>=0 && token<=g.tokens-kHalfKv" in precise
    assert precise.index("if(!skipZero) {Duplicate(dst") < precise.index("if(rows==0)return;")
    assert precise.index("if(!skipZero)Duplicate(batch") < precise.index("Fence<HardEvent::V_MTE2>")
    dma = "      Fence<HardEvent::V_MTE2>();"
    original = method(control(16), "LoadPrecise")
    assert precise[precise.index(dma):] == original[original.index(dma):]
    assert method(source, "PublishKv") == method(control(16), "PublishKv")
    prepare = method(source, "PrepareCurrent")
    assert prepare.index("LoadPrecise(") < prepare.index("if(!direct)PublishKv(")


def test_current_pipeline_ownership():
    source = candidate(16)
    vector = method(source, "VectorTask")
    cube = method(source, "CubeTask")
    for task in (cube, vector):
        assert task.count("const bool direct=DirectCurrent(start);") == 1
        assert task.count("pipeline?kCurrentConsumed:kVectorReady") == 1
        assert task.count("if(pipeline)SelectClusterSlots(0,0);") == 1
    # Both lanes publish V before waiting for scores. The alternate K must
    # finish reading scratch before the PV DMA overwrites it.
    cursor = 0
    for token in ("PrepareCurrent(start,false,direct)", "PIPE_MTE3>(kVectorReady)",
                  "PrepareCurrent(start,true,direct)", "if(!direct)CrossCoreSetFlag<2,PIPE_MTE3>(kCurrentValueReady)",
                  "CrossCoreWaitFlag(kCubeReady)", "Softmax(", "PIPE_MTE3>(kVectorReady)",
                  "kvend-start>kKvRows", "MTE3_V", "SelectClusterSlots(", "PrepareCurrent(start+kKvRows",
                  "V_MTE2", "CrossCoreWaitFlag(kCubeReady)", "DataCopy(result,work[pvOffset",
                  "Add(target,target,result", "V_MTE2", "pipeline?kCurrentConsumed:kVectorReady"):
        cursor = vector.index(token, cursor) + len(token)
    assert cube.index("PIPE_FIX>(kCubeReady)") < cube.index("kCurrentValueReady") < cube.index("LoadResidentB(vOffset)")
