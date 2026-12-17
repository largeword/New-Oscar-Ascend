"""Instrument the independent v3 copies, keeping the production csrc fingerprint.

Archive #145/#164/#176/#180, D.4: measure current BF16 KV during attention.
No restoration of history. Retain all original fences, casts and error paths.
Reuse 52 private counters per actor. Completion fences perturb timing, so
the diagnostic result cannot measure uninstrumented kernel speed.
"""
import argparse
import json
from pathlib import Path

from csrc.experiments.internal_breakdown import generate as v3
from oscar_ascend.internal_breakdown_schema import C16_CURRENT_LAYOUT, SCHEMA_ID, V3_SCHEMA_ID

C16 = "attention_cv_official_pipeline_cluster16.cpp"


def _replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"v4 diagnostic anchor changed: {old}")
    return text.replace(old, new)


def _timer():
    # Keep the helper types in the original anonymous namespace (#176).
    text = (v3.HERE / "timer.h").read_text()
    aliases = """
// Only pipeline C16 (header[21]) uses these otherwise idle actor slots.
constexpr int WaitTaskKvCurrentFirst=WaitTaskKvCurrent, WaitTaskKvCurrentNext=WaitPMember,
              WaitTaskPCurrent=WaitHistoryP, WaitTaskConsumedCurrent=WaitHistoryScore,
              WaitTaskVCurrent=WaitHistoryPv;
constexpr int CurrentPrepare=PreciseCurrent, CurrentDma=Normalize, CurrentCastFp32=MergeReduce,
              CurrentFinite=WaitHistoryScore, CurrentCastBf16=WaitHistoryP, CurrentPublish=WaitHistoryPv;
// Count-only slots are idle in their respective engine. No extra drain.
constexpr int CubeDirectBlocks=WaitTaskScore, CubePipelineBlocks=WaitTaskPv,
              VectorDirectBlocks=WaitTaskKvHistory, VectorPipelineBlocks=WaitTaskKvWindow,
              CurrentZeroSkip=WaitTaskKvCurrent;
"""
    text = _replace(text, "struct Recorder {", aliases + """struct Recorder {
 bool pipelineC16=false;
 int64_t currentEmpty=0,currentRows=0;""")
    text = _replace(text, "0x4f534349,3,actor", "0x4f534349,4,actor")
    return _replace(text, "mixedActor?1:0,0,0,0};",
                    "mixedActor?1:0,pipelineC16?%d:0,currentEmpty,currentRows};" % C16_CURRENT_LAYOUT)


def _instrument_current(text):
    def edit(name, changes):
        nonlocal text
        a, b = v3.function(text, name)
        body = text[a:b]
        for old, new in changes:
            body = _replace(body, old, new)
        text = text[:a] + body + text[b:]

    direct = "const bool direct=DirectCurrent(start);"
    for name, engine in (("CubeTask", "Cube"), ("VectorTask", "Vector")):
        edit(name, [(direct, direct + f"""
      if(timer.enabled) {{
        if(direct)++timer.counts[oscar_internal::{engine}DirectBlocks];
        if(pipeline)++timer.counts[oscar_internal::{engine}PipelineBlocks];
      }}""")])
    edit("CubeTask", [
        ("oscar_internal::WaitTaskKvCurrent,oscar_internal::None);CrossCoreWaitFlag(kCurrentValueReady);",
         "oscar_internal::WaitTaskVCurrent,oscar_internal::None);CrossCoreWaitFlag(kCurrentValueReady);"),
        ("oscar_internal::WaitTaskKvCurrent,",
         "(start==kvbegin?oscar_internal::WaitTaskKvCurrentFirst:oscar_internal::WaitTaskKvCurrentNext),"),
        ("oscar_internal::WaitTaskP,", "kind==2?oscar_internal::WaitTaskPCurrent:oscar_internal::WaitTaskP,"),
        ("oscar_internal::WaitTaskConsumed,",
         "kind==2?oscar_internal::WaitTaskConsumedCurrent:oscar_internal::WaitTaskConsumed,"),
    ])

    # v3's outer scope subtracts all children. Empty and invalid rows return
    # before DMA but still contribute one prepare and one zero publication.
    # Direct blocks still load and validate every row but skip PublishKv.
    dma = "if(value)DataCopyPad(batch,cv[off],copy,pad);else DataCopyPad(batch,ck[off],copy,pad);"
    cast = "Cast(dst,batch,RoundMode::CAST_NONE,kElements);"
    finite = "if(!oscar_official_finite::FiniteRows256(check,dst,finiteWork,rows))error=2;"
    edit("LoadPrecise", [
        ("oscar_internal::PreciseCurrent,", "oscar_internal::CurrentPrepare,"),
        ("if(rows==0)return;", "if(rows==0){if(timer.enabled)++timer.currentEmpty;return;}"),
        (dma, """if(timer.enabled) {
        timer.currentRows+=rows;
        if(skipZero)++timer.counts[oscar_internal::CurrentZeroSkip];
        // Complete the zero-fill before starting the load clock.
        Fence<HardEvent::V_S>();
      }
      oscar_internal::Scope diagDma(timer,oscar_internal::CurrentDma,oscar_internal::Load);
      """ + dma),
        ("Fence<HardEvent::MTE2_V>();" + cast, """Fence<HardEvent::MTE2_V>();
      diagDma.Stop();
      oscar_internal::Scope diagCast(timer,oscar_internal::CurrentCastFp32,oscar_internal::Vector);
      """ + cast + "diagCast.Stop();"),
        (finite, """oscar_internal::Scope diagFinite(timer,oscar_internal::CurrentFinite,oscar_internal::Vector);
      """ + finite),
    ])
    edit("PublishKv", [
        ("timer,oscar_internal::PublishKv,",
         "timer,kind==2?oscar_internal::CurrentPublish:oscar_internal::PublishKv,"),
        ("oscar_internal::Bf16Cast,", "(kind==2?oscar_internal::CurrentCastBf16:oscar_internal::Bf16Cast),"),
    ])
    start = "op.timer.Start(diagTicks,diagSelector,diagNode,true);"
    if text.count(start) != text.count("op.timer.Start(") or start not in text:
        raise ValueError("C16 diagnostic recorder entry changed")
    return text.replace(start, "op.timer.pipelineC16=true;" + start)


def generate(directory):
    directory = Path(directory).resolve()
    manifest = v3.generate(directory)
    if manifest["schema_id"] != V3_SCHEMA_ID:
        raise ValueError("unexpected base diagnostic schema")
    header = directory / "timer_v4.h"
    # The generated header no longer lives under csrc/experiments.
    common = v3.ROOT / "csrc/kernels/oscar_common.h"
    header.write_text(_replace(_timer(), '../../kernels/oscar_common.h', str(common)))
    c16_count = 0
    for source in manifest["sources"]:
        path = Path(source["generated"])
        text = _replace(path.read_text(), str(v3.HERE / "timer.h"), str(header))
        if path.name == C16:
            text = _instrument_current(text)
            c16_count += 1
        path.write_text(text)
    if c16_count != 1:
        raise ValueError("expected exactly one C16 pipeline diagnostic")
    manifest.update(schema_id=SCHEMA_ID, timer_header=str(header))
    (directory / "generation.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    generate(parser.parse_args().output_dir)
