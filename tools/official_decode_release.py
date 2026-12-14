"""Reversible Q1/Q4 hot-path edits on the frozen #172 decoder.

Each group can be generated independently for a build comparison. Serving
uses all groups, with no selection by model, request or sequence length.
"""
from __future__ import annotations


PAGE_MAP = (
    ("// SDK TPipe allocations, each rounded to32B; D256 total158656B/AIV.",
     """// One per-AIV map, scoped to this launch. D256 total 166848 B/AIV.
  static constexpr int32_t kPageMapEntries=2048;"""),
    ("+kHalfKv*8*4+128;", "+kHalfKv*8*4+128+kPageMapEntries*4;"),
    ("pipe.InitBuffer(addressBuf,128);",
     """pipe.InitBuffer(addressBuf,128);
      pipe.InitBuffer(pageMapBuf,kPageMapEntries*4);"""),
    ("scratchBuf,addressBuf;",
     """scratchBuf,addressBuf,pageMapBuf;
  int64_t pageMapRequest=-1;
  int32_t pageMapCount=0;"""),
    ("""  __aicore__ bool Physical(int64_t position,int64_t& block,int64_t& inpage) {""",
     """  __aicore__ void LoadPageMap() {
    // TaskValid has checked request and context. Current K/V never use bt.
    if(kind==2 || kvbegin==kvend)return;
    const int32_t need=static_cast<int32_t>(
        Min64(kPageMapEntries,Min64(g.columns,context/128+2)));
    if(need<=0 || (pageMapRequest==request && pageMapCount>=need))return;
    if(pageMapCount>0)Fence<HardEvent::S_MTE2>();
    auto map=pageMapBuf.Get<int32_t>();
    DataCopyExtParams copy{1,static_cast<uint32_t>(need*4),0,0,0};
    DataCopyPadExtParams<int32_t> pad{false,0,0,0};
    DataCopyPad(map,bt[request*g.columns],copy,pad);
    Fence<HardEvent::MTE2_S>();
    pageMapRequest=request;
    pageMapCount=need;
  }
  __aicore__ bool Physical(int64_t position,int64_t& block,int64_t& inpage) {"""),
    ("""    auto local=addressBuf.Get<int32_t>();
    DataCopyExtParams copy{1,4,0,0,0};DataCopyPadExtParams<int32_t> pad{false,0,0,0};
    DataCopyPad(local,bt[request*g.columns+position/128],copy,pad);
    Fence<HardEvent::MTE2_S>();
    const int64_t virtualBlock=local.GetValue(0);""",
     """    const int64_t column=position/128;
    int64_t virtualBlock;
    if(pageMapRequest==request && column<pageMapCount) {
      virtualBlock=pageMapBuf.Get<int32_t>().GetValue(static_cast<int32_t>(column));
    } else {
      // A wider table retains the original one-entry DMA outside the map.
      auto local=addressBuf.Get<int32_t>();
      DataCopyExtParams copy{1,4,0,0,0};DataCopyPadExtParams<int32_t> pad{false,0,0,0};
      DataCopyPad(local,bt[request*g.columns+column],copy,pad);
      Fence<HardEvent::MTE2_S>();
      virtualBlock=local.GetValue(0);
    }"""),
    ("    LoadQueries();", "    LoadQueries();\n    LoadPageMap();", 2),
)

CUBE = (
    ("cfg.basicN=64;", "cfg.basicN=256;"),
    ("kCubeConfig.baseN==64", "kCubeConfig.baseN==256"),
)

LIVE_ROWS = (
    ("work[scoreOffset+rowBase*kKvRows],kHalfRows*kKvRows);",
     "work[scoreOffset+rowBase*kKvRows],activeRows*kKvRows);"),
    ("Muls(scores,scores,g.scale,kHalfRows*kKvRows);",
     "Muls(scores,scores,g.scale,activeRows*kKvRows);"),
)

SOFTMAX = (
    ('#include "attention_range_mask.h"',
     '''// Archive #134/#164/#172, D.4: bound the live score check in dead
// dequant UB. Preserve row overflow, masked errors and single-repeat casts.
#include "attention_range_mask.h"
#include "attention_official_finite.h"'''),
    ("""    Fence<HardEvent::V_S>();
    const int32_t softmaxRows=""",
     """    PipeBarrier<PIPE_V>();
    const int32_t softmaxRows="""),
    ("""      for(int32_t r=0;r<activeRows;++r) {
        PipeBarrier<PIPE_V>();
        ReduceSum(finiteSums[r*8],scores[r*kKvRows],tmp[16],kKvRows);
      }
      Fence<HardEvent::V_S>();
      for(int32_t r=0;r<activeRows;++r)
        if(!Finite(finiteSums.GetValue(r*8)))error=2;""",
     """      // The packed next V is still in packedNextBuf. Reuse the same
      // temporary as Softmax below only until its first use by the SDK.
      static_assert(kElements>=kHalfRows*kKvRows,"insufficient finite scratch");
      auto finiteWork=dequantBuf.Get<float>(kHalfRows*kKvRows);
      if(!oscar_official_finite::FiniteRows256(
          finiteSums,scores,finiteWork,activeRows))error=2;"""),
    ("  Geometry g;","""  Geometry g;
  SoftMaxTiling softTiling{};
  int32_t softTilingRows=-1;"""),
    ("""    const auto tiling=SoftMaxFlashV2TilingFunc(shape,sizeof(float),sizeof(float),
        softWork.GetSize()*sizeof(float),true,false);""",
     """    // Only the padded row count varies within this operator instance.
    if(softTilingRows!=softmaxRows) {
      softTiling=SoftMaxFlashV2TilingFunc(shape,sizeof(float),sizeof(float),
          softWork.GetSize()*sizeof(float),true,false);
      softTilingRows=softmaxRows;
    }"""),
    ("""        softWork.ReinterpretCast<uint8_t>(),tiling,shape);
    Fence<HardEvent::V_S>();""",
     """        softWork.ReinterpretCast<uint8_t>(),softTiling,shape);
    PipeBarrier<PIPE_V>();"""),
)

# OwnerTile, not the live query count, distinguishes the Q1 operator from a
# short Q4 tail. Keep the shared C16 certificate and the Q4 path byte-pinned.
Q1_SCORE = (
    ('#include "attention_range_mask.h"',
     '''// Archive #126/#134/#145/#164/#172, D.4: Q1 checks live scores before
// masking. Reuse dead K/V scratch, preserve row errors, no new DMA or flags.
#include "attention_c16_softmax_helpers.h"
#include "attention_range_mask.h"'''),
    ("  __aicore__ void Softmax(int64_t start,int32_t rowBase) {",
     """  __aicore__ void CheckQ1Scores(const LocalTensor<float>& scores,int32_t rows) {
    // Same sufficient bound as attention_official_finite.h, including small
    // GQA groups. Never include padded -inf rows. One count-mode reduction
    // replaces one ACC_VAL read per head on ordinary scores.
    static_assert(kKvRows==256 && kElements>=8*kKvRows);
    auto dst=naturalBuf.Get<float>(8*8);
    if ASCEND_IS_AIV {
      if(rows>1) {
        const int32_t count=rows*kKvRows;
        auto work=dequantBuf.Get<float>(8*kKvRows);
        Abs(work,scores,count);
        PipeBarrier<PIPE_V>();
        SetMaskCount();
        SetVectorMask<float,MaskMode::COUNTER>(count);
        vcadd(reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float*>(work.GetPhyAddr()),1,1,1,8,1);
        Fence<HardEvent::V_S>();
        int64_t bits=get_acc_val();
        const float bound=*reinterpret_cast<float*>(&bits);
        SetMaskNorm();
        ResetMask();
        if(Finite(bound) && bound<=0x1p110F)return;
      }
    }
    // A large magnitude alone is not an error (cancellation is legal).
    if(!oscar_c16_softmax::FiniteRows256(dst,scores,rows))error=2;
  }
  __aicore__ void Softmax(int64_t start,int32_t rowBase) {"""),
    ("""    if(fullyVisibleHistory) {
      // Next K publication""",
     """    if constexpr(OwnerTile==1) {
      // TaskValid gives one position and <=8 heads. Only lane 0 is active.
      // In the logical window, sink and recent tokens are adjacent because
      // cut == tailBegin. All heads therefore see the same single interval.
      const int64_t begin=kind==0 ? Max64(start,g.sink) : start;
      const int64_t end=Min64(tileEnd,kind==0 ? earliestCut :
          (kind==1 ? sinkCount+context-tailBegin : firstPosition+1));
      if(end<=begin) {
        Fence<HardEvent::S_V>();
        Duplicate(scores,kNegativeInfinity,activeRows*kKvRows);
        Fence<HardEvent::V_S>();
      } else {
        CheckQ1Scores(scores,activeRows);
        if(begin!=start || end!=start+kKvRows) {
          const int32_t lo=static_cast<int32_t>(begin-start);
          const int32_t hi=static_cast<int32_t>(end-start);
          for(int32_t r=0;r<activeRows;++r) {
            oscar_range_mask::MaskComplement(scores[r*kKvRows],lo,hi,0,0);
            Fence<HardEvent::V_S>();
          }
        } else {
          Fence<HardEvent::S_V>();
        }
      }
    } else if(fullyVisibleHistory) {
      // Next K publication"""),
)

GROUPS = (PAGE_MAP, CUBE, LIVE_ROWS, SOFTMAX, Q1_SCORE)


def transform(source: str, *, groups=GROUPS, reverse: bool = False) -> str:
    edits = [edit for group in groups for edit in group]
    if reverse:
        edits.reverse()
    for old, new, *counts in edits:
        if reverse:
            old, new = new, old
        if source.count(old) != (counts[0] if counts else 1):
            raise ValueError(f"decode release anchor drift: {old[:90]}")
        source = source.replace(old, new)
    return source
