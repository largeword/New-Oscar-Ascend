"""Exercise the generated C16 first pass with bounded host memory.

Archive #129/#172 cover ownership and length-independent routing, #157 covers
status, and #126/#145/#164 cover scratch reuse and bounds. This tests task
headers only. No D.4 history restore, KV arithmetic or device timing is modeled.
"""

from pathlib import Path
import shutil
import subprocess

import pytest


CSRC = Path(__file__).resolve().parents[1] / "csrc"


def test_generated_c16_task_prefilter(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires host C++17 compiler")
    src = (CSRC / "kernels/attention_cv_official_pipeline_cluster16.cpp").read_text()
    assert "pipe.InitBuffer(headerBuf,128);" in src
    first = src.index("    const int64_t queryTile=", src.index("void Process()"))
    scan = src[first:src.index("    // Pass two maps", first)]
    # Count only outer loads. IsClusterMember also reads descriptors.
    assert scan.count("LoadTask(id);") == 1
    scan = scan.replace("LoadTask(id);", "loads.push_back(id); LoadTask(id);")
    mask = src.index("  __aicore__ uint32_t TaskHeaderMask(")
    readers = src[mask:src.index("  __aicore__ void InitIndices(", mask)]
    start = src.index("struct TaskState {")
    state = src[start:src.index("};", start) + 2]
    code = STUB + state + READER + readers + "\nvoid Run(){\n" + scan + "\n}\n};\n" + CASES
    exe = tmp_path / "c16_scan"
    subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(CSRC / "include"),
                    "-x", "c++", "-", "-o", str(exe)], input=code, text=True, check=True, timeout=30)
    subprocess.run([str(exe)], check=True, timeout=30)


STUB = r"""
#include "oscar_cv_schedule.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <vector>
#define __aicore__
#define ASCEND_IS_AIC (lane < 0)
#define ASCEND_IS_AIV (lane >= 0)
constexpr int kQueryRows=128, kKvRows=256;
int GetBlockNum(){return 20;}
int64_t Min64(int64_t a,int64_t b){return std::min(a,b);}
enum class HardEvent {MTE2_S, S_MTE2};
struct DataCopyParams {uint16_t blockCount,blockLen,srcStride,dstStride;};
struct Table {
  std::vector<int64_t> words;
  int scalar=0;
  int64_t operator[](int64_t i) const {return i;}
  int64_t GetValue(int64_t i){++scalar; return words.at(i);}
};
struct Buffer {
  std::array<int64_t,16> words{};
  bool ready=false;
  struct Local {
    Buffer& buf;
    int64_t GetValue(int i) const {assert(buf.ready); return buf.words.at(i);}
  };
  template<class T> Local Get(){return {*this};}
};
"""


READER = r"""
struct Reader {
  Table& taskGm;
  int lane,coreIndex;
  struct Geometry {int64_t tokens,hk,hq,splits,requests,optimizationMask;} g;
  int64_t qbegin,qcount,kvhead,kvbegin,kvend,request,split,kind,context,requestBegin,qOffset;
  int32_t taskError;
  std::array<int64_t,8> counters{};
  std::vector<int64_t> loads;
  std::vector<std::array<int64_t,3>> events;
  Buffer taskBuf,headerBuf;
  Buffer* pending=nullptr;
  int transfers=0, releases=0;
  template<HardEvent e> void Fence(){
    assert(pending);
    if(e==HardEvent::S_MTE2 && pending==&headerBuf) ++releases;
    pending->ready=e==HardEvent::MTE2_S;
  }
  void DataCopy(Buffer::Local dst,int64_t offset,DataCopyParams p){
    assert(&dst.buf==&headerBuf && !headerBuf.ready);
    assert(lane>=0 && p.blockCount>=1 && p.blockCount<=4);
    assert(offset%16==0 && p.blockLen==1 && p.dstStride==0);
    ++transfers;
    pending=&dst.buf;
    for(int j=0;j<p.blockCount;j++)
      for(int i=0;i<4;i++)
        dst.buf.words.at(j*4+i)=taskGm.words.at(offset+j*(1+p.srcStride)*4+i);
  }
  void DataCopy(Buffer::Local dst,int64_t offset,int count){
    assert(&dst.buf==&taskBuf);
    assert(lane>=0 && count==16 && offset%16==0);
    pending=&dst.buf;
    dst.buf.ready=false;
    for(int i=0;i<count;i++) dst.buf.words.at(i)=taskGm.words.at(offset+i);
  }
  void PublishStatus(int64_t id,int code){events.push_back({0,id,code});}
  void PublishEmpty(int64_t id,int code){events.push_back({1,id,code});}
  void VectorTask(int64_t id){events.push_back({2,id,qcount});}
  void CubeTask(){events.push_back({3,qbegin,split});}
"""


CASES = r"""
void masks(int lane){
  Table t;
  Reader r{t,lane,0};
  r.g.optimizationMask=15;
  assert(r.TaskHeaderMask(1,3,4)==15);
  r.g.optimizationMask=16;
  for(auto stride : {-1,0,16385,INT32_MAX})
    assert(r.TaskHeaderMask(1,stride,4)==15); // empty table catches accidental reads
  for(int stride : {1,3,12,16384}) for(int count=1;count<=4;count++){
    t.words.assign((2+(count-1)*stride)*16,77);
    for(unsigned bits=0;bits<(1u<<count);bits++){
      for(int j=0;j<count;j++)
        t.words.at((1+j*stride)*16+1)=(bits>>j&1)?(j%2?-1LL:1LL<<32):0;
      const int old=t.scalar;
      const unsigned mask=r.TaskHeaderMask(1,stride,count);
      assert(t.scalar-old==(lane<0?count:0));
      assert((mask&((1u<<count)-1))==bits);
    }
  }
  if(lane>=0) assert(r.transfers>0 && r.releases==r.transfers && !t.scalar);
}

void compare(int n,int heads,int group,int splits,int history,bool ragged){
  Table t;
  const int stride=heads*3*splits, tile=128/group;
  int leaders=0;
  for(int token=0;token<n;token++){
    const int begin=ragged && token>=13?13:0;
    const int stop=ragged && !begin?13:n;
    int count=(token-begin)%tile?0:std::min(tile,stop-token);
    if(ragged && token==0) count=10;
    if(ragged && token==10) count=-1; // padding
    if(ragged && token==11) count=1;  // new leader after padding
    if(ragged && token==12) count=-1; // descriptor error
    if(count) ++leaders;
    for(int j=0;j<stride;j++){
      const int kind=(j/splits)%3;
      const int start=kind==2?history:0;
      const int end=kind==0?history:start; // include empty KV ranges
      t.words.insert(t.words.end(),{token,count,j/(3*splits),start,end,begin?1:0,
          j%(3*splits),kind,history,begin,ragged && token==12?5:0,0,0,0,0,0});
    }
  }
  for(int lane : {-1,0,1}){
    int loaded=0,headers=0,zeros=0;
    std::vector<int> visited(n*stride);
    for(int core=0;core<GetBlockNum();core++){
      Reader a{t,lane,core,{n,heads,heads*group,splits,2,15}}, b=a;
      b.g.optimizationMask|=16;
      a.Run(); b.Run();
      assert(!a.transfers && a.events==b.events && a.counters==b.counters);
      for(auto event : b.events) if(event[0]==0){
        assert(!event[2] && !t.words.at(event[1]*16+1));
        ++zeros;
      }
      auto& ids=a.loads;
      for(auto id : ids) assert(++visited.at(id)==1);
      ids.erase(std::remove_if(ids.begin(),ids.end(),
          [&](int64_t id){return !t.words.at(id*16+1);}),ids.end());
      assert(ids==b.loads);
      loaded+=b.loads.size();
      headers+=b.transfers;
    }
    assert(std::count(visited.begin(),visited.end(),1)==n*stride);
    assert(loaded==leaders*stride);
    assert(zeros==(lane<0?0:n*stride-loaded));
    assert(headers==(lane<0?0:((n+3)/4)*stride));
  }
}
int main(){
  for(int lane : {-1,0,1}) masks(lane);
  for(int n : {1,2,3,4,335,336,337,16384}) compare(n,1,6,1,32768,false);
  for(int k : {8,16,32,64,128,256}) compare(719,2,6,3,k*1024-719,true);
  for(int group : {1,4,8}) compare(769,4,group,2,0,true);
}
"""
