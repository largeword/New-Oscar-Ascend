"""Exercise the generated Q1 block against the unchanged one-query Q4 path.

Host stand-ins test bounds, error propagation and calls to the reduction
primitives. The separate paired CANN fixture checks actual CPU-debug outputs.
"""
import shutil
import subprocess

import pytest

from tools import generate_official_attention as generated


def test_q1_masks_errors_and_finite_checks(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires C++ compiler")
    source = (generated.ROOT / "csrc/kernels/attention_cv_official_decode.cpp").read_text()
    helpers = "\n".join(source[slice(*generated.function_bounds(source, name))]
                        for name in ("AddVisibleRange", "CheckQ1Scores"))
    start = source.index("    const int32_t jEnd=", source.index("void Softmax("))
    stop = source.index("    // The two 16-row max/sum", start)
    cpp = tmp_path / "check.cpp"
    cpp.write_text(r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#define __aicore__
#define __ubuf__
#define ASCEND_IS_AIV (true)
constexpr int kKvRows=256,kHalfRows=16,kElements=16384,PIPE_V=1;
constexpr float kNegativeInfinity=-INFINITY;
enum class HardEvent { V_S,S_V };
enum class MaskMode { COUNTER };
int count=0, checks=0, fallback=0;
int64_t sumBits=0;
template<HardEvent> void Fence(){}
template<int> void PipeBarrier(){}
void SetMaskCount(){assert(!count);}
template<class T,MaskMode> void SetVectorMask(int n){count=n;}
void SetMaskNorm(){}
void ResetMask(){count=0;}
int64_t get_acc_val(){return sumBits;}
int64_t Min64(int64_t a,int64_t b){return std::min(a,b);}
int64_t Max64(int64_t a,int64_t b){return std::max(a,b);}
bool Finite(float x){return std::isfinite(x);}
template<class T> struct LocalTensor {
  T* p;
  T* GetPhyAddr() const{return p;}
  T GetValue(int i) const{return p[i];}
  LocalTensor operator[](int i) const{return {p+i};}
};
using Tensor=LocalTensor<float>;
struct Buf {
  float data[kHalfRows*kKvRows];
  template<class T> Tensor Get(int n){assert(n<=kHalfRows*kKvRows);return {data};}
};
void Abs(Tensor out, Tensor in,int n){
  assert(n<=2048);for(int i=0;i<n;++i)out.p[i]=std::abs(in.p[i]);
}
float sum(float* p,int n){float a=0;for(int i=0;i<n;++i)a+=p[i];return a;}
void vcadd(float*,float* src,int,int,int,int,int){
  assert(count>=512 && count<=2048);
  float v=sum(src,count);std::memcpy(&sumBits,&v,4);++checks;
}
void ReduceSum(Tensor out,Tensor in,Tensor,int n){*out.p=sum(in.p,n);}
void Duplicate(Tensor out,float x,int n){std::fill_n(out.p,n,x);}
namespace oscar_c16_softmax {
bool FiniteRows256(Tensor,Tensor in,int rows){
  ++fallback; assert(!count);
  for(int i=0;i<rows;++i)if(!Finite(sum(in.p+256*i,256)))return false;
  return true;
}}
namespace oscar_official_finite {
bool FiniteRows256(Tensor dst,Tensor in,Tensor,int rows){
  return oscar_c16_softmax::FiniteRows256(dst,in,rows);
}}
namespace oscar_range_mask {
void MaskComplement(Tensor out,int a,int b,int c,int d){
  assert(!count);
  for(int i=0;i<256;++i)if(!(a<=i&&i<b || c<=i&&i<d))out.p[i]=-INFINITY;
}}
struct Reader {
  Buf naturalBuf,dequantBuf;
  struct {int64_t sink,recent;} g;
  int error;
""" + helpers + r"""
  template<int OwnerTile> void run(Tensor scores,int group,int kind,int64_t context,
                                   int64_t qbegin,int64_t start,int64_t kvend){
    int activeRows=group,rowBase=0,requestBegin=0;
    float buf[32];Tensor tmp{buf};
""" + source[start:stop] + r"""
  }
};
int main(){
  Reader r;
  constexpr float high=std::numeric_limits<float>::max();
  for(int heads=1;heads<=8;++heads)
  for(int context:{0,7,64,65,330,32768,262144})
  for(int sink:{0,64,320})
  for(int recent:{1,8,257})
  for(int shift:{0,3})
  for(int kind:{0,1,2})
  for(int offset:{0,1,64,256,320}){
    const int start=(kind==2?context:0)+offset;
    const int stop=kind==0?context:kind==1?std::min(sink,context)+
        context-std::max(std::min(sink,context),context+1-recent):context+4;
    if(start>=stop)continue;
    for(int fault=0;fault<5;++fault){
      float a[2048],b[2048];
      std::fill_n(a,2048,-INFINITY);
      std::fill_n(a,heads*256,1.f);
      // Last column may be masked, but any nonempty row must check it first.
      float* last=a+heads*256-1;
      if(fault==1)*last=NAN;
      if(fault==2)*last=INFINITY;
      if(fault>=3){last[-1]=high;*last=fault==3?high:-high;}
      std::memcpy(b,a,sizeof(a));
      r.g={sink,recent}; r.error=4;
      r.run<4>({a},heads,kind,context,shift,start,stop);
      int expected=r.error;
      checks=fallback=0;r.error=4;
      r.run<1>({b},heads,kind,context,shift,start,stop);
      assert(expected==r.error && !count && !std::memcmp(a,b,sizeof(a)));
      if(std::all_of(b,b+heads*256,[](float v){return v==-INFINITY;})){
        assert(!checks && !fallback && r.error==4);
      }else{
        assert(checks==(heads>1) && fallback==(heads==1 || fault!=0));
        assert(r.error==((fault==0 || fault==4)?4:2));
      }
    }
  }
}
""")
    binary = tmp_path / "check"
    subprocess.run([compiler, "-std=c++17", "-O2", "-fno-strict-aliasing",
                    str(cpp), "-o", str(binary)], check=True)
    subprocess.run([binary], cwd=tmp_path, check=True)
