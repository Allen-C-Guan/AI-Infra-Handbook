// Registration and the ownership boundary for the standalone 950DT teaching kernel.
#include <torch/library.h>
#include <ATen/ATen.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUFunctions.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
extern "C" int send26(void*,uint8_t*,uint8_t*,uint8_t*,uint64_t,int,int,int,int,int,int,int*);

namespace {
uint64_t check(at::IntArrayRef p,int64_t mode,int64_t cut,bool rotate,int64_t teams){
    TORCH_CHECK(p.size()==9 && p[0]==0 && p[8]==140,"expected 9 entries spanning 0..140");
    TORCH_CHECK(mode>=0 && mode<=5 && cut>=-1 && cut<8 && teams>=1 && teams<=16,"bad configuration");
    TORCH_CHECK(mode!=5 || (cut==-1 && !rotate),"packed plan owns every row");
    uint64_t word=0;
    for(int r=0;r<8;++r){
        TORCH_CHECK(p[r+1]>=p[r] && p[r+1]<=140,"invalid boundary at ",r+1);
        TORCH_CHECK(cut!=r || p[r+1]-p[r]>=4,"split shorter than four rows");
        word|=uint64_t(p[r+1])<<(8*r);
    }
    return word;
}
at::Tensor execute(const at::Tensor& x,at::IntArrayRef ptr,int64_t mode,int64_t cut,bool rotate,int64_t teams,bool transpose){
    const auto code=check(ptr,mode,cut,rotate,teams);
    TORCH_CHECK(x.device().type()==c10::DeviceType::PrivateUse1 && x.get_device()==c10_npu::current_device(),"wrong device");
    TORCH_CHECK(x.layout()==c10::kStrided && x.dim()==2 && x.size(1)==37 && x.scalar_type()==at::kFloat,"expected [*,37] FP32");
    TORCH_CHECK(x.is_contiguous() && !x.is_neg() && x.storage_offset()%8==0 &&
        at_npu::native::get_npu_format(x)==ACL_FORMAT_ND,"require contiguous ND, aligned offset");
    const int64_t rows=transpose?8:140;
    const int64_t copies=x.size(0)/rows;
    TORCH_CHECK(copies>=1 && copies<=4096 && rows*copies==x.size(0),"wrong number of copies");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr())%32==0,"unaligned base address");
    auto stream=c10_npu::getCurrentNPUStream(x.get_device());
    x.record_stream(stream.unwrap());
    auto y=at::empty({copies*(transpose?140:8),37},x.options());
    at::Tensor scratch;
    if(!transpose && cut>=0)scratch=at::empty({copies,4,37},x.options());
    auto tmp=scratch.defined()?scratch.data_ptr():y.data_ptr();
    // Drain pending host submissions before direct launches. Do not cache this handle.
    auto raw=stream.stream();
    int stage=-1;
    int rc=send26(raw,(uint8_t*)x.data_ptr(),(uint8_t*)y.data_ptr(),(uint8_t*)tmp,code,
                  int(copies),int(mode),int(cut),rotate,int(teams),transpose?3:0,&stage);
    TORCH_CHECK(rc==0,"receiver26 stage=",stage," rc=",rc," mode=",mode," cut=",cut,
                " copies=",copies," device=",x.get_device()," stream=",stream.id());
    return y;  // scratch used only on its allocation stream, through the second launch
}
at::Tensor reduce(const at::Tensor& x,at::IntArrayRef p,int64_t mode,int64_t cut,bool rotate,int64_t teams){
    return execute(x,p,mode,cut,rotate,teams,false);
}
at::Tensor pull(const at::Tensor& dy,at::IntArrayRef p,int64_t teams){
    return execute(dy,p,5,-1,false,teams,true);
}
}
TORCH_LIBRARY_IMPL(recv26,PrivateUse1,m){
    m.impl("reduce",&reduce);
    m.impl("pull",&pull);
}
