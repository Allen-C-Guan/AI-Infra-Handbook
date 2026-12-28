// GE specializes the graph to ONE recv37.v1 skew sample. Only graph-owned inputs may enter.
#include <ATen/ATen.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUFunctions.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"

extern "C" int send26(void*,uint8_t*,uint8_t*,uint8_t*,uint64_t,int,int,int,int,int,int,int*);
namespace {
template<bool Reverse> at::Tensor single(const at::Tensor& x){
    TORCH_CHECK(x.device().type()==c10::DeviceType::PrivateUse1 &&
        x.get_device()==c10_npu::current_device(),"GE input device");
    TORCH_CHECK(x.scalar_type()==at::kFloat && x.dim()==2 &&
        x.size(0)==(Reverse?8:140) && x.size(1)==37 && x.is_contiguous() &&
        x.storage_offset()==0 && !x.is_neg(),"GE shape");
    TORCH_CHECK(x.storage().data_ptr().get_context()==nullptr,"requires a borrowed GE address");
    TORCH_CHECK(at_npu::native::get_npu_format(x)==ACL_FORMAT_ND &&
        reinterpret_cast<uintptr_t>(x.data_ptr())%32==0,"GE format or address");
    auto s=c10_npu::getCurrentNPUStream(x.get_device());
    auto raw=s.stream();
    TORCH_CHECK(c10_npu::getStreamFromExternal(raw,x.get_device())==s,"GE callback stream required");
    // Input lifetime belongs to the graph; one stream and no independently allocated scratch.
    auto y=at::empty({Reverse?140:8,37},x.options());
    constexpr uint64_t skew=0x8c8a892808030100ULL;
    int stage=-1;
    auto dest=(uint8_t*)y.data_ptr();
    int rc=send26(raw,(uint8_t*)x.data_ptr(),dest,dest,skew,1,5,-1,0,1,Reverse?3:0,&stage);
    TORCH_CHECK(!rc,"GE stage=",stage," rc=",rc);
    return y;
}
}
TORCH_LIBRARY(recv26graph,m){
    m.def("page(Tensor x) -> Tensor");
    m.def("adj(Tensor g) -> Tensor");
}
TORCH_LIBRARY_IMPL(recv26graph,PrivateUse1,m){
    m.impl("page",&single<false>);
    m.impl("adj",&single<true>);
}
