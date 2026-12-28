#include <torch/library.h>
#include <ATen/ATen.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUFunctions.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
extern "C" int fan26(void*,uint8_t*,uint8_t*,uint64_t,int,int);
namespace {
at::Tensor fan(const at::Tensor& u,at::IntArrayRef p,int64_t teams){
    TORCH_CHECK(p.size()==9 && p[0]==0 && p[8]==140 && teams>=1 && teams<=16,"bad plan");
    uint64_t code=0;
    for(int i=0;i<8;++i){
        TORCH_CHECK(p[i+1]>=p[i] && p[i+1]<=140,"invalid boundary");
        code|=uint64_t(p[i+1])<<(8*i);
    }
    TORCH_CHECK(u.device().type()==c10::DeviceType::PrivateUse1 && u.get_device()==c10_npu::current_device(),"wrong device");
    TORCH_CHECK(u.layout()==c10::kStrided && u.dim()==2 && u.size(1)==37 && u.scalar_type()==at::kFloat,"shape");
    TORCH_CHECK(u.is_contiguous() && u.storage_offset()%8==0 && !u.is_neg() &&
       at_npu::native::get_npu_format(u)==ACL_FORMAT_ND && reinterpret_cast<uintptr_t>(u.data_ptr())%32==0,"layout");
    int64_t n=u.size(0)/8;
    TORCH_CHECK(n*8==u.size(0) && n>0 && n<=4096,"limit");
    auto s=c10_npu::getCurrentNPUStream(u.get_device());
    u.record_stream(s.unwrap());
    auto x=at::empty({n*140,37},u.options());
    int rc=fan26(s.stream(),(uint8_t*)u.data_ptr(),(uint8_t*)x.data_ptr(),code,int(n),int(teams));
    TORCH_CHECK(!rc,"FanBack device=",u.get_device()," copies=",n," status=",rc);
    return x;
}
}
TORCH_LIBRARY_IMPL(recv26,PrivateUse1,m){m.impl("fan",&fan);}
