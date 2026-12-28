// A self-contained CPU reference. No GPU or NPU kernels are registered.
#include <torch/library.h>
#include <ATen/ATen.h>
#include <ATen/Dispatch.h>
#include <cstdint>

namespace {
at::Tensor row_sum(const at::Tensor& x, const at::Tensor& ptr) {
    TORCH_CHECK(x.device().is_cpu() && ptr.device().is_cpu(), "CPU only");
    TORCH_CHECK(x.layout()==at::kStrided && ptr.layout()==at::kStrided, "strided");
    TORCH_CHECK(x.dim()==2 && x.size(1)>0 && ptr.dim()==1 && ptr.numel()>=1, "rank/size");
    TORCH_CHECK(ptr.scalar_type()==at::kLong, "int64 boundaries required");
    TORCH_CHECK(x.scalar_type()==at::kFloat || x.scalar_type()==at::kDouble, "values");
    const auto E=x.size(0), C=x.size(1), R=ptr.numel()-1;
    auto bounds=ptr.resolve_neg().contiguous();
    const auto* p=bounds.const_data_ptr<int64_t>();
    TORCH_CHECK(p[0]==0 && p[R]==E, "endpoints");
    for (int64_t r=0; r<R; ++r) {
        TORCH_CHECK(p[r]>=0 && p[r]<=p[r+1] && p[r+1]<=E, "invalid boundary");
    }
    auto values=x.resolve_neg();
    auto y=at::zeros({R,C},x.options());
    if (E==0) return y;
    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(),"row_sum_cpu",[&]{
        auto a=values.accessor<scalar_t,2>();
        auto b=y.accessor<scalar_t,2>();
        for (int64_t r=0;r<R;++r) {
            for (int64_t e=p[r];e<p[r+1];++e) {
                for (int64_t c=0;c<C;++c) b[r][c]+=a[e][c];
            }
        }
    });
    return y;
}
}
TORCH_LIBRARY(rowcpu, m) {
    m.def("reduce(Tensor x, Tensor ptr) -> Tensor");
}
TORCH_LIBRARY_IMPL(rowcpu, CPU, m) {
    m.impl("reduce", TORCH_FN(row_sum));
}
