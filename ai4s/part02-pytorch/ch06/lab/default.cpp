// Isolate the compiled structured default route. CPU tensors, no autograd.
#include <torch/library.h>
#include <ATen/ops/index_add_compositeexplicitautogradnonfunctional_dispatch.h>
#include <ATen/core/Tensor.h>
namespace builtin = at::compositeexplicitautogradnonfunctional;
using at::Tensor;
Tensor functional(const Tensor& x, const Tensor& i, const Tensor& s) {
    return builtin::index_add(x, 0, i, s, 1);
}
Tensor mutate(Tensor x, const Tensor& i, const Tensor& s) {
    builtin::index_add_(x, 0, i, s, 1);
    return x;
}
TORCH_LIBRARY(chapter_six, m) {
    m.def("read(Tensor x, Tensor i, Tensor s) -> Tensor");
    m.def("write(Tensor(a!) x, Tensor i, Tensor s) -> Tensor(a!)");
}
TORCH_LIBRARY_IMPL(chapter_six, CPU, m) {
    m.impl("read", TORCH_FN(functional));
    m.impl("write", TORCH_FN(mutate));
}
