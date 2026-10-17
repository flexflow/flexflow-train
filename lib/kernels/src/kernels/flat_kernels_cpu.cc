#include "kernels/flat_kernels_cpu.h"
#include "kernels/tensor_accessor_reshape.h"

namespace FlexFlow {

void flat_cpu_forward_kernel(GenericTensorAccessorR const &input,
                             GenericTensorAccessorW const &output) {
  tensor_accessor_reshape_to(input, output.shape.dims, output);
}

void flat_cpu_backward_kernel(GenericTensorAccessorR const &output_grad,
                              GenericTensorAccessorW const &input_grad) {
  tensor_accessor_reshape_to(output_grad, input_grad.shape.dims, input_grad);
}

} // namespace FlexFlow
