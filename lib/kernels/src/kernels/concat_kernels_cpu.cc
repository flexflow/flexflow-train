#include "kernels/concat_kernels_cpu.h"
#include "kernels/accessor.h"
#include "kernels/local_cpu_allocator.h"
#include "kernels/tensor_accessor_binary_ops.h"
#include "kernels/tensor_accessor_concat.h"
#include "kernels/tensor_accessor_split.h"
#include "utils/containers/foldl1.h"

namespace FlexFlow {

void concat_cpu_forward_kernel(
    GenericTensorAccessorW const &output,
    std::vector<GenericTensorAccessorR> const &inputs,
    ff_dim_t axis) {

  return tensor_accessor_concat_to(inputs, axis, output);
}

void concat_cpu_backward_kernel(
    GenericTensorAccessorR const &output_grad,
    std::vector<GenericTensorAccessorW> const &input_grads,
    ff_dim_t axis) {

  std::vector<positive_int> input_grad_axis_sizes =
      transform(input_grads,
                [&](GenericTensorAccessorW const &input_grad) -> positive_int {
                  return dim_at_idx(input_grad.shape.dims, axis);
                });

  tensor_accessor_split_to(
      /*input=*/output_grad,
      /*axis=*/axis,
      /*sizes=*/input_grad_axis_sizes,
      /*outputs=*/input_grads);
}

} // namespace FlexFlow
