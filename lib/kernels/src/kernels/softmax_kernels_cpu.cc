#include "kernels/softmax_kernels_cpu.h"
#include "kernels/local_cpu_allocator.h"
#include "kernels/reduce_tensor_accessor.h"
#include "kernels/tensor_accessor_binary_ops.h"
#include "kernels/tensor_accessor_promote_dims.h"
#include "kernels/tensor_accessor_unary_ops.h"
#include "utils/containers/get_element_type.h"
#include "utils/containers/sum.h"
#include "utils/not_implemented.h"
#include "utils/overload.h"
#include <libassert/assert.hpp>

namespace FlexFlow {

void softmax_cpu_forward_kernel(SoftmaxAttrs const &attrs,
                                GenericTensorAccessorR const &input,
                                GenericTensorAccessorW const &output) {
  tensor_accessor_softmax_to(input, nonempty_set<ff_dim_t>{attrs.dim}, output);
}

void softmax_cpu_backward_kernel(SoftmaxAttrs const &attrs,
                                 GenericTensorAccessorR const &output,
                                 GenericTensorAccessorR const &output_grad,
                                 GenericTensorAccessorR const &input,
                                 GenericTensorAccessorW const &input_grad) {
  NOT_IMPLEMENTED();
}

} // namespace FlexFlow
