#ifndef _FLEXFLOW_OPS_KERNELS_REVERSE_KERNELS_CPU_H
#define _FLEXFLOW_OPS_KERNELS_REVERSE_KERNELS_CPU_H

#include "kernels/accessor.h"
#include "op-attrs/ops/reverse_attrs.dtg.h"

namespace FlexFlow {

void reverse_cpu_forward_kernel(ReverseAttrs const &attrs,
                                GenericTensorAccessorR const &input,
                                GenericTensorAccessorW const &output);

void reverse_cpu_backward_kernel(ReverseAttrs const &attrs,
                                 GenericTensorAccessorR const &output_grad,
                                 GenericTensorAccessorW const &input_grad);

} // namespace FlexFlow

#endif // _FLEXFLOW_OPS_KERNELS_REVERSE_KERNELS_CPU_H
