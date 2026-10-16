#ifndef _FLEXFLOW_OPS_KERNELS_CAST_KERNELS_CPU_H
#define _FLEXFLOW_OPS_KERNELS_CAST_KERNELS_CPU_H

#include "kernels/accessor.h"

namespace FlexFlow {

void cast_cpu_forward_kernel(GenericTensorAccessorR const &input,
                             GenericTensorAccessorW const &output);

void cast_cpu_backward_kernel(GenericTensorAccessorR const &output_grad,
                              GenericTensorAccessorW const &input_grad);

} // namespace FlexFlow

#endif
