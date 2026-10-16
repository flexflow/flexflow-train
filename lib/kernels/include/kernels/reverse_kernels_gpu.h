#ifndef _FLEXFLOW_LIB_KERNELS_INCLUDE_KERNELS_REVERSE_KERNELS_GPU_H
#define _FLEXFLOW_LIB_KERNELS_INCLUDE_KERNELS_REVERSE_KERNELS_GPU_H

#include "kernels/accessor.h"
#include "kernels/device.h"
#include "op-attrs/ops/reverse_attrs.dtg.h"

namespace FlexFlow {

void reverse_gpu_forward_kernel(ffStream_t stream,
                                ReverseAttrs const &attrs,
                                GenericTensorAccessorR const &input,
                                GenericTensorAccessorW const &output);

void reverse_gpu_backward_kernel(ffStream_t stream,
                                 ReverseAttrs const &attrs,
                                 GenericTensorAccessorR const &output_grad,
                                 GenericTensorAccessorW const &input_grad);

} // namespace FlexFlow

#endif
