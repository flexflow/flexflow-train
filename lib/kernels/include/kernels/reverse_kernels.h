#ifndef _FLEXFLOW_OPS_KERNELS_REVERSE_KERNELS_H
#define _FLEXFLOW_OPS_KERNELS_REVERSE_KERNELS_H

#include "kernels/accessor.h"
#include "kernels/device_stream_t.dtg.h"
#include "op-attrs/ops/reverse_attrs.dtg.h"

namespace FlexFlow {

void reverse_forward_kernel(device_stream_t const &stream,
                            ReverseAttrs const &attrs,
                            GenericTensorAccessorR const &input,
                            GenericTensorAccessorW const &output);

void reverse_backward_kernel(device_stream_t const &stream,
                             ReverseAttrs const &attrs,
                             GenericTensorAccessorR const &output_grad,
                             GenericTensorAccessorW const &input_grad);

} // namespace FlexFlow

#endif // _FLEXFLOW_OPS_KERNELS_REVERSE_KERNELS_H
