#ifndef _FLEXFLOW_LIB_KERNELS_INCLUDE_KERNELS_BROADCAST_KERNELS_H
#define _FLEXFLOW_LIB_KERNELS_INCLUDE_KERNELS_BROADCAST_KERNELS_H

#include "kernels/accessor.h"
#include "kernels/device_stream_t.dtg.h"

namespace FlexFlow {

void broadcast_forward_kernel(device_stream_t const &stream,
                              GenericTensorAccessorR const &input,
                              GenericTensorAccessorW const &output);

void broadcast_backward_kernel(device_stream_t const &stream,
                               GenericTensorAccessorR const &output_grad,
                               GenericTensorAccessorW const &input_grad);

} // namespace FlexFlow

#endif
