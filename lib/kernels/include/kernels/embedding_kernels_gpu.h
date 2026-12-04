#ifndef _FLEXFLOW_LIB_KERNELS_INCLUDE_KERNELS_EMBEDDING_KERNELS_GPU_H
#define _FLEXFLOW_LIB_KERNELS_INCLUDE_KERNELS_EMBEDDING_KERNELS_GPU_H

#include "kernels/accessor.h"
#include "kernels/device.h"
#include "op-attrs/ops/embedding.h"

namespace FlexFlow {

void embedding_gpu_forward_kernel(ffStream_t stream,
                                  GenericTensorAccessorR const &input,
                                  GenericTensorAccessorW const &output,
                                  GenericTensorAccessorR const &weight,
                                  std::optional<AggregateOp> aggr);
void embedding_gpu_backward_kernel(ffStream_t stream,
                                   GenericTensorAccessorR const &output,
                                   GenericTensorAccessorR const &input,
                                   GenericTensorAccessorW const &weight_grad,
                                   std::optional<AggregateOp> aggr);

} // namespace FlexFlow

#endif
