#ifndef _FLEXFLOW_OPS_KERNELS_EMBEDDING_KERNELS_H
#define _FLEXFLOW_OPS_KERNELS_EMBEDDING_KERNELS_H

#include "kernels/accessor.h"
#include "kernels/device_stream_t.dtg.h"
#include "op-attrs/ops/embedding_attrs.dtg.h"

namespace FlexFlow {

void embedding_forward_kernel(device_stream_t const &stream,
                              GenericTensorAccessorR const &input,
                              GenericTensorAccessorW const &output,
                              GenericTensorAccessorR const &weight,
                              std::optional<AggregateOp> aggr);

void embedding_backward_kernel(device_stream_t const &stream,
                               GenericTensorAccessorR const &output_grad,
                               GenericTensorAccessorR const &input,
                               GenericTensorAccessorW const &weight_grad,
                               std::optional<AggregateOp> aggr);

} // namespace FlexFlow

#endif // _FLEXFLOW_OPS_KERNELS_EMBEDDING_KERNELS_H
