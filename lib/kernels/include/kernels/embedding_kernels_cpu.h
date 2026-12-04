#ifndef _FLEXFLOW_LIB_KERNELS_INCLUDE_KERNELS_EMBEDDING_KERNELS_CPU_H
#define _FLEXFLOW_LIB_KERNELS_INCLUDE_KERNELS_EMBEDDING_KERNELS_CPU_H

#include "kernels/accessor.h"
#include "op-attrs/ops/embedding_attrs.dtg.h"

namespace FlexFlow {

void embedding_cpu_forward_kernel(GenericTensorAccessorR const &input,
                                  GenericTensorAccessorW const &output,
                                  GenericTensorAccessorR const &weight,
                                  std::optional<AggregateOp> aggr);

void embedding_cpu_backward_kernel(GenericTensorAccessorR const &output_grad,
                                   GenericTensorAccessorR const &input,
                                   GenericTensorAccessorW const &weight_grad,
                                   std::optional<AggregateOp> aggr);

} // namespace FlexFlow

#endif
