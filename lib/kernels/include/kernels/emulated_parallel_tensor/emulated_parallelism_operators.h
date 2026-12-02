#ifndef _FLEXFLOW_LIB_KERNELS_INCLUDE_KERNELS_EMULATED_PARALLEL_TENSOR_EMULATED_PARALLELISM_OPERATORS_H
#define _FLEXFLOW_LIB_KERNELS_INCLUDE_KERNELS_EMULATED_PARALLEL_TENSOR_EMULATED_PARALLELISM_OPERATORS_H

#include "kernels/allocation.h"
#include "kernels/emulated_parallel_tensor/emulated_parallel_tensor.h"
#include "op-attrs/ops/combine_attrs.dtg.h"
#include "op-attrs/ops/reduction_attrs.dtg.h"
#include "op-attrs/ops/repartition_attrs.dtg.h"
#include "op-attrs/ops/replicate_attrs.dtg.h"

namespace FlexFlow {

EmulatedParallelTensor
    perform_emulated_repartition(RepartitionAttrs const &attrs,
                                 GenericTensorAccessorR const &input,
                                 Allocator &allocator);

GenericTensorAccessorR
    perform_emulated_combine(CombineAttrs const &attrs,
                             EmulatedParallelTensor const &input,
                             Allocator &allocator);

EmulatedParallelTensor
    perform_emulated_replicate(ReplicateAttrs const &attrs,
                               GenericTensorAccessorR const &input,
                               Allocator &allocator);

GenericTensorAccessorR
    perform_emulated_reduction(ReductionAttrs const &attrs,
                               EmulatedParallelTensor const &input,
                               Allocator &allocator);

} // namespace FlexFlow

#endif
