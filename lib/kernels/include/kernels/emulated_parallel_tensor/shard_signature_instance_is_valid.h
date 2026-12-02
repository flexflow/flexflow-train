#ifndef _FLEXFLOW_LIB_KERNELS_INCLUDE_KERNELS_EMULATED_PARALLEL_TENSOR_SHARD_SIGNATURE_INSTANCE_IS_VALID_H
#define _FLEXFLOW_LIB_KERNELS_INCLUDE_KERNELS_EMULATED_PARALLEL_TENSOR_SHARD_SIGNATURE_INSTANCE_IS_VALID_H

#include "kernels/emulated_parallel_tensor/emulated_parallel_tensor.h"
#include "op-attrs/computation_graph_op_attrs.dtg.h"
#include "op-attrs/contractive_parallel_op_attrs.dtg.h"
#include "op-attrs/expansive_parallel_op_attrs.dtg.h"
#include "op-attrs/parallel_tensor_shape.dtg.h"
#include "op-attrs/tensor_slot_name.dtg.h"

namespace FlexFlow {

bool standard_operator_shard_signature_instance_is_valid(
    ComputationGraphOpAttrs const &,
    std::map<TensorSlotName, ParallelTensorShape> const &input_shapes,
    std::function<std::map<TensorSlotName, GenericTensorAccessorR>(
        std::map<TensorSlotName, GenericTensorAccessorR> const &)> const
        &run_op,
    int seed);

bool expansive_parallelism_operator_shard_signature_instance_is_valid(
    ExpansiveParallelOpAttrs const &,
    ParallelTensorShape const &input_shape,
    std::function<EmulatedParallelTensor(GenericTensorAccessorR const &)>
        run_op,
    int seed);

bool contractive_parallelism_operator_shard_signature_instance_is_valid(
    ContractiveParallelOpAttrs const &,
    ParallelTensorShape const &input_shape,
    std::function<GenericTensorAccessorR(EmulatedParallelTensor const &)>
        run_op,
    int seed);

} // namespace FlexFlow

#endif
