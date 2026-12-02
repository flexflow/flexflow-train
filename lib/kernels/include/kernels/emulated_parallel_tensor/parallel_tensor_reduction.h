#ifndef _FLEXFLOW_LIB_KERNELS_INCLUDE_KERNELS_EMULATED_PARALLEL_TENSOR_PARALLEL_TENSOR_REDUCTION_H
#define _FLEXFLOW_LIB_KERNELS_INCLUDE_KERNELS_EMULATED_PARALLEL_TENSOR_PARALLEL_TENSOR_REDUCTION_H

#include "kernels/accessor.h"
#include "kernels/allocation.h"
#include "kernels/emulated_parallel_tensor/emulated_parallel_tensor.h"
#include "kernels/emulated_parallel_tensor/parallel_tensor_reduction.h"
#include "op-attrs/contractive_parallelism_operator_shard_signature_instance.h"
#include "op-attrs/expansive_parallelism_operator_shard_signature_instance.h"
#include "op-attrs/ff_dim_t.dtg.h"
#include "op-attrs/generic_operator_shard_binding.dtg.h"
#include "op-attrs/parallel_tensor_dim_idx_t.dtg.h"
#include "op-attrs/standard_operator_shard_signature_instance.h"
#include "op-attrs/tensor_slot_name.dtg.h"
#include "utils/int_ge_two/int_ge_two.h"

namespace FlexFlow {

std::function<std::map<TensorSlotName, EmulatedParallelTensor>(
    std::map<TensorSlotName, EmulatedParallelTensor> const &)>
    parallelize_standard_tensor_operation(
        StandardOperatorShardSignatureInstance const &shard_signature_instance,
        std::function<std::map<TensorSlotName, GenericTensorAccessorR>(
            std::map<TensorSlotName, GenericTensorAccessorR> const &)> const
            &operation);

std::function<EmulatedParallelTensor(EmulatedParallelTensor const &)>
    parallelize_expansive_parallel_tensor_operation(
        ExpansiveParallelismOperatorShardSignatureInstance const
            &shard_signature_instance,
        std::function<EmulatedParallelTensor(
            GenericTensorAccessorR const &)> const &operation);

std::function<EmulatedParallelTensor(EmulatedParallelTensor const &)>
    parallelize_contractive_parallel_tensor_operation(
        ContractiveParallelismOperatorShardSignatureInstance const
            &shard_signature_instance,
        std::function<GenericTensorAccessorR(
            EmulatedParallelTensor const &)> const &operation);

EmulatedParallelTensor fold_parallel_tensor_dimension(
    EmulatedParallelTensor const &input,
    parallel_tensor_dim_idx_t const &dim_idx,
    std::optional<positive_int> const &degree,
    std::function<
        GenericTensorAccessorR(GenericTensorAccessorR const &lhs,
                               GenericTensorAccessorR const &rhs)> const &);

EmulatedParallelTensor perform_parallel_tensor_reduction(
    EmulatedParallelTensor const &, int_ge_two degree, Allocator &);

EmulatedParallelTensor
    perform_parallel_tensor_discard_copy(EmulatedParallelTensor const &,
                                         int_ge_two degree);

EmulatedParallelTensor
    perform_parallel_tensor_combination(EmulatedParallelTensor const &,
                                        ff_dim_t dim_idx,
                                        int_ge_two degree,
                                        Allocator &);

GenericTensorAccessorR
    unparallelize_parallel_tensor(EmulatedParallelTensor const &, Allocator &);

EmulatedParallelTensor
    unparallelize_parallel_tensor_to_degrees(EmulatedParallelTensor const &,
                                             ParallelTensorDimDegrees const &,
                                             Allocator &);

bool lhs_is_approximately_unparallelizable_to_rhs(
    EmulatedParallelTensor const &lhs, EmulatedParallelTensor const &rhs);

} // namespace FlexFlow

#endif
