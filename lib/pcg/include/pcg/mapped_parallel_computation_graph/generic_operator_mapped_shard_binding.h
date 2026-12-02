#ifndef _FLEXFLOW_LIB_PCG_INCLUDE_PCG_MAPPED_PARALLEL_COMPUTATION_GRAPH_GENERIC_OPERATOR_MAPPED_SHARD_BINDING_H
#define _FLEXFLOW_LIB_PCG_INCLUDE_PCG_MAPPED_PARALLEL_COMPUTATION_GRAPH_GENERIC_OPERATOR_MAPPED_SHARD_BINDING_H

#include "op-attrs/tensor_slot_name.dtg.h"
#include "pcg/mapped_parallel_computation_graph/generic_operator_mapped_shard_binding.dtg.h"
#include "utils/int_ge_two/int_ge_two.h"
#include <optional>
#include <set>

namespace FlexFlow {

std::pair<ParallelTensorSpaceCoordinate, GenericOperatorMappedShardBinding>
    generic_operator_mapped_shard_binding_project_out_key(
        GenericOperatorMappedShardBinding const &, TensorSlotName);

std::optional<positive_int>
    generic_operator_mapped_shard_bindings_are_k_unique_on_slot(
        std::set<GenericOperatorMappedShardBinding> const &, TensorSlotName);

std::optional<int_ge_two>
    generic_operator_mapped_shard_bindings_are_strict_k_unique_on_slot(
        std::set<GenericOperatorMappedShardBinding> const &, TensorSlotName);

bool generic_operator_mapped_shard_bindings_are_unique_on_slot(
    std::set<GenericOperatorMappedShardBinding> const &, TensorSlotName);

} // namespace FlexFlow

#endif
