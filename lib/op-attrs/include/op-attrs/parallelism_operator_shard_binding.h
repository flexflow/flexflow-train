#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_PARALLELISM_OPERATOR_SHARD_BINDING_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_PARALLELISM_OPERATOR_SHARD_BINDING_H

#include "op-attrs/generic_operator_shard_binding.dtg.h"
#include "op-attrs/parallel_tensor_space_coordinate.dtg.h"
#include "op-attrs/parallelism_operator_shard_binding.dtg.h"
#include "op-attrs/tensor_slot_name.dtg.h"

namespace FlexFlow {

ParallelTensorSpaceCoordinate parallelism_operator_shard_binding_get_slot_name(
    ParallelismOperatorShardBinding const &binding, TensorSlotName slot_name);

GenericOperatorShardBinding
    generic_operator_shard_binding_from_parallelism_operator_shard_binding(
        ParallelismOperatorShardBinding const &);

} // namespace FlexFlow

#endif
