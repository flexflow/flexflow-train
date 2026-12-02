#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_GENERIC_OPERATOR_SHARD_BINDING_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_GENERIC_OPERATOR_SHARD_BINDING_H

#include "op-attrs/generic_operator_shard_binding.dtg.h"
#include "op-attrs/generic_operator_task_shard_binding.dtg.h"
#include "op-attrs/tensor_role.dtg.h"
#include "op-attrs/tensor_slot_name.dtg.h"

namespace FlexFlow {

[[nodiscard]] GenericOperatorShardBinding
    generic_operator_mapped_shard_binding_from_task_shard_binding(
        GenericOperatorTaskShardBinding const &);

ParallelTensorSpaceCoordinate
    generic_operator_shard_binding_ptensor_space_coord_for_slot_name(
        GenericOperatorShardBinding const &, TensorSlotName const &);

} // namespace FlexFlow

#endif
