#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_GENERIC_OPERATOR_TASK_GROUP_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_GENERIC_OPERATOR_TASK_GROUP_H

#include "op-attrs/generic_operator_task_group.dtg.h"

namespace FlexFlow {

GenericOperatorShardBinding
    generic_op_task_group_get_binding_for_task_space_coord(
        GenericOperatorTaskGroup const &, TaskSpaceCoordinate const &);

[[nodiscard]] GenericOperatorShardSignatureInstance
    generic_operator_shard_signature_instance_for_generic_operator_task_group(
        GenericOperatorTaskGroup const &);

[[nodiscard]] OperatorTaskSpace task_space_for_generic_operator_task_group(
    GenericOperatorTaskGroup const &);

OperatorSpaceToParallelTensorSpaceMapping
    generic_operator_task_group_get_operator_to_ptensor_mapping(
        GenericOperatorTaskGroup const &, TensorSlotName);

} // namespace FlexFlow

#endif
