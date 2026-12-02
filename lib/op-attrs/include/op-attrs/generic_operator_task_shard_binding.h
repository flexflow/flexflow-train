#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_GENERIC_OPERATOR_TASK_SHARD_BINDING_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_GENERIC_OPERATOR_TASK_SHARD_BINDING_H

#include "op-attrs/generic_operator_task_shard_binding.dtg.h"
#include <set>

namespace FlexFlow {

GenericOperatorTaskShardBinding
    restrict_generic_operator_task_shard_binding_to_slots(
        GenericOperatorTaskShardBinding const &,
        std::set<TensorSlotName> const &);

} // namespace FlexFlow

#endif
