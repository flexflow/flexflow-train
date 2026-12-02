#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_PARALLELISM_OPERATOR_TASK_SHARD_BINDING_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_PARALLELISM_OPERATOR_TASK_SHARD_BINDING_H

#include "op-attrs/parallel_tensor_space_coordinate.dtg.h"
#include "op-attrs/parallelism_operator_shard_binding.dtg.h"
#include "op-attrs/parallelism_operator_task_shard_binding.dtg.h"
#include "op-attrs/tensor_slot_name.dtg.h"

namespace FlexFlow {

ParallelTensorSpaceCoordinate parallelism_operator_task_shard_binding_get_slot(
    ParallelismOperatorTaskShardBinding const &, TensorSlotName);

ParallelismOperatorShardBinding
    parallelism_operator_shard_binding_from_task_shard_binding(
        ParallelismOperatorTaskShardBinding const &);

} // namespace FlexFlow

#endif
