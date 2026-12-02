#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_EXPANSIVE_PARALLELISM_OPERATOR_TASK_SHARD_BINDING_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_EXPANSIVE_PARALLELISM_OPERATOR_TASK_SHARD_BINDING_H

#include "op-attrs/expansive_parallelism_operator_task_shard_binding.dtg.h"
#include "op-attrs/parallelism_operator_task_shard_binding.dtg.h"

namespace FlexFlow {

std::set<ParallelismOperatorTaskShardBinding>
    task_shard_binding_set_for_expansive_shard_binding(
        ExpansiveParallelismOperatorTaskShardBinding const &);

} // namespace FlexFlow

#endif
