#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_CONTRACTIVE_PARALLELISM_OPERATOR_TASK_SHARD_BINDING_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_CONTRACTIVE_PARALLELISM_OPERATOR_TASK_SHARD_BINDING_H

#include "op-attrs/contractive_parallelism_operator_task_shard_binding.dtg.h"
#include "op-attrs/parallelism_operator_task_shard_binding.dtg.h"

namespace FlexFlow {

std::set<ParallelismOperatorTaskShardBinding>
    task_shard_binding_set_for_contractive_shard_binding(
        ContractiveParallelismOperatorTaskShardBinding const &);

} // namespace FlexFlow

#endif
