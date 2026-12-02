#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_GET_OPERATOR_TASK_GROUP_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_GET_OPERATOR_TASK_GROUP_H

#include "op-attrs/computation_graph_op_attrs.dtg.h"
#include "op-attrs/contractive_parallel_op_attrs.dtg.h"
#include "op-attrs/contractive_parallelism_operator_task_group.h"
#include "op-attrs/expansive_parallel_op_attrs.dtg.h"
#include "op-attrs/expansive_parallelism_operator_task_group.h"
#include "op-attrs/generic_operator_task_group.dtg.h"
#include "op-attrs/parallel_op_attrs.dtg.h"
#include "op-attrs/parallel_tensor_dim_degrees.dtg.h"
#include "op-attrs/pcg_operator_attrs.dtg.h"
#include "op-attrs/tensor_slot_name.dtg.h"

namespace FlexFlow {

GenericOperatorTaskGroup get_generic_operator_task_group(
    PCGOperatorAttrs const &,
    std::map<TensorSlotName, ParallelTensorDimDegrees> const
        &input_dim_degrees);

StandardOperatorTaskGroup get_standard_operator_task_group(
    ComputationGraphOpAttrs const &,
    std::map<TensorSlotName, ParallelTensorDimDegrees> const
        &input_dim_degrees);

ParallelismOperatorTaskGroup get_parallelism_operator_task_group(
    ParallelOpAttrs const &, ParallelTensorDimDegrees const &input_dim_degrees);

ExpansiveParallelismOperatorTaskGroup
    get_expansive_parallelism_operator_task_group(
        ExpansiveParallelOpAttrs const &,
        ParallelTensorDimDegrees const &input_dim_degrees);

ContractiveParallelismOperatorTaskGroup
    get_contractive_parallelism_operator_task_group(
        ContractiveParallelOpAttrs const &,
        ParallelTensorDimDegrees const &input_dim_degrees);

} // namespace FlexFlow

#endif
