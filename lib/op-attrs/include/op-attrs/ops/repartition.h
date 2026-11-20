#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_OPS_REPARTITION_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_OPS_REPARTITION_H

#include "op-attrs/expansive_parallelism_operator_task_group.h"
#include "op-attrs/ops/repartition_attrs.dtg.h"
#include "op-attrs/parallel_tensor_dim_degrees.dtg.h"
#include "op-attrs/parallel_tensor_shape.dtg.h"

namespace FlexFlow {

ParallelTensorShape repartition_get_output_parallel_shape(
    RepartitionAttrs const &, ParallelTensorShape const &input_shape);

ParallelTensorDimDegrees repartition_get_output_parallel_dim_degrees(
    RepartitionAttrs const &, ParallelTensorDimDegrees const &input_degrees);

ExpansiveParallelismOperatorTaskGroup
    repartition_get_task_group(RepartitionAttrs const &attrs,
                               ParallelTensorDimDegrees const &input_degrees);

} // namespace FlexFlow

#endif
