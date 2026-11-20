#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_OPS_REPLICATE_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_OPS_REPLICATE_H

#include "op-attrs/expansive_parallelism_operator_task_group.h"
#include "op-attrs/ops/replicate_attrs.dtg.h"
#include "op-attrs/parallel_tensor_dim_degrees.dtg.h"
#include "op-attrs/parallel_tensor_shape.dtg.h"

namespace FlexFlow {

ParallelTensorShape
    replicate_get_output_parallel_shape(ReplicateAttrs const &attrs,
                                        ParallelTensorShape const &input_shape);

ParallelTensorDimDegrees replicate_get_output_parallel_dim_degrees(
    ReplicateAttrs const &, ParallelTensorDimDegrees const &input_degrees);

ExpansiveParallelismOperatorTaskGroup
    replicate_get_task_group(ReplicateAttrs const &attrs,
                             ParallelTensorDimDegrees const &input_degrees);

} // namespace FlexFlow

#endif
