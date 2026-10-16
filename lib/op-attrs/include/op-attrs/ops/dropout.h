#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_OPS_DROPOUT_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_OPS_DROPOUT_H

#include "op-attrs/ops/dropout_attrs.dtg.h"
#include "op-attrs/parallel_tensor_dim_degrees.dtg.h"
#include "op-attrs/standard_operator_task_group.h"
#include "op-attrs/tensor_shape.dtg.h"

namespace FlexFlow {

TensorShape dropout_get_output_shape(DropoutAttrs const &, TensorShape const &);

ParallelTensorDimDegrees
    dropout_get_output_parallel_dim_degrees(DropoutAttrs const &,
                                            ParallelTensorDimDegrees const &);

StandardOperatorTaskGroup
    dropout_get_task_group(DropoutAttrs const &attrs,
                           ParallelTensorDimDegrees const &input_degrees);

} // namespace FlexFlow

#endif
