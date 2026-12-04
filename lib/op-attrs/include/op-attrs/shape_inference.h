#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_SHAPE_INFERENCE_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_SHAPE_INFERENCE_H

#include "op-attrs/pcg_operator_attrs.dtg.h"
#include "op-attrs/tensor_shape.dtg.h"
#include "op-attrs/tensor_slot_name.dtg.h"

namespace FlexFlow {

std::map<TensorSlotName, TensorShape> infer_output_shapes(
    PCGOperatorAttrs const &,
    std::map<TensorSlotName, TensorShape> const &incoming_shapes);

std::map<TensorSlotName, ParallelTensorShape> infer_output_parallel_shapes(
    PCGOperatorAttrs const &,
    std::map<TensorSlotName, ParallelTensorShape> const &incoming_shapes);

} // namespace FlexFlow

#endif
