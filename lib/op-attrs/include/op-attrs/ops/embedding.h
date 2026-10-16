#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_OPS_EMBEDDING_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_OPS_EMBEDDING_H

#include "op-attrs/initializer_attrs.dtg.h"
#include "op-attrs/ops/embedding_attrs.dtg.h"
#include "op-attrs/parallel_tensor_dim_degrees.dtg.h"
#include "op-attrs/parallel_tensor_shape.dtg.h"
#include "op-attrs/standard_operator_task_group.h"
#include "op-attrs/tensor_shape.dtg.h"
#include "op-attrs/tensor_slot_name.dtg.h"

namespace FlexFlow {

TensorShape embedding_get_output_shape(EmbeddingAttrs const &,
                                       TensorShape const &input_shape,
                                       TensorShape const &weight_shape);

ParallelTensorDimDegrees
    embedding_get_output_parallel_dim_degrees(EmbeddingAttrs const &,
                                              ParallelTensorDimDegrees const &);

ParallelTensorDimDegrees embedding_get_weights_parallel_dim_degrees(
    EmbeddingAttrs const &, ParallelTensorDimDegrees const &);

StandardOperatorTaskGroup
    embedding_get_task_group(EmbeddingAttrs const &attrs,
                             ParallelTensorDimDegrees const &input_degrees);

/**
 * @brief Chosen to match pytorch
 *
 * see
 * https://github.com/pytorch/pytorch/blob/1eba9b3aa3c43f86f4a2c807ac8e12c4a7767340/torch/nn/modules/sparse.py#L180-L182
 */
InitializerAttrs embedding_get_weight_initializer(
    EmbeddingAttrs const &,
    std::optional<InitializerAttrs> const &initializer_attrs = std::nullopt);

} // namespace FlexFlow

#endif
