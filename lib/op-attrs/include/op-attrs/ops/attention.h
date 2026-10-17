#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_OPS_ATTENTION_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_OPS_ATTENTION_H

#include "op-attrs/incoming_tensor_role.dtg.h"
#include "op-attrs/initializer_attrs.dtg.h"
#include "op-attrs/ops/attention/multihead_attention_inputs.dtg.h"
#include "op-attrs/ops/attention/multihead_attention_parallel_inputs.dtg.h"
#include "op-attrs/ops/attention_attrs.dtg.h"
#include "op-attrs/parallel_tensor_dim_degrees.dtg.h"
#include "op-attrs/parallel_tensor_shape.dtg.h"
#include "op-attrs/standard_operator_task_group.h"
#include "op-attrs/tensor_shape.dtg.h"
#include "op-attrs/tensor_slot_name.dtg.h"

namespace FlexFlow {

std::map<TensorSlotName, IncomingTensorRole>
    get_attention_incoming_tensor_roles(MultiHeadAttentionAttrs const &);

std::set<TensorSlotName> attention_get_slots(MultiHeadAttentionAttrs const &);

TensorShape attention_get_weights_shape(MultiHeadAttentionAttrs const &,
                                        TensorShape const &input_q,
                                        TensorShape const &input_k,
                                        TensorShape const &input_v);
TensorShape attention_get_input_bias_shape(MultiHeadAttentionAttrs const &,
                                           TensorShape const &input_q,
                                           TensorShape const &input_k,
                                           TensorShape const &input_v);
TensorShape attention_get_output_bias_shape(MultiHeadAttentionAttrs const &,
                                            TensorShape const &input_q,
                                            TensorShape const &input_k,
                                            TensorShape const &input_v);
TensorShape attention_get_output_shape(MultiHeadAttentionAttrs const &,
                                       TensorShape const &input_q,
                                       TensorShape const &input_k,
                                       TensorShape const &input_v);
std::map<TensorSlotName, TensorShape>
    attention_get_weight_shape_map(MultiHeadAttentionAttrs const &,
                                   TensorShape const &input_q,
                                   TensorShape const &input_k,
                                   TensorShape const &input_v);

ParallelTensorDimDegrees attention_get_weights_parallel_dim_degrees(
    MultiHeadAttentionAttrs const &,
    ParallelTensorDimDegrees const &input_q,
    ParallelTensorDimDegrees const &input_k,
    ParallelTensorDimDegrees const &input_v);
ParallelTensorDimDegrees attention_get_input_bias_parallel_dim_degrees(
    MultiHeadAttentionAttrs const &,
    ParallelTensorDimDegrees const &input_q,
    ParallelTensorDimDegrees const &input_k,
    ParallelTensorDimDegrees const &input_v);
ParallelTensorDimDegrees attention_get_output_bias_parallel_dim_degrees(
    MultiHeadAttentionAttrs const &,
    ParallelTensorDimDegrees const &input_q,
    ParallelTensorDimDegrees const &input_k,
    ParallelTensorDimDegrees const &input_v);
ParallelTensorDimDegrees attention_get_output_parallel_dim_degrees(
    MultiHeadAttentionAttrs const &,
    ParallelTensorDimDegrees const &input_q,
    ParallelTensorDimDegrees const &input_k,
    ParallelTensorDimDegrees const &input_v);

std::map<TensorSlotName, ParallelTensorDimDegrees>
    attention_get_weight_parallel_dim_degrees_map(
        MultiHeadAttentionAttrs const &,
        ParallelTensorDimDegrees const &input_q,
        ParallelTensorDimDegrees const &input_k,
        ParallelTensorDimDegrees const &input_v);

StandardOperatorTaskGroup
    attention_get_task_group(MultiHeadAttentionAttrs const &attrs,
                             ParallelTensorDimDegrees const &input_q,
                             ParallelTensorDimDegrees const &input_k,
                             ParallelTensorDimDegrees const &input_v);

std::map<TensorSlotName, InitializerAttrs> attention_get_initializers(
    MultiHeadAttentionAttrs const &,
    TensorShape const &input_q,
    TensorShape const &input_k,
    TensorShape const &input_v,
    std::optional<InitializerAttrs> const &weights_initializer = std::nullopt,
    std::optional<InitializerAttrs> const &input_bias_initializer =
        std::nullopt,
    std::optional<InitializerAttrs> const &output_bias_initializer =
        std::nullopt);

} // namespace FlexFlow

#endif
