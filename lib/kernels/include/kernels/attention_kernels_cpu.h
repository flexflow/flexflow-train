#ifndef _FLEXFLOW_LIB_KERNELS_INCLUDE_KERNELS_ATTENTION_KERNELS_CPU_H
#define _FLEXFLOW_LIB_KERNELS_INCLUDE_KERNELS_ATTENTION_KERNELS_CPU_H

#include "kernels/accessor.h"
#include "op-attrs/ops/attention_attrs.dtg.h"

namespace FlexFlow {

void attention_cpu_forward_kernel(
    MultiHeadAttentionAttrs const &attrs,
    GenericTensorAccessorR const &query,
    GenericTensorAccessorR const &key,
    GenericTensorAccessorR const &value,
    GenericTensorAccessorR const &weights,
    std::optional<GenericTensorAccessorR> const &input_bias,
    std::optional<GenericTensorAccessorR> const &output_bias,
    GenericTensorAccessorW const &output);

void attention_cpu_backward_kernel(
    MultiHeadAttentionAttrs const &attrs,
    GenericTensorAccessorR const &query,
    GenericTensorAccessorW const &query_grad,
    GenericTensorAccessorR const &key,
    GenericTensorAccessorW const &key_grad,
    GenericTensorAccessorR const &value,
    GenericTensorAccessorW const &value_grad,
    GenericTensorAccessorR const &weights,
    GenericTensorAccessorW const &weights_grad,
    std::optional<GenericTensorAccessorR> const &input_bias,
    std::optional<GenericTensorAccessorW> const &input_bias_grad,
    std::optional<GenericTensorAccessorR> const &output_bias,
    std::optional<GenericTensorAccessorW> const &output_bias_grad,
    GenericTensorAccessorR const &output,
    GenericTensorAccessorR const &output_grad);

} // namespace FlexFlow

#endif
