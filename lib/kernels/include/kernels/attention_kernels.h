#ifndef _FLEXFLOW_OPS_KERNELS_ATTENTION_KERNELS_H
#define _FLEXFLOW_OPS_KERNELS_ATTENTION_KERNELS_H

#include "kernels/allocation.h"
#include "kernels/device.h"
#include "kernels/device_handle_t.dtg.h"
#include "kernels/device_stream_t.dtg.h"
#include "kernels/mha_per_device_state.dtg.h"
#include "op-attrs/ops/attention_attrs.dtg.h"

namespace FlexFlow {

std::optional<MHAPerDeviceState>
    attention_init_kernel(DeviceType device_type,
                          device_handle_t const &per_device_ff_handle,
                          Allocator &allocator,
                          int num_samples,
                          int num_heads,
                          int qSize,
                          int kSize,
                          int vSize,
                          int qProjSize,
                          int kProjSize,
                          int vProjSize,
                          int oProjSize,
                          int qoSeqLength,
                          int kvSeqLength,
                          bool add_bias_kv);

void attention_forward_kernel(
    device_stream_t const &stream,
    std::optional<MHAPerDeviceState> const &device_state,
    MultiHeadAttentionAttrs const &attrs,
    GenericTensorAccessorR const &query,
    GenericTensorAccessorR const &key,
    GenericTensorAccessorR const &value,
    GenericTensorAccessorR const &weights,
    std::optional<GenericTensorAccessorR> const &input_bias,
    std::optional<GenericTensorAccessorR> const &output_bias,
    GenericTensorAccessorW const &output);

void attention_backward_kernel(
    device_stream_t const &stream,
    std::optional<MHAPerDeviceState> const &device_state,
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

void attention_cleanup_kernel(
    DeviceType device_type,
    Allocator &allocator,
    std::optional<MHAPerDeviceState> const &device_state);

} // namespace FlexFlow

#endif
