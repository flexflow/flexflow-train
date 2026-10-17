#include "kernels/attention_kernels.h"
#include "kernels/attention_kernels_cpu.h"
#include "kernels/attention_kernels_gpu.h"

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
                          bool add_bias_kv) {
  if (device_type == DeviceType::GPU) {
    return attention_gpu_init_kernel(
        /*per_device_ff_handle=*/per_device_ff_handle.require_for_gpu(),
        /*allocator=*/allocator,
        /*num_samples=*/num_samples,
        /*num_heads=*/num_heads,
        /*qSize=*/qSize,
        /*kSize=*/kSize,
        /*vSize=*/vSize,
        /*qProjSize=*/qProjSize,
        /*kProjSize=*/kProjSize,
        /*vProjSize=*/vProjSize,
        /*oProjSize=*/oProjSize,
        /*qoSeqLength=*/qoSeqLength,
        /*kvSeqLength=*/kvSeqLength,
        /*add_bias_kv=*/add_bias_kv);
  } else {
    ASSERT(per_device_ff_handle.is_for_cpu());
    ASSERT(device_type == DeviceType::CPU);
    return std::nullopt;
  }
}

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
    GenericTensorAccessorW const &output) {
  if (stream.is_gpu()) {
    attention_gpu_forward_kernel(
        /*stream=*/stream.require_gpu(),
        /*device_state=*/device_state.value(),
        /*query_ptr=*/query.get_float_ptr(),
        /*key_ptr=*/key.get_float_ptr(),
        /*value_ptr=*/value.get_float_ptr(),
        /*weight_ptr=*/weights.get_float_ptr(),
        /*output_ptr=*/output.get_float_ptr());
  } else {
    ASSERT(stream.is_cpu());
    ASSERT(!device_state.has_value());
    attention_cpu_forward_kernel(
        /*attrs=*/attrs,
        /*query=*/query,
        /*key=*/key,
        /*value=*/value,
        /*weights=*/weights,
        /*input_bias=*/input_bias,
        /*output_bias=*/output_bias,
        /*output=*/output);
  }
}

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
    GenericTensorAccessorR const &output_grad) {
  if (stream.is_gpu()) {
    attention_gpu_backward_kernel(
        /*stream=*/stream.require_gpu(),
        /*device_state=*/device_state.value(),
        /*query_ptr=*/query.get_float_ptr(),
        /*query_grad_ptr=*/query_grad.get_float_ptr(),
        /*key_ptr=*/key.get_float_ptr(),
        /*key_grad_ptr=*/key_grad.get_float_ptr(),
        /*value_ptr=*/value.get_float_ptr(),
        /*value_grad_ptr=*/value_grad.get_float_ptr(),
        /*weight_ptr=*/weights.get_float_ptr(),
        /*weight_grad_ptr=*/weights_grad.get_float_ptr(),
        /*output_grad_ptr=*/output_grad.get_float_ptr());
  } else {
    ASSERT(stream.is_cpu());
    ASSERT(device_state == std::nullopt);
    attention_cpu_backward_kernel(
        /*attrs=*/attrs,
        /*query=*/query,
        /*query_grad=*/query_grad,
        /*key=*/key,
        /*key_grad=*/key_grad,
        /*value=*/value,
        /*value_grad=*/value_grad,
        /*weights=*/weights,
        /*weights_grad=*/weights_grad,
        /*input_bias=*/input_bias,
        /*input_bias_grad=*/input_bias_grad,
        /*output_bias=*/output_bias,
        /*output_bias_grad=*/output_bias_grad,
        /*output=*/output,
        /*output_grad=*/output_grad);
  }
}

void attention_cleanup_kernel(
    DeviceType device_type,
    Allocator &allocator,
    std::optional<MHAPerDeviceState> const &device_state) {
  if (device_type == DeviceType::GPU) {
    attention_gpu_cleanup_kernel(allocator, device_state.value());
  } else {
    ASSERT(device_type == DeviceType::CPU);
    ASSERT(device_state == std::nullopt);
  }
}

} // namespace FlexFlow
