/* Copyright 2023 CMU, Facebook, LANL, MIT, NVIDIA, and Stanford (alphabetical)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "task-spec/ops/impl/attention.h"
#include "kernels/attention_kernels.h"
#include "kernels/device_handle_t.dtg.h"
#include "op-attrs/ops/attention.h"
#include "op-attrs/ops/attention/multihead_attention_inputs.h"
#include "op-attrs/ops/attention/multihead_attention_parallel_inputs.h"
#include "task-spec/profiling.h"
#include "utils/exception.h"

namespace FlexFlow {

static DeviceSpecificPerDeviceOpState
    init_task_impl(TaskArgumentAccessor const &acc) {
  MultiHeadAttentionAttrs attrs =
      acc.get_op_attrs().require_multi_head_attention();
  Allocator allocator = acc.get_allocator();

  DeviceType kernel_device_type = acc.get_kernel_device_type();

  positive_int qProjSize = attrs.kdim;
  positive_int kProjSize = attrs.kdim;
  positive_int vProjSize = attrs.vdim;
  positive_int oProjSize = attrs.embed_dim;

  device_handle_t handle = acc.get_ff_handle();

  TensorShape query_tensor_shape = acc.get_tensor_shape(TensorSlotName::QUERY);
  TensorShape key_tensor_shape = acc.get_tensor_shape(TensorSlotName::KEY);
  TensorShape value_tensor_shape = acc.get_tensor_shape(TensorSlotName::VALUE);

  MultiHeadAttentionInputs parsed = parse_attention_input_shape(
      query_tensor_shape, key_tensor_shape, value_tensor_shape);
  TensorShape weight_tensor_shape = attention_get_weights_shape(
      attrs, query_tensor_shape, key_tensor_shape, value_tensor_shape);

  positive_int kvSeqLength = parsed.sequence_length;
  positive_int qSize = parsed.query_size;
  positive_int kSize = parsed.key_size;
  positive_int vSize = parsed.value_size;

  positive_int qoSeqLength = parsed.sequence_length;
  positive_int num_samples = parsed.batch_size;
  positive_int num_heads = attrs.num_heads;

  std::optional<MHAPerDeviceState> per_device_state = attention_init_kernel(
      /*device_type=*/kernel_device_type,
      /*per_device_ff_handle=*/handle,
      /*allocator=*/allocator,
      /*num_samples=*/num_samples.int_from_positive_int(),
      /*num_heads=*/num_heads.int_from_positive_int(),
      /*qSize=*/qSize.int_from_positive_int(),
      /*kSize=*/kSize.int_from_positive_int(),
      /*vSize=*/vSize.int_from_positive_int(),
      /*qProjSize=*/qProjSize.int_from_positive_int(),
      /*kProjSize=*/kProjSize.int_from_positive_int(),
      /*vProjSize=*/vProjSize.int_from_positive_int(),
      /*oProjSize=*/oProjSize.int_from_positive_int(),
      /*qoSeqLength=*/qoSeqLength.int_from_positive_int(),
      /*kvSeqLength=*/kvSeqLength.int_from_positive_int(),
      /*add_bias_kv=*/attrs.add_bias_kv);

  return DeviceSpecificPerDeviceOpState{
      acc.make_device_specific(per_device_state),
  };
}

static std::optional<milliseconds_t>
    forward_task_impl(TaskArgumentAccessor const &acc) {
  MultiHeadAttentionAttrs attrs =
      acc.get_op_attrs().require_multi_head_attention();

  GenericTensorAccessorR query =
      acc.get_tensor<Permissions::RO>(TensorSlotName::QUERY);
  GenericTensorAccessorR key =
      acc.get_tensor<Permissions::RO>(TensorSlotName::KEY);
  GenericTensorAccessorR value =
      acc.get_tensor<Permissions::RO>(TensorSlotName::VALUE);
  GenericTensorAccessorR weight =
      acc.get_tensor<Permissions::RO>(TensorSlotName::WEIGHT);

  std::optional<GenericTensorAccessorR> input_bias = std::nullopt;
  std::optional<GenericTensorAccessorR> output_bias = std::nullopt;
  if (attrs.bias) {
    input_bias = acc.get_tensor<Permissions::RO>(TensorSlotName::INPUT_BIAS);
    output_bias = acc.get_tensor<Permissions::RO>(TensorSlotName::OUTPUT_BIAS);
  }

  GenericTensorAccessorW output =
      acc.get_tensor<Permissions::RW>(TensorSlotName::OUTPUT);

  std::optional<ProfilingSettings> profiling = acc.get_profiling_settings();
  DeviceType kernel_device_type = acc.get_kernel_device_type();
  std::optional<MHAPerDeviceState> per_device_state =
      acc.get_per_device_op_state().require_mha();

  return profile(attention_forward_kernel,
                 profiling,
                 kernel_device_type,
                 "[MultiHeadAttention] forward_time = {:.2lf}ms\n",
                 per_device_state,
                 attrs,
                 query,
                 key,
                 value,
                 weight,
                 input_bias,
                 output_bias,
                 output);
}

static std::optional<milliseconds_t>
    backward_task_impl(TaskArgumentAccessor const &acc) {
  MultiHeadAttentionAttrs attrs =
      acc.get_op_attrs().require_multi_head_attention();

  GenericTensorAccessorR query =
      acc.get_tensor<Permissions::RO>(TensorSlotName::QUERY);
  GenericTensorAccessorR key =
      acc.get_tensor<Permissions::RO>(TensorSlotName::KEY);
  GenericTensorAccessorR value =
      acc.get_tensor<Permissions::RO>(TensorSlotName::VALUE);
  GenericTensorAccessorR weights =
      acc.get_tensor<Permissions::RO>(TensorSlotName::WEIGHT);
  GenericTensorAccessorR output =
      acc.get_tensor<Permissions::RO>(TensorSlotName::OUTPUT);

  GenericTensorAccessorW query_grad =
      acc.get_tensor_grad<Permissions::RW>(TensorSlotName::QUERY);
  GenericTensorAccessorW key_grad =
      acc.get_tensor_grad<Permissions::RW>(TensorSlotName::KEY);
  GenericTensorAccessorW value_grad =
      acc.get_tensor_grad<Permissions::RW>(TensorSlotName::VALUE);
  GenericTensorAccessorW weights_grad =
      acc.get_tensor_grad<Permissions::RW>(TensorSlotName::WEIGHT);
  GenericTensorAccessorR output_grad =
      acc.get_tensor_grad<Permissions::RO>(TensorSlotName::OUTPUT);

  std::optional<GenericTensorAccessorR> input_bias = std::nullopt;
  std::optional<GenericTensorAccessorW> input_bias_grad = std::nullopt;
  std::optional<GenericTensorAccessorR> output_bias = std::nullopt;
  std::optional<GenericTensorAccessorW> output_bias_grad = std::nullopt;
  if (attrs.bias) {
    input_bias = acc.get_tensor<Permissions::RO>(TensorSlotName::INPUT_BIAS);
    input_bias_grad =
        acc.get_tensor_grad<Permissions::RW>(TensorSlotName::INPUT_BIAS);
    output_bias = acc.get_tensor<Permissions::RO>(TensorSlotName::OUTPUT_BIAS);
    output_bias_grad =
        acc.get_tensor_grad<Permissions::RW>(TensorSlotName::OUTPUT_BIAS);
  }

  std::optional<ProfilingSettings> profiling = acc.get_profiling_settings();
  DeviceType kernel_device_type = acc.get_kernel_device_type();
  std::optional<MHAPerDeviceState> per_device_state =
      acc.get_per_device_op_state().require_mha();

  return profile(attention_backward_kernel,
                 profiling,
                 kernel_device_type,
                 "[MultiHeadAttention] backward_time = {:.2lf}ms\n",
                 per_device_state,
                 attrs,
                 query,
                 query_grad,
                 key,
                 key_grad,
                 value,
                 value_grad,
                 weights,
                 weights_grad,
                 input_bias,
                 input_bias_grad,
                 output_bias,
                 output_bias_grad,
                 output,
                 output_grad);
}

TaskImplFunction get_attention_init_task_impl() {
  return TaskImplFunction{InitOpTaskImplFunction{init_task_impl}};
}

TaskImplFunction get_attention_fwd_task_impl() {
  return TaskImplFunction{FwdBwdOpTaskImplFunction{forward_task_impl}};
}

TaskImplFunction get_attention_bwd_task_impl() {
  return TaskImplFunction{FwdBwdOpTaskImplFunction{backward_task_impl}};
}

} // namespace FlexFlow
