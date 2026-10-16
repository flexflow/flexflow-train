#include "task-spec/ops/impl/embedding.h"
#include "kernels/embedding_kernels.h"
#include "task-spec/profiling.h"

namespace FlexFlow {

using namespace FlexFlow;

static std::optional<milliseconds_t>
    forward_task_impl(TaskArgumentAccessor const &acc) {
  GenericTensorAccessorR input =
      acc.get_tensor<Permissions::RO>(TensorSlotName::INPUT);
  GenericTensorAccessorR weight =
      acc.get_tensor<Permissions::RO>(TensorSlotName::WEIGHT);
  GenericTensorAccessorW output =
      acc.get_tensor<Permissions::WO>(TensorSlotName::OUTPUT);

  std::optional<ProfilingSettings> profiling = acc.get_profiling_settings();
  EmbeddingAttrs attrs = acc.get_op_attrs().require_embedding();
  DeviceType kernel_device_type = acc.get_kernel_device_type();

  return profile(embedding_forward_kernel,
                 profiling,
                 kernel_device_type,
                 "[Embedding] forward_time = {:.2lf}ms\n",
                 input,
                 output,
                 weight,
                 attrs.aggr);
}

static std::optional<milliseconds_t>
    backward_task_impl(TaskArgumentAccessor const &acc) {
  GenericTensorAccessorR input =
      acc.get_tensor<Permissions::RO>(TensorSlotName::INPUT);
  GenericTensorAccessorR output_grad =
      acc.get_tensor_grad<Permissions::RO>(TensorSlotName::OUTPUT);
  GenericTensorAccessorW weight_grad =
      acc.get_tensor_grad<Permissions::RW>(TensorSlotName::WEIGHT);

  std::optional<ProfilingSettings> profiling = acc.get_profiling_settings();
  EmbeddingAttrs attrs = acc.get_op_attrs().require_embedding();
  DeviceType kernel_device_type = acc.get_kernel_device_type();

  return profile(embedding_backward_kernel,
                 profiling,
                 kernel_device_type,
                 "[Embedding] backward_time = {:.2lf}ms\n",
                 output_grad,
                 input,
                 weight_grad,
                 attrs.aggr);
}

TaskImplFunction get_embedding_fwd_task_impl() {
  return TaskImplFunction{FwdBwdOpTaskImplFunction{forward_task_impl}};
}

TaskImplFunction get_embedding_bwd_task_impl() {
  return TaskImplFunction{FwdBwdOpTaskImplFunction{backward_task_impl}};
}

} // namespace FlexFlow
