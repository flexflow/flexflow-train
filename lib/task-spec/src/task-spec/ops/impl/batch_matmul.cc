#include "task-spec/ops/impl/batch_matmul.h"
#include "kernels/batch_matmul_kernels.h"
#include "task-spec/profiling.h"

namespace FlexFlow {

static std::optional<milliseconds_t>
    forward_task_impl(TaskArgumentAccessor const &acc) {

  std::optional<ProfilingSettings> profiling = acc.get_profiling_settings();
  DeviceType kernel_device_type = acc.get_kernel_device_type();
  GenericTensorAccessorR lhs_input =
      acc.get_tensor<Permissions::RO>(TensorSlotName::LHS_INPUT);
  GenericTensorAccessorR rhs_input =
      acc.get_tensor<Permissions::RO>(TensorSlotName::RHS_INPUT);
  GenericTensorAccessorW output =
      acc.get_tensor<Permissions::WO>(TensorSlotName::OUTPUT);

  return profile(batch_matmul_forward_kernel,
                 profiling,
                 kernel_device_type,
                 "[BatchMatmul] forward_time = {:.2lf}ms\n",
                 lhs_input,
                 rhs_input,
                 output);
}

static std::optional<milliseconds_t>
    backward_task_impl(TaskArgumentAccessor const &acc) {
  std::optional<ProfilingSettings> profiling = acc.get_profiling_settings();
  DeviceType kernel_device_type = acc.get_kernel_device_type();

  GenericTensorAccessorR lhs_input =
      acc.get_tensor<Permissions::RO>(TensorSlotName::LHS_INPUT);
  GenericTensorAccessorW lhs_input_grad =
      acc.get_tensor_grad<Permissions::RW>(TensorSlotName::LHS_INPUT);

  GenericTensorAccessorR rhs_input =
      acc.get_tensor<Permissions::RO>(TensorSlotName::RHS_INPUT);
  GenericTensorAccessorW rhs_input_grad =
      acc.get_tensor_grad<Permissions::RW>(TensorSlotName::RHS_INPUT);

  GenericTensorAccessorR output =
      acc.get_tensor<Permissions::RO>(TensorSlotName::OUTPUT);
  GenericTensorAccessorR output_grad =
      acc.get_tensor_grad<Permissions::RO>(TensorSlotName::OUTPUT);

  return profile(batch_matmul_backward_kernel,
                 profiling,
                 kernel_device_type,
                 "[BatchMatmul] backward_time = {:.2lf}ms\n",
                 output,
                 output_grad,
                 lhs_input,
                 lhs_input_grad,
                 rhs_input,
                 rhs_input_grad);
}

TaskImplFunction get_batch_matmul_fwd_task_impl() {
  return TaskImplFunction{FwdBwdOpTaskImplFunction{forward_task_impl}};
}

TaskImplFunction get_batch_matmul_bwd_task_impl() {
  return TaskImplFunction{FwdBwdOpTaskImplFunction{backward_task_impl}};
}

} // namespace FlexFlow
