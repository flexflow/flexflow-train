#include "kernels/reverse_kernels.h"
#include "kernels/reverse_kernels_cpu.h"
#include "kernels/reverse_kernels_gpu.h"

namespace FlexFlow {

void reverse_forward_kernel(device_stream_t const &stream,
                            ReverseAttrs const &attrs,
                            GenericTensorAccessorR const &input,
                            GenericTensorAccessorW const &output) {
  if (stream.is_gpu()) {
    reverse_gpu_forward_kernel(stream.require_gpu(), attrs, input, output);
  } else {
    ASSERT(stream.is_cpu());
    reverse_cpu_forward_kernel(attrs, input, output);
  }
}

void reverse_backward_kernel(device_stream_t const &stream,
                             ReverseAttrs const &attrs,
                             GenericTensorAccessorR const &output_grad,
                             GenericTensorAccessorW const &input_grad) {
  if (stream.is_gpu()) {
    reverse_gpu_backward_kernel(
        stream.require_gpu(), attrs, output_grad, input_grad);
  } else {
    ASSERT(stream.is_cpu());
    reverse_cpu_backward_kernel(attrs, output_grad, input_grad);
  }
}

} // namespace FlexFlow
