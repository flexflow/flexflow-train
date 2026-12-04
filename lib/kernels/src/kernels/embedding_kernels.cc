#include "kernels/embedding_kernels.h"
#include "kernels/embedding_kernels_cpu.h"
#include "kernels/embedding_kernels_gpu.h"

namespace FlexFlow {

void embedding_forward_kernel(device_stream_t const &stream,
                              GenericTensorAccessorR const &input,
                              GenericTensorAccessorW const &output,
                              GenericTensorAccessorR const &weight,
                              std::optional<AggregateOp> aggr) {
  if (stream.is_gpu()) {
    embedding_gpu_forward_kernel(
        /*stream=*/stream.require_gpu(),
        /*input=*/input,
        /*output=*/output,
        /*weight=*/weight,
        /*aggr=*/aggr);
  } else {
    ASSERT(stream.is_cpu());
    embedding_cpu_forward_kernel(
        /*input=*/input,
        /*output=*/output,
        /*weight=*/weight,
        /*aggr=*/aggr);
  }
}

void embedding_backward_kernel(device_stream_t const &stream,
                               GenericTensorAccessorR const &output_grad,
                               GenericTensorAccessorR const &input,
                               GenericTensorAccessorW const &weight_grad,
                               std::optional<AggregateOp> aggr) {
  if (stream.is_gpu()) {
    embedding_gpu_backward_kernel(
        /*stream=*/stream.require_gpu(),
        /*output_grad=*/output_grad,
        /*input=*/input,
        /*weight_grad=*/weight_grad,
        /*aggr=*/aggr);
  } else {
    ASSERT(stream.is_cpu());
    embedding_cpu_backward_kernel(
        /*output_grad=*/output_grad,
        /*input=*/input,
        /*weight_grad=*/weight_grad,
        /*aggr=*/aggr);
  }
}

} // namespace FlexFlow
