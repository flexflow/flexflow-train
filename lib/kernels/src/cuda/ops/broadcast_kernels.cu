#include "kernels/broadcast_kernels_gpu.h"
#include "utils/not_implemented.h"

namespace FlexFlow {

void broadcast_gpu_forward_kernel(ffStream_t stream,
                                  GenericTensorAccessorR const &input,
                                  GenericTensorAccessorW const &output) {
  NOT_IMPLEMENTED();
}

void broadcast_gpu_backward_kernel(ffStream_t stream,
                                   GenericTensorAccessorR const &output_grad,
                                   GenericTensorAccessorW const &input_grad) {
  NOT_IMPLEMENTED();
}

} // namespace FlexFlow
