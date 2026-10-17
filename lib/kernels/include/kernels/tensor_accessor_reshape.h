#ifndef _FLEXFLOW_LIB_KERNELS_INCLUDE_KERNELS_TENSOR_ACCESSOR_RESHAPE_H
#define _FLEXFLOW_LIB_KERNELS_INCLUDE_KERNELS_TENSOR_ACCESSOR_RESHAPE_H

#include "kernels/accessor.h"
#include "kernels/allocation.h"

namespace FlexFlow {

void tensor_accessor_reshape_to(GenericTensorAccessorR const &,
                                TensorDims const &,
                                GenericTensorAccessorW const &);

GenericTensorAccessorW tensor_accessor_reshape(GenericTensorAccessorR const &,
                                               TensorDims const &,
                                               Allocator &);

} // namespace FlexFlow

#endif
