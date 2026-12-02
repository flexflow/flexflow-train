#ifndef _FLEXFLOW_LIB_KERNELS_INCLUDE_KERNELS_TENSOR_ACCESSOR_CONCAT_H
#define _FLEXFLOW_LIB_KERNELS_INCLUDE_KERNELS_TENSOR_ACCESSOR_CONCAT_H

#include "kernels/accessor.h"
#include "kernels/allocation.h"
#include "op-attrs/ff_dim_t.dtg.h"

namespace FlexFlow {

GenericTensorAccessorW
    tensor_accessor_concat(std::vector<GenericTensorAccessorR> const &inputs,
                           ff_dim_t const &axis,
                           Allocator &allocator);

void tensor_accessor_concat_to(
    std::vector<GenericTensorAccessorR> const &inputs,
    ff_dim_t const &axis,
    GenericTensorAccessorW const &output);

} // namespace FlexFlow

#endif
