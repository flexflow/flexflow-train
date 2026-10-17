#include "kernels/tensor_accessor_reshape.h"

namespace FlexFlow {

void tensor_accessor_reshape_to(GenericTensorAccessorR const &input,
                                TensorDims const &output_dims,
                                GenericTensorAccessorW const &output) {
  ASSERT(get_num_elements(output_dims) == get_num_elements(input.shape.dims));

  ASSERT(output.shape.dims == output_dims);

  copy_accessor_data_to_l_from_r(output, input);
}

GenericTensorAccessorW
    tensor_accessor_reshape(GenericTensorAccessorR const &input,
                            TensorDims const &output_dims,
                            Allocator &output_allocator) {
  ASSERT(get_num_elements(output_dims) == get_num_elements(input.shape.dims));

  TensorShape output_shape = TensorShape{
      output_dims,
      input.shape.data_type,
  };

  GenericTensorAccessorW output =
      output_allocator.allocate_tensor(output_shape);

  copy_accessor_data_to_l_from_r(output, input);

  return output;
}

} // namespace FlexFlow
