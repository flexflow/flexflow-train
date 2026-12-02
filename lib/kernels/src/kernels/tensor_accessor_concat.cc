#include "kernels/tensor_accessor_concat.h"
#include "kernels/local_cpu_allocator.h"
#include "kernels/tensor_accessor_binary_ops.h"
#include "op-attrs/ff_ordered/ff_ordered_from_map.h"
#include "utils/containers/foldl1.h"
#include "utils/containers/generate_map.h"
#include "utils/containers/require_all_same1.h"
#include "utils/containers/sum.h"
#include "utils/containers/transform.h"

namespace FlexFlow {

GenericTensorAccessorW
    tensor_accessor_concat(std::vector<GenericTensorAccessorR> const &inputs,
                           ff_dim_t const &axis,
                           Allocator &allocator) {
  std::set<ff_dim_t> input_dims = require_all_same1(transform(
      inputs, [&](GenericTensorAccessorR const &input) -> std::set<ff_dim_t> {
        return get_ff_dim_t_set(input.shape.dims);
      }));

  auto get_output_dim_size = [&](ff_dim_t dim_idx) -> positive_int {
    std::vector<positive_int> input_dim_sizes = transform(
        inputs, [&](GenericTensorAccessorR const &input) -> positive_int {
          return input.shape.dims.ff_ordered.at(dim_idx);
        });

    if (dim_idx == axis) {
      return sum(input_dim_sizes);
    } else {
      return require_all_same1(input_dim_sizes);
    }
  };

  DataType output_datatype = require_all_same1(
      transform(inputs, [&](GenericTensorAccessorR const &input) -> DataType {
        return input.shape.data_type;
      }));

  TensorShape output_shape = TensorShape{
      /*dims=*/TensorDims{
          ff_ordered_from_map(generate_map(input_dims, get_output_dim_size)),
      },
      /*data_type=*/output_datatype,
  };
  GenericTensorAccessorW output = allocator.allocate_tensor(output_shape);

  tensor_accessor_concat_to(inputs, axis, output);

  return output;
}

void tensor_accessor_concat_to(
    std::vector<GenericTensorAccessorR> const &inputs,
    ff_dim_t const &axis,
    GenericTensorAccessorW const &output) {
  Allocator cpu_allocator = create_local_cpu_memory_allocator();

  GenericTensorAccessorR result = foldl1(
      inputs,
      [&](GenericTensorAccessorR const &accum,
          GenericTensorAccessorR const &elem) -> GenericTensorAccessorR {
        return tensor_accessor_binary_concat(accum, elem, axis, cpu_allocator);
      });

  copy_accessor_data_to_l_from_r_strict(
      /*dst_accessor=*/output,
      /*src_accessor=*/result);
}

} // namespace FlexFlow
