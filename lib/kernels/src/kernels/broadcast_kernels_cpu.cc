#include "kernels/broadcast_kernels_cpu.h"
#include "kernels/accessor.h"
#include "kernels/local_cpu_allocator.h"
#include "kernels/tensor_accessor_promote_dims.h"
#include "kernels/tensor_accessor_unary_ops.h"
#include "op-attrs/relative_ff_dim_t.h"
#include "op-attrs/tensor_dims.h"
#include "utils/containers/binary_merge_disjoint_sets.h"
#include "utils/containers/filter.h"
#include "utils/containers/is_subseteq_of.h"
#include "utils/containers/range_inclusive.h"
#include "utils/containers/set_minus.h"
#include "utils/containers/set_of.h"
#include "utils/containers/transform.h"
#include "utils/fmt/set.h"

namespace FlexFlow {

void broadcast_cpu_forward_kernel(GenericTensorAccessorR const &input,
                                  GenericTensorAccessorW const &output) {
  tensor_accessor_broadcast_to(input, output.shape.dims, output);
}

void broadcast_cpu_backward_kernel(GenericTensorAccessorR const &output_grad,
                                   GenericTensorAccessorW const &input_grad) {
  Allocator allocator = create_local_cpu_memory_allocator();

  TensorDims output_dims = output_grad.shape.dims;
  TensorDims input_dims = input_grad.shape.dims;

  std::set<relative_ff_dim_t> output_negative_dim_idxs = set_of(transform(
      range_inclusive(
          /*start=*/-1,
          /*end=*/-1 * get_num_dims(output_dims).int_from_num_tensor_dims(),
          /*step=*/-1),
      [&](int x) -> relative_ff_dim_t { return relative_ff_dim_t{x}; }));

  std::set<relative_ff_dim_t> negative_dim_idxs_to_reduce =
      filter(output_negative_dim_idxs, [&](relative_ff_dim_t dim_idx) -> bool {
        positive_int output_dim_size = dim_at_idx(output_dims, dim_idx);
        std::optional<positive_int> input_dim_size =
            try_dim_at_idx(input_dims, dim_idx);

        if (!input_dim_size.has_value()) {
          return true;
        } else if (input_dim_size.value() == 1) {
          return true;
        } else {
          ASSERT(input_dim_size.value() == output_dim_size);
          return false;
        }
      });

  std::set<ff_dim_t> dim_idxs_to_reduce =
      transform(negative_dim_idxs_to_reduce,
                [&](relative_ff_dim_t negative_dim_idx) -> ff_dim_t {
                  return ff_dim_t_from_relative_ff_dim_t(
                      negative_dim_idx, get_num_dims(output_dims));
                });

  GenericTensorAccessorR reduced =
      tensor_accessor_reduce(output_grad, dim_idxs_to_reduce, allocator);

  GenericTensorAccessorR promoted =
      tensor_accessor_promote_dims(reduced, input_dims);

  copy_accessor_data_to_l_from_r_strict(input_grad, promoted);
}

} // namespace FlexFlow
