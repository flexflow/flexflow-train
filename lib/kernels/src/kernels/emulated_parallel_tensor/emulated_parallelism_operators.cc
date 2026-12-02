#include "kernels/emulated_parallel_tensor/emulated_parallelism_operators.h"
#include "kernels/emulated_parallel_tensor/parallel_tensor_reduction.h"
#include "kernels/tensor_accessor_binary_ops.h"
#include "kernels/tensor_accessor_concat.h"
#include "kernels/tensor_accessor_split.h"
#include "op-attrs/parallel_tensor_dim_idx_t.h"
#include "op-attrs/parallel_tensor_shape.h"
#include "op-attrs/parallel_tensor_space_coordinate.h"
#include "utils/containers/flatmap.h"
#include "utils/containers/foldl1.h"
#include "utils/containers/generate_map.h"
#include "utils/containers/generate_map2.h"
#include "utils/containers/map_from_keys_and_values.h"
#include "utils/containers/repeat_element.h"
#include "utils/containers/transform_ref.h"
#include "utils/nonnegative_int/nonnegative_range.h"

namespace FlexFlow {

EmulatedParallelTensor
    perform_emulated_repartition(RepartitionAttrs const &attrs,
                                 GenericTensorAccessorR const &input_piece,
                                 Allocator &allocator) {
  positive_int input_shard_dim_size =
      input_piece.shape.dims.ff_ordered.at(attrs.repartition_dim);
  ASSERT(input_shard_dim_size % attrs.repartition_degree == 0);
  positive_int output_shard_dim_size =
      positive_int{input_shard_dim_size / attrs.repartition_degree};

  std::vector<GenericTensorAccessorR> output_pieces = transform(
      tensor_accessor_split(input_piece,
                            attrs.repartition_dim,
                            /*sizes=*/
                            repeat_element(
                                /*num_times=*/attrs.repartition_degree
                                    .nonnegative_int_from_int_ge_two(),
                                /*element=*/output_shard_dim_size),
                            allocator),
      read_only_accessor_from_write_accessor);

  return EmulatedParallelTensor::from_piece_map(generate_map2(
      nonnegative_range(
          attrs.repartition_degree.nonnegative_int_from_int_ge_two()),
      /*generate_key=*/
      [&](nonnegative_int idx) -> ParallelTensorSpaceCoordinate {
        num_tensor_dims_t input_num_dims = get_num_dims(input_piece.shape.dims);

        num_ptensor_shard_dims_t input_num_shard_dims =
            num_ptensor_shard_dims_from_num_tensor_dims(input_num_dims);

        std::set<parallel_tensor_dim_idx_t> input_dim_idxs =
            dim_idxs_for_num_shard_dims(input_num_shard_dims);

        return parallel_tensor_space_coord_from_map(generate_map(
            input_dim_idxs,
            [&](parallel_tensor_dim_idx_t const &d) -> nonnegative_int {
              if (d == shard_dim_idx(attrs.repartition_dim)) {
                return idx;
              } else {
                return 0_n;
              }
            }));
      },
      /*generate_value=*/
      [&](nonnegative_int idx) -> GenericTensorAccessorR {
        return output_pieces.at(idx.unwrap_nonnegative());
      }));
}

GenericTensorAccessorR
    perform_emulated_combine(CombineAttrs const &attrs,
                             EmulatedParallelTensor const &input,
                             Allocator &allocator) {
  std::set<parallel_tensor_dim_idx_t> input_dim_idxs =
      get_parallel_tensor_dim_indices(input.get_shape());

  auto pt_coord_for_input_idx =
      [&](nonnegative_int input_idx) -> ParallelTensorSpaceCoordinate {
    return parallel_tensor_space_coord_from_map(generate_map(
        input_dim_idxs,
        [&](parallel_tensor_dim_idx_t const &d) -> nonnegative_int {
          if (d == shard_dim_idx(attrs.combine_dim)) {
            return input_idx;
          } else {
            return 0_n;
          }
        }));
  };

  std::vector<ParallelTensorSpaceCoordinate> input_piece_coords = transform(
      nonnegative_range(attrs.combine_degree.nonnegative_int_from_int_ge_two()),
      pt_coord_for_input_idx);

  ASSERT(input.get_coord_set() == set_of(input_piece_coords));

  std::vector<GenericTensorAccessorR> input_pieces = transform(
      input_piece_coords,
      [&](ParallelTensorSpaceCoordinate const &c) -> GenericTensorAccessorR {
        return input.at(c);
      });

  return tensor_accessor_concat(input_pieces, attrs.combine_dim, allocator);
}

EmulatedParallelTensor
    perform_emulated_replicate(ReplicateAttrs const &attrs,
                               GenericTensorAccessorR const &input,
                               Allocator &allocator) {
  return EmulatedParallelTensor::from_piece_map(generate_map2(
      nonnegative_range(
          attrs.replicate_degree.nonnegative_int_from_int_ge_two()),
      /*generate_key=*/
      [&](nonnegative_int idx) -> ParallelTensorSpaceCoordinate {
        num_tensor_dims_t input_num_dims = get_num_dims(input.shape.dims);

        num_ptensor_shard_dims_t input_num_shard_dims =
            num_ptensor_shard_dims_from_num_tensor_dims(input_num_dims);

        std::set<parallel_tensor_dim_idx_t> input_dim_idxs =
            dim_idxs_for_num_shard_dims(input_num_shard_dims);

        return parallel_tensor_space_coord_from_map(generate_map(
            input_dim_idxs,
            [&](parallel_tensor_dim_idx_t const &d) -> nonnegative_int {
              if (d == discard_copy_dim_idx()) {
                return idx;
              } else {
                return 0_n;
              }
            }));
      },
      /*generate_value=*/
      [&](nonnegative_int idx) -> GenericTensorAccessorR { return input; }));
}

GenericTensorAccessorR
    perform_emulated_reduction(ReductionAttrs const &attrs,
                               EmulatedParallelTensor const &input,
                               Allocator &allocator) {
  std::set<parallel_tensor_dim_idx_t> input_dim_idxs =
      get_parallel_tensor_dim_indices(input.get_shape());

  auto pt_coord_for_input_idx =
      [&](nonnegative_int input_idx) -> ParallelTensorSpaceCoordinate {
    return parallel_tensor_space_coord_from_map(generate_map(
        input_dim_idxs,
        [&](parallel_tensor_dim_idx_t const &d) -> nonnegative_int {
          if (d == sum_dim_idx()) {
            return input_idx;
          } else {
            return 0_n;
          }
        }));
  };

  std::vector<ParallelTensorSpaceCoordinate> input_piece_coords =
      transform(nonnegative_range(
                    attrs.reduction_degree.nonnegative_int_from_int_ge_two()),
                pt_coord_for_input_idx);

  ASSERT(input.get_coord_set() == set_of(input_piece_coords));

  std::vector<GenericTensorAccessorR> input_pieces = transform(
      input_piece_coords,
      [&](ParallelTensorSpaceCoordinate const &c) -> GenericTensorAccessorR {
        return input.at(c);
      });

  return foldl1(
      input_pieces,
      [&](GenericTensorAccessorR const &lhs,
          GenericTensorAccessorR const &rhs) -> GenericTensorAccessorR {
        return read_only_accessor_from_write_accessor(
            tensor_accessor_elementwise_add(lhs, rhs, allocator));
      });
}

} // namespace FlexFlow
