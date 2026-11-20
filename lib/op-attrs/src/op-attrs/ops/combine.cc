#include "op-attrs/ops/combine.h"
#include "op-attrs/ff_dim_t.h"
#include "op-attrs/parallel_tensor_dim_degrees.h"
#include "op-attrs/parallel_tensor_dim_idx_t.h"
#include "op-attrs/parallel_tensor_shape.h"
#include "op-attrs/parallel_tensor_space_coordinate.h"
#include "op-attrs/task_space_coordinate.h"
#include "utils/containers/copy_with_ref_transformed.h"
#include "utils/containers/set_union.h"
#include "utils/containers/transform.h"
#include "utils/nonnegative_int/nonnegative_range.h"
#include <libassert/assert.hpp>

namespace FlexFlow {

ParallelTensorShape
    combine_get_output_parallel_shape(CombineAttrs const &attrs,
                                      ParallelTensorShape const &input) {
  ShardParallelDim input_dim = shard_dim_at_idx(
      input, relative_ff_dim_t_from_ff_dim_t(attrs.combine_dim));

  ASSERT(input_dim.degree % attrs.combine_degree == 0,
         fmt::format("Combine received tensor containing parallel dim {} with "
                     "degree {}, which is not divisible by combine degree {}",
                     attrs.combine_dim,
                     input_dim.degree,
                     attrs.combine_degree),
         input);

  ParallelTensorShape output = input;
  relative_ff_dim_t combine_dim =
      relative_ff_dim_t_from_ff_dim_t(attrs.combine_dim);
  shard_dim_at_idx(output, combine_dim).degree = positive_int{
      shard_dim_at_idx(output, combine_dim).degree / attrs.combine_degree};

  return output;
}

ParallelTensorDimDegrees combine_get_output_parallel_dim_degrees(
    CombineAttrs const &attrs, ParallelTensorDimDegrees const &input_degrees) {
  positive_int input_degree = input_degrees.shard_degrees.at(attrs.combine_dim);
  ASSERT(input_degree % attrs.combine_degree == 0);

  positive_int output_degree = positive_int{
      input_degree / attrs.combine_degree,
  };

  ParallelTensorDimDegrees output_degrees = input_degrees;
  output_degrees.shard_degrees.at(
      relative_ff_dim_t_from_ff_dim_t(attrs.combine_dim)) = output_degree;

  return output_degrees;
}

ContractiveParallelismOperatorTaskGroup
    combine_get_task_group(CombineAttrs const &attrs,
                           ParallelTensorDimDegrees const &input_degrees) {
  ParallelTensorDimDegrees output_degrees =
      combine_get_output_parallel_dim_degrees(attrs, input_degrees);

  return ContractiveParallelismOperatorTaskGroup::from_binding_set(transform(
      get_parallel_tensor_space_coordinates(output_degrees),
      [&](ParallelTensorSpaceCoordinate const &output_coord)
          -> ContractiveParallelismOperatorTaskShardBinding {
        std::vector<ParallelTensorSpaceCoordinate> input_coords = transform(
            nonnegative_range(attrs.combine_degree),
            [&](nonnegative_int idx) -> ParallelTensorSpaceCoordinate {
              return copy_with_ref_transformed(
                  output_coord,
                  [&](ParallelTensorSpaceCoordinate &c) -> nonnegative_int & {
                    return ptensor_coord_component_for_ptensor_dim_idx(
                        c, shard_dim_idx(attrs.combine_dim));
                  },
                  [&](nonnegative_int output_component) -> nonnegative_int {
                    return output_component * attrs.combine_degree + idx;
                  });
            });

        TaskSpaceCoordinate task_coord =
            task_coord_matching_parallel_tensor_space_coordinate(
                output_coord, output_degrees);

        return ContractiveParallelismOperatorTaskShardBinding{
            /*input_coords=*/input_coords,
            /*output_coord=*/output_coord,
            /*task_coord=*/task_coord,
        };
      }));
}

} // namespace FlexFlow
