#include "op-attrs/ops/reduction.h"
#include "op-attrs/contractive_parallelism_operator_task_shard_binding.dtg.h"
#include "op-attrs/operator_task_space.h"
#include "op-attrs/parallel_tensor_dim_degrees.h"
#include "op-attrs/parallel_tensor_dim_idx_t.h"
#include "op-attrs/parallel_tensor_shape.h"
#include "op-attrs/parallel_tensor_space_coordinate.h"
#include "op-attrs/task_space_coordinate.h"
#include "utils/containers/copy_with_ref_transformed.h"
#include "utils/containers/transform.h"
#include "utils/containers/transform_ref.h"
#include "utils/nonnegative_int/nonnegative_range.h"

namespace FlexFlow {

ParallelTensorShape reduction_get_output_parallel_shape(
    ReductionAttrs const &attrs, ParallelTensorShape const &input_shape) {
  ASSERT(get_sum_degree(input_shape) % attrs.reduction_degree == 0,
         fmt::format("Reduction received tensor with sum degree {}, which is "
                     "not divisible by reduction degree {}",
                     get_sum_degree(input_shape),
                     attrs.reduction_degree));

  ParallelTensorShape output_shape = input_shape;

  transform_ref(output_shape.dims.replica_dims.sum_degree.value,
                [&](positive_int x) -> positive_int {
                  return positive_int{x / attrs.reduction_degree};
                });

  return output_shape;
}

ParallelTensorDimDegrees reduction_get_output_parallel_dim_degrees(
    ReductionAttrs const &attrs,
    ParallelTensorDimDegrees const &input_degrees) {

  positive_int input_degree = input_degrees.sum_degree.value;
  ASSERT(input_degree % attrs.reduction_degree == 0,
         input_degree,
         attrs.reduction_degree);

  positive_int output_degree = positive_int{
      input_degree / attrs.reduction_degree,
  };

  ParallelTensorDimDegrees output_degrees = input_degrees;
  output_degrees.sum_degree = SumDegree{output_degree};

  return output_degrees;
}

ContractiveParallelismOperatorTaskGroup
    reduction_get_task_group(ReductionAttrs const &attrs,
                             ParallelTensorDimDegrees const &input_degrees) {
  ParallelTensorDimDegrees output_degrees =
      reduction_get_output_parallel_dim_degrees(attrs, input_degrees);

  return ContractiveParallelismOperatorTaskGroup::from_binding_set(transform(
      get_parallel_tensor_space_coordinates(output_degrees),
      [&](ParallelTensorSpaceCoordinate const &output_coord)
          -> ContractiveParallelismOperatorTaskShardBinding {
        std::vector<ParallelTensorSpaceCoordinate> input_coords = transform(
            nonnegative_range(attrs.reduction_degree),
            [&](nonnegative_int idx) -> ParallelTensorSpaceCoordinate {
              return copy_with_ref_transformed(
                  output_coord,
                  [&](ParallelTensorSpaceCoordinate &c) -> nonnegative_int & {
                    return c.sum_component;
                  },
                  [&](nonnegative_int output_component) -> nonnegative_int {
                    return output_component * attrs.reduction_degree + idx;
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
