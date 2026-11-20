#include "op-attrs/ops/replicate.h"
#include "op-attrs/parallel_tensor_dim_degrees.h"
#include "op-attrs/parallel_tensor_dim_idx_t.h"
#include "op-attrs/task_space_coordinate.h"
#include "utils/containers/copy_with_ref_transformed.h"
#include "utils/containers/set_union.h"
#include "utils/containers/transform.h"
#include "utils/nonnegative_int/nonnegative_range.h"

namespace FlexFlow {

ParallelTensorShape replicate_get_output_parallel_shape(
    ReplicateAttrs const &attrs, ParallelTensorShape const &input_shape) {
  ParallelTensorShape output_shape = input_shape;
  output_shape.dims.replica_dims.discard_copy_degree.value *=
      attrs.replicate_degree;
  return output_shape;
}

ParallelTensorDimDegrees replicate_get_output_parallel_dim_degrees(
    ReplicateAttrs const &attrs,
    ParallelTensorDimDegrees const &input_degrees) {
  ParallelTensorDimDegrees output_degrees = input_degrees;
  output_degrees.discard_copy_degree.value *= attrs.replicate_degree;
  return output_degrees;
}

ExpansiveParallelismOperatorTaskGroup
    replicate_get_task_group(ReplicateAttrs const &attrs,
                             ParallelTensorDimDegrees const &input_degrees) {
  ParallelTensorDimDegrees output_degrees =
      replicate_get_output_parallel_dim_degrees(attrs, input_degrees);

  return ExpansiveParallelismOperatorTaskGroup::from_binding_set(transform(
      get_parallel_tensor_space_coordinates(input_degrees),
      [&](ParallelTensorSpaceCoordinate const &input_coord)
          -> ExpansiveParallelismOperatorTaskShardBinding {
        std::vector<ParallelTensorSpaceCoordinate> output_coords = transform(
            nonnegative_range(attrs.replicate_degree),
            [&](nonnegative_int idx) -> ParallelTensorSpaceCoordinate {
              return copy_with_ref_transformed(
                  input_coord,
                  [&](ParallelTensorSpaceCoordinate &c) -> nonnegative_int & {
                    return c.discard_copy_component;
                  },
                  [&](nonnegative_int output_component) -> nonnegative_int {
                    return output_component * attrs.replicate_degree + idx;
                  });
            });

        std::vector<TaskSpaceCoordinate> task_coords = transform(
            output_coords,
            [&](ParallelTensorSpaceCoordinate const &output_coord)
                -> TaskSpaceCoordinate {
              return task_coord_matching_parallel_tensor_space_coordinate(
                  output_coord, output_degrees);
            });

        return ExpansiveParallelismOperatorTaskShardBinding{
            /*input_coord=*/input_coord,
            /*output_coords=*/output_coords,
            /*task_coords=*/task_coords,
        };
      }));
}

} // namespace FlexFlow
