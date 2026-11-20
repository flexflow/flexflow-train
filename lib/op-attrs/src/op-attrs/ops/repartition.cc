#include "op-attrs/ops/repartition.h"
#include "op-attrs/parallel_tensor_dim_degrees.h"
#include "op-attrs/parallel_tensor_dim_idx_t.h"
#include "op-attrs/parallel_tensor_space_coordinate.h"
#include "op-attrs/task_space_coordinate.h"
#include "utils/containers/copy_with_ref_transformed.h"
#include "utils/containers/set_union.h"
#include "utils/containers/transform.h"
#include "utils/nonnegative_int/nonnegative_range.h"
#include <libassert/assert.hpp>

namespace FlexFlow {

ParallelTensorShape repartition_get_output_parallel_shape(
    RepartitionAttrs const &attrs, ParallelTensorShape const &input_shape) {
  ASSERT(input_shape.dims.shard_dims.idx_is_valid(attrs.repartition_dim),
         attrs,
         input_shape);

  ParallelTensorShape output_shape = input_shape;
  output_shape.dims.shard_dims
      .at(relative_ff_dim_t_from_ff_dim_t(attrs.repartition_dim))
      .degree *= attrs.repartition_degree;
  return output_shape;
}

ParallelTensorDimDegrees repartition_get_output_parallel_dim_degrees(
    RepartitionAttrs const &attrs,
    ParallelTensorDimDegrees const &input_degrees) {

  ParallelTensorDimDegrees output_degrees = input_degrees;
  output_degrees.shard_degrees.at(relative_ff_dim_t_from_ff_dim_t(
      attrs.repartition_dim)) *= attrs.repartition_degree;
  return output_degrees;
}

ExpansiveParallelismOperatorTaskGroup
    repartition_get_task_group(RepartitionAttrs const &attrs,
                               ParallelTensorDimDegrees const &input_degrees) {
  ParallelTensorDimDegrees output_degrees =
      repartition_get_output_parallel_dim_degrees(attrs, input_degrees);

  return ExpansiveParallelismOperatorTaskGroup::from_binding_set(transform(
      get_parallel_tensor_space_coordinates(input_degrees),
      [&](ParallelTensorSpaceCoordinate const &input_coord)
          -> ExpansiveParallelismOperatorTaskShardBinding {
        std::vector<ParallelTensorSpaceCoordinate> output_coords = transform(
            nonnegative_range(attrs.repartition_degree),
            [&](nonnegative_int idx) -> ParallelTensorSpaceCoordinate {
              return copy_with_ref_transformed(
                  input_coord,
                  [&](ParallelTensorSpaceCoordinate &c) -> nonnegative_int & {
                    return c.shard_components.at(attrs.repartition_dim);
                  },
                  [&](nonnegative_int output_component) -> nonnegative_int {
                    return output_component * attrs.repartition_degree + idx;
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
