#include "op-attrs/ops/reverse.h"
#include "op-attrs/parallel_tensor_dim_degrees.h"
#include "op-attrs/parallel_tensor_dim_idx_t.h"
#include "op-attrs/parallel_tensor_dims.h"
#include "op-attrs/parallel_tensor_shape.h"
#include "op-attrs/parallel_tensor_space_coordinate.h"
#include "op-attrs/task_space_coordinate.h"
#include "op-attrs/tensor_dims.h"
#include "utils/containers/copy_with_ref_transformed.h"
#include "utils/not_implemented.h"

namespace FlexFlow {

TensorShape reverse_get_output_shape(ReverseAttrs const &attrs,
                                     TensorShape const &input_shape) {
  ASSERT(tensor_dims_has_dim(input_shape.dims, attrs.axis));

  return input_shape;
}

ParallelTensorDimDegrees reverse_get_output_parallel_dim_degrees(
    ReverseAttrs const &attrs,
    ParallelTensorDimDegrees const &input_dim_degrees) {
  ASSERT(parallel_tensor_dim_degrees_has_dim(input_dim_degrees,
                                             shard_dim_idx(attrs.axis)));

  return input_dim_degrees;
}

StandardOperatorTaskGroup
    reverse_get_task_group(ReverseAttrs const &attrs,
                           ParallelTensorDimDegrees const &input_degrees) {
  ParallelTensorDimDegrees output_degrees =
      reverse_get_output_parallel_dim_degrees(attrs, input_degrees);

  return StandardOperatorTaskGroup{
      transform(
          get_parallel_tensor_space_coordinates(input_degrees),
          [&](ParallelTensorSpaceCoordinate const &input_coord)
              -> GenericOperatorTaskShardBinding {
            ParallelTensorSpaceCoordinate output_coord =
                copy_with_ref_transformed(
                    input_coord,
                    [&](ParallelTensorSpaceCoordinate &c) -> nonnegative_int & {
                      return ptensor_coord_component_for_ptensor_dim_idx(
                          c, shard_dim_idx(attrs.axis));
                    },
                    [&](nonnegative_int axis_component) -> nonnegative_int {
                      return nonnegative_int{
                          get_degree_for_parallel_tensor_dim_idx(
                              input_degrees, shard_dim_idx(attrs.axis)) -
                          axis_component - 1};
                    });

            ASSERT(parallel_tensor_space_contains_coord(output_degrees,
                                                        output_coord));

            return GenericOperatorTaskShardBinding{
                /*tensor_corods=*/{
                    {
                        TensorSlotName::INPUT,
                        input_coord,
                    },
                    {
                        TensorSlotName::OUTPUT,
                        output_coord,
                    },
                },
                /*task_coord=*/
                task_coord_matching_parallel_tensor_space_coordinate(
                    output_coord, output_degrees),
            };
          }),
  };
}

} // namespace FlexFlow
