#include "op-attrs/ops/dropout.h"
#include "op-attrs/parallel_tensor_dim_degrees.h"
#include "op-attrs/parallel_tensor_shape.h"
#include "op-attrs/standard_operator_task_group.h"
#include "op-attrs/task_space_coordinate.h"
#include "utils/containers/transform.h"

namespace FlexFlow {

TensorShape dropout_get_output_shape(DropoutAttrs const &,
                                     TensorShape const &input_shape) {
  return input_shape;
}

ParallelTensorDimDegrees dropout_get_output_parallel_dim_degrees(
    DropoutAttrs const &, ParallelTensorDimDegrees const &input_degrees) {
  ASSERT(input_degrees.sum_degree.value == 1,
         fmt::format("Expected sum degree 1, but receieved sum degree {}",
                     input_degrees.sum_degree.value));

  ASSERT(
      input_degrees.discard_copy_degree.value == 1,
      fmt::format(
          "Expected discard copy degree 1, but received discard copy degree {}",
          input_degrees.discard_copy_degree.value));

  return input_degrees;
}

StandardOperatorTaskGroup
    dropout_get_task_group(DropoutAttrs const &attrs,
                           ParallelTensorDimDegrees const &input_degrees) {
  ParallelTensorDimDegrees output_degrees =
      dropout_get_output_parallel_dim_degrees(attrs, input_degrees);

  return StandardOperatorTaskGroup{
      transform(get_parallel_tensor_space_coordinates(input_degrees),
                [&](ParallelTensorSpaceCoordinate const &input_coord)
                    -> GenericOperatorTaskShardBinding {
                  ParallelTensorSpaceCoordinate output_coord = input_coord;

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
