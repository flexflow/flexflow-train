#include "op-attrs/ops/cast.h"
#include "op-attrs/datatype.h"
#include "op-attrs/parallel_tensor_dim_degrees.h"
#include "op-attrs/parallel_tensor_dims.h"
#include "op-attrs/parallel_tensor_shape.h"
#include "op-attrs/task_space_coordinate.h"
#include "utils/containers/transform.h"

namespace FlexFlow {

TensorShape cast_get_output_shape(CastAttrs const &attrs,
                                  TensorShape const &input) {

  TensorShape output = input;
  output.data_type = attrs.dtype;
  return output;
}

ParallelTensorDimDegrees cast_get_output_parallel_dim_degrees(
    CastAttrs const &attrs, ParallelTensorDimDegrees const &input_dim_degrees) {

  return input_dim_degrees;
}

StandardOperatorTaskGroup
    cast_get_task_group(CastAttrs const &attrs,
                        ParallelTensorDimDegrees const &input_degrees) {
  ParallelTensorDimDegrees output_degrees =
      cast_get_output_parallel_dim_degrees(attrs, input_degrees);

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
