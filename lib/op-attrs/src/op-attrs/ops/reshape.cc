#include "op-attrs/ops/reshape.h"
#include "op-attrs/bounded_parallel_tensor_space_coordinate.h"
#include "op-attrs/ff_ordered/ff_ordered_transform.h"
#include "op-attrs/parallel_tensor_dim_degrees.h"
#include "op-attrs/parallel_tensor_dim_idx_t.h"
#include "op-attrs/parallel_tensor_dims.h"
#include "op-attrs/parallel_tensor_shape.h"
#include "op-attrs/task_space_coordinate.h"
#include "op-attrs/tensor_dims.h"
#include "utils/containers/product.h"
#include "utils/containers/zip_with_strict.h"

namespace FlexFlow {

TensorShape reshape_get_output_shape(ReshapeAttrs const &attrs,
                                     TensorShape const &input_shape) {

  TensorDims leading_dims =
      tensor_dims_remove_trailing_dims(input_shape.dims, attrs.core_input_dims);

  TensorDims output_dims =
      concat_tensor_dims(leading_dims, attrs.core_output_dims);

  return TensorShape{
      /*dims=*/output_dims,
      /*data_type=*/input_shape.data_type,
  };
}

ParallelTensorDimDegrees reshape_get_output_parallel_dim_degrees(
    ReshapeAttrs const &attrs,
    ParallelTensorDimDegrees const &input_dim_degrees) {

  FFOrdered<positive_int> input_trailing_dim_degrees =
      ff_ordered_transform(attrs.core_input_dims.ff_ordered,
                           [&](positive_int) -> positive_int { return 1_p; });

  ParallelTensorDimDegrees leading_dim_degrees =
      parallel_tensor_dim_degrees_remove_trailing_dims(
          input_dim_degrees, input_trailing_dim_degrees);

  FFOrdered<positive_int> output_trailing_dim_degrees =
      ff_ordered_transform(attrs.core_output_dims.ff_ordered,
                           [&](positive_int) -> positive_int { return 1_p; });

  return parallel_tensor_dim_degrees_append_trailing_dims(
      leading_dim_degrees, output_trailing_dim_degrees);
}

ParallelTensorShape
    reshape_get_output_parallel_shape(ReshapeAttrs const &attrs,
                                      ParallelTensorShape const &input_shape) {
  TensorShape unpar =
      reshape_get_output_shape(attrs, get_reduced_shape(input_shape));
  ParallelTensorDimDegrees degrees = reshape_get_output_parallel_dim_degrees(
      attrs, get_parallel_degrees(input_shape));

  return lift_shape_to_parallel_with_degrees(unpar, degrees);
}

StandardOperatorTaskGroup
    reshape_get_task_group(ReshapeAttrs const &attrs,
                           ParallelTensorDimDegrees const &input_degrees) {
  ParallelTensorDimDegrees output_degrees =
      reshape_get_output_parallel_dim_degrees(attrs, input_degrees);

  return StandardOperatorTaskGroup{
      transform(
          get_parallel_tensor_space_coordinates(input_degrees),
          [&](ParallelTensorSpaceCoordinate const &input_coord)
              -> GenericOperatorTaskShardBinding {
            BoundedParallelTensorSpaceCoordinate bounded_input_coord =
                BoundedParallelTensorSpaceCoordinate{
                    /*coord=*/input_coord,
                    /*bound=*/input_degrees,
                };

            FFOrdered<BoundedComponent> input_trailing_dim_components =
                ff_ordered_transform(attrs.core_input_dims.ff_ordered,
                                     [&](positive_int) -> BoundedComponent {
                                       return trivial_bounded_component();
                                     });

            BoundedParallelTensorSpaceCoordinate leading_dims =
                bounded_parallel_tensor_space_coordinate_remove_trailing_dims(
                    bounded_input_coord, input_trailing_dim_components);

            FFOrdered<BoundedComponent> output_trailing_dim_components =
                ff_ordered_transform(attrs.core_output_dims.ff_ordered,
                                     [&](positive_int) -> BoundedComponent {
                                       return trivial_bounded_component();
                                     });

            BoundedParallelTensorSpaceCoordinate bounded_output_coord =
                bounded_parallel_tensor_space_coordinate_append_trailing_dims(
                    leading_dims, output_trailing_dim_components);

            ASSERT(output_degrees == bounded_output_coord.get_bound());

            ParallelTensorSpaceCoordinate output_coord =
                bounded_output_coord.get_coord();

            return GenericOperatorTaskShardBinding{
                /*tensor_coords=*/{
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
