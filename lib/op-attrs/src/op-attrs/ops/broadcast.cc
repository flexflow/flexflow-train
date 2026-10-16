#include "op-attrs/ops/broadcast.h"
#include "op-attrs/ff_ordered/ff_ordered_concat.h"
#include "op-attrs/ff_ordered/ff_ordered_get_idxs.h"
#include "op-attrs/ff_ordered/ff_ordered_of.h"
#include "op-attrs/ff_ordered/ff_ordered_zip_with_strict.h"
#include "op-attrs/num_tensor_dims_t.h"
#include "op-attrs/parallel_tensor_dim_degrees.h"
#include "op-attrs/parallel_tensor_dim_idx_t.h"
#include "op-attrs/parallel_tensor_space_coordinate.h"
#include "op-attrs/task_space_coordinate.h"
#include "op-attrs/tensor_dims.h"
#include "utils/containers/repeat_element.h"
#include "utils/containers/transform.h"
#include "utils/not_implemented.h"
#include "utils/orthotope/bounded_component.h"
#include "utils/orthotope/orthotope_bounded_coord.h"

namespace FlexFlow {

TensorShape broadcast_get_output_shape(BroadcastAttrs const &attrs,
                                       TensorShape const &input_shape) {

  num_tensor_dims_t num_output_dims = num_tensor_dims_t{
      num_elements(attrs.dimension_scaling_factors),
  };

  return TensorShape{
      TensorDims{
          ff_ordered_zip_with_strict(
              lift_to_num_dims(input_shape.dims, num_output_dims).ff_ordered,
              attrs.dimension_scaling_factors,
              [](positive_int input_dim_size,
                 positive_int scaling_factor) -> positive_int {
                ASSERT(input_dim_size == 1 || scaling_factor == 1);
                return input_dim_size * scaling_factor;
              }),
      },
      input_shape.data_type,
  };
}

ParallelTensorDimDegrees broadcast_get_output_parallel_dim_degrees(
    BroadcastAttrs const &attrs,
    ParallelTensorDimDegrees const &input_degrees) {

  nonnegative_int input_num_shard_dims =
      get_ptensor_dim_degrees_num_shard_dims(input_degrees).value;

  nonnegative_int output_num_shard_dims =
      num_elements(attrs.dimension_scaling_factors);

  nonnegative_int num_leading_dims = nonnegative_int{
      output_num_shard_dims - input_num_shard_dims,
  };

  return ParallelTensorDimDegrees{
      /*sum_degree=*/input_degrees.sum_degree,
      /*discard_copy_degree=*/input_degrees.discard_copy_degree,
      /*shard_degrees=*/
      ff_ordered_concat(ff_ordered_of(repeat_element(num_leading_dims, 1_p)),
                        input_degrees.shard_degrees),
  };
}

StandardOperatorTaskGroup
    broadcast_get_task_group(BroadcastAttrs const &attrs,
                             ParallelTensorDimDegrees const &input_degrees) {
  ParallelTensorDimDegrees output_degrees =
      broadcast_get_output_parallel_dim_degrees(attrs, input_degrees);

  nonnegative_int input_num_shard_dims =
      get_ptensor_dim_degrees_num_shard_dims(input_degrees).value;

  nonnegative_int output_num_shard_dims =
      num_elements(attrs.dimension_scaling_factors);

  nonnegative_int num_leading_dims = nonnegative_int{
      output_num_shard_dims - input_num_shard_dims,
  };

  return StandardOperatorTaskGroup{
      transform(
          get_parallel_tensor_space_coordinates(input_degrees),
          [&](ParallelTensorSpaceCoordinate const &input_coord)
              -> GenericOperatorTaskShardBinding {
            BoundedComponent sum_component = bounded_component_for_ptensor_dim(
                input_degrees, input_coord, sum_dim_idx());

            BoundedComponent discard_copy_component =
                bounded_component_for_ptensor_dim(
                    input_degrees, input_coord, discard_copy_dim_idx());

            std::set<parallel_tensor_dim_idx_t> input_shard_dim_idxs =
                transform(ff_ordered_get_idxs(input_degrees.shard_degrees),
                          [&](ff_dim_t d) -> parallel_tensor_dim_idx_t {
                            return shard_dim_idx(d);
                          });

            OrthotopeBoundedCoord input_shard_components =
                orthotope_bounded_coord_for_ptensor_dims(
                    input_degrees, input_coord, input_shard_dim_idxs);

            OrthotopeBoundedCoord output_leading_shard_components =
                make_orthotope_bounded_coord_from_components(repeat_element(
                    num_leading_dims, trivial_bounded_component()));

            OrthotopeBoundedCoord output_shard_components =
                orthotope_bounded_coord_product(output_leading_shard_components,
                                                input_shard_components);

            ParallelTensorSpaceCoordinate output_coord =
                parallel_tensor_space_coordinate_from_bounded_orthotope_components(
                    /*sum_component=*/sum_component,
                    /*discard_copy_component=*/discard_copy_component,
                    /*shard_components=*/output_shard_components);

            ParallelTensorDimDegrees output_bounds =
                parallel_tensor_dim_degrees_from_bounded_orthotope_components(
                    /*sum_component=*/sum_component,
                    /*discard_copy_component=*/discard_copy_component,
                    /*shard_components=*/output_shard_components);

            ASSERT(output_bounds == output_degrees);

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
