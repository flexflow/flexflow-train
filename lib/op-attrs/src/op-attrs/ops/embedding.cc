#include "op-attrs/ops/embedding.h"
#include "op-attrs/ff_ordered/ff_ordered_initial.h"
#include "op-attrs/ff_ordered/ff_ordered_last.h"
#include "op-attrs/ff_ordered/ff_ordered_slice.h"
#include "op-attrs/ff_ordered/ff_ordered_snoc.h"
#include "op-attrs/ff_ordered/ff_ordered_transform.h"
#include "op-attrs/ops/embedding_attrs.dtg.h"
#include "op-attrs/parallel_tensor_dim_degrees.h"
#include "op-attrs/parallel_tensor_dim_idx_t.h"
#include "op-attrs/parallel_tensor_dims.h"
#include "op-attrs/parallel_tensor_shape.h"
#include "op-attrs/parallel_tensor_space_coordinate.h"
#include "op-attrs/task_space_coordinate.h"
#include "op-attrs/tensor_dims.h"
#include "utils/containers/copy_with_modification.h"
#include "utils/containers/product.h"
#include "utils/fmt/optional.h"
#include "utils/integer_conversions.h"
#include "utils/optional.h"
#include "utils/orthotope/bounded_component.h"
#include "utils/orthotope/orthotope_bounded_coord.h"

namespace FlexFlow {

static void basic_check(EmbeddingAttrs const &attrs, TensorShape const &input) {
  ASSERT(input.data_type == DataType::INT32 ||
             input.data_type == DataType::INT64,
         fmt::format("Embedding expected input tensor to have integer "
                     "datatype, but received tensor of datatype {}",
                     input.data_type));
}

TensorShape embedding_get_output_shape(EmbeddingAttrs const &attrs,
                                       TensorShape const &input,
                                       TensorShape const &weight) {

  basic_check(attrs, input);

  TensorDims output_dims = [&]() {
    if (attrs.aggr.has_value()) {
      return copy_with_modification(input.dims, [&](TensorDims &dims) {
        dim_at_idx(dims, relative_ff_dim_t{-1}) =
            assert_unwrap(tensor_dims_last(weight.dims));
      });
    } else {
      return concat_tensor_dims(
          input.dims,
          TensorDims{
              FFOrdered<positive_int>{
                  assert_unwrap(tensor_dims_last(weight.dims)),
              },
          });
    }
  }();

  return TensorShape{
      output_dims,
      weight.data_type,
  };
}

ParallelTensorDimDegrees embedding_get_output_parallel_dim_degrees(
    EmbeddingAttrs const &attrs,
    ParallelTensorDimDegrees const &input_dim_degrees) {

  ParallelTensorDimDegrees result = [&]() -> ParallelTensorDimDegrees {
    if (attrs.aggr == std::nullopt) {
      return ParallelTensorDimDegrees{
          /*sum_degree=*/SumDegree{1_p},
          /*discard_copy_degree=*/DiscardCopyDegree{1_p},
          /*shard_degrees=*/
          ff_ordered_snoc(input_dim_degrees.shard_degrees,
                          input_dim_degrees.discard_copy_degree.value),
      };
    } else if (attrs.aggr == AggregateOp::SUM) {
      return ParallelTensorDimDegrees{
          /*sum_degree=*/SumDegree{
              assert_unwrap(ff_ordered_last(input_dim_degrees.shard_degrees)),
          },
          /*discard_copy_degree=*/DiscardCopyDegree{1_p},
          /*shard_degrees=*/
          ff_ordered_snoc(assert_unwrap(ff_ordered_initial(
                              input_dim_degrees.shard_degrees)),
                          input_dim_degrees.discard_copy_degree.value),
      };
    } else if (attrs.aggr == AggregateOp::AVG) {
      return ParallelTensorDimDegrees{
          /*sum_degree=*/SumDegree{1_p},
          /*discard_copy_degree=*/DiscardCopyDegree{1_p},
          /*shard_degrees=*/
          ff_ordered_snoc(assert_unwrap(ff_ordered_initial(
                              input_dim_degrees.shard_degrees)),
                          input_dim_degrees.discard_copy_degree.value),
      };
    } else {
      PANIC(fmt::format("Unknown AggregateOp {}", assert_unwrap(attrs.aggr)));
    }
  }();

  ASSERT(get_total_degree_of_ptensor_dim_degrees(input_dim_degrees) ==
         get_total_degree_of_ptensor_dim_degrees(result));

  return result;
}

ParallelTensorDimDegrees embedding_get_weights_parallel_dim_degrees(
    EmbeddingAttrs const &attrs,
    ParallelTensorDimDegrees const &input_dim_degrees) {

  ParallelTensorDimDegrees result = [&]() -> ParallelTensorDimDegrees {
    if (attrs.aggr == std::nullopt) {
      return ParallelTensorDimDegrees{
          /*sum_degree=*/SumDegree{1_p},
          /*discard_copy_degree=*/
          DiscardCopyDegree{
              product(input_dim_degrees.shard_degrees),
          },
          /*shard_degrees=*/
          FFOrdered<positive_int>{
              1_p,
              input_dim_degrees.discard_copy_degree.value,
          },
      };
    } else if (attrs.aggr == AggregateOp::SUM) {
      return ParallelTensorDimDegrees{
          /*sum_degree=*/SumDegree{1_p},
          /*discard_copy_degree=*/
          DiscardCopyDegree{
              product(input_dim_degrees.shard_degrees),
          },
          /*shard_degrees=*/
          FFOrdered<positive_int>{
              1_p,
              input_dim_degrees.discard_copy_degree.value,
          },
      };
    } else if (attrs.aggr == AggregateOp::AVG) {
      return ParallelTensorDimDegrees{
          /*sum_degree=*/SumDegree{1_p},
          /*discard_copy_degree=*/
          DiscardCopyDegree{
              product(assert_unwrap(
                  ff_ordered_initial(input_dim_degrees.shard_degrees))),
          },
          /*shard_degrees=*/
          FFOrdered<positive_int>{
              1_p,
              input_dim_degrees.discard_copy_degree.value,
          },
      };
    } else {
      PANIC(fmt::format("Unknown AggregateOp {}", assert_unwrap(attrs.aggr)));
    }
  }();

  ASSERT(get_total_degree_of_ptensor_dim_degrees(input_dim_degrees) ==
         get_total_degree_of_ptensor_dim_degrees(result));

  return result;
}

StandardOperatorTaskGroup
    embedding_get_task_group(EmbeddingAttrs const &attrs,
                             ParallelTensorDimDegrees const &input_degrees) {

  ParallelTensorDimDegrees output_degrees =
      embedding_get_output_parallel_dim_degrees(attrs, input_degrees);

  ParallelTensorDimDegrees weight_degrees =
      embedding_get_weights_parallel_dim_degrees(attrs, input_degrees);

  num_ptensor_shard_dims_t input_num_shard_dims =
      get_ptensor_dim_degrees_num_shard_dims(input_degrees);

  ASSERT(input_degrees.sum_degree == SumDegree{1_p});

  return StandardOperatorTaskGroup{
      transform(
          get_parallel_tensor_space_coordinates(input_degrees),
          [&](ParallelTensorSpaceCoordinate const &input_coord)
              -> GenericOperatorTaskShardBinding {
            parallel_tensor_dim_idx_t sum_dim = sum_dim_idx();
            parallel_tensor_dim_idx_t discard_copy_dim = discard_copy_dim_idx();

            std::set<parallel_tensor_dim_idx_t> leading_dims =
                shard_dim_idxs_for_exclusive_interval(
                    0, -1, input_num_shard_dims);

            parallel_tensor_dim_idx_t input_channel_dim =
                shard_dim_idx_for_relative(-1, input_num_shard_dims);

            OrthotopeBoundedCoord data_parallelism_coord =
                orthotope_bounded_coord_for_ptensor_dims(
                    input_degrees, input_coord, leading_dims);

            BoundedComponent input_channel_parallelism_coord =
                bounded_component_for_ptensor_dim(
                    input_degrees, input_coord, input_channel_dim);

            BoundedComponent output_channel_parallelism_coord =
                bounded_component_for_ptensor_dim(
                    input_degrees, input_coord, discard_copy_dim);

            auto [output_coord, weight_coord] =
                [&]() -> std::pair<ParallelTensorSpaceCoordinate,
                                   ParallelTensorSpaceCoordinate> {
              if (attrs.aggr == std::nullopt) {
                ParallelTensorSpaceCoordinate output_coord =
                    parallel_tensor_space_coordinate_from_bounded_orthotope_components(
                        /*sum_degree=*/trivial_bounded_component(),
                        /*discard_copy_degree=*/trivial_bounded_component(),
                        /*shard_coords=*/
                        orthotope_bounded_coord_product(
                            data_parallelism_coord,
                            lift_bounded_component(
                                input_channel_parallelism_coord),
                            lift_bounded_component(
                                output_channel_parallelism_coord)));

                ParallelTensorSpaceCoordinate weight_coord =
                    parallel_tensor_space_coordinate_from_bounded_orthotope_components(
                        /*sum_degree=*/trivial_bounded_component(),
                        /*discard_copy_degree=*/
                        assert_unwrap(flatten_orthotope_bounded_coord(
                            orthotope_bounded_coord_product(
                                lift_bounded_component(
                                    input_channel_parallelism_coord),
                                data_parallelism_coord))),
                        /*shard_coords=*/
                        make_2d_orthotope_bounded_coord(
                            trivial_bounded_component(),
                            output_channel_parallelism_coord));

                return std::pair{output_coord, weight_coord};
              } else if (attrs.aggr == AggregateOp::SUM) {
                ParallelTensorSpaceCoordinate output_coord =
                    parallel_tensor_space_coordinate_from_bounded_orthotope_components(
                        /*sum_degree=*/input_channel_parallelism_coord,
                        /*discard_copy_degree=*/trivial_bounded_component(),
                        /*shard_coords=*/
                        orthotope_bounded_coord_product(
                            data_parallelism_coord,
                            lift_bounded_component(
                                output_channel_parallelism_coord)));

                ParallelTensorSpaceCoordinate weight_coord =
                    parallel_tensor_space_coordinate_from_bounded_orthotope_components(
                        /*sum_degree=*/trivial_bounded_component(),
                        /*discard_copy_degree=*/
                        assert_unwrap(flatten_orthotope_bounded_coord(
                            orthotope_bounded_coord_product(
                                lift_bounded_component(
                                    input_channel_parallelism_coord),
                                data_parallelism_coord))),
                        /*shard_coords=*/
                        make_2d_orthotope_bounded_coord(
                            trivial_bounded_component(),
                            output_channel_parallelism_coord));
                return std::pair{output_coord, weight_coord};
              } else if (attrs.aggr == AggregateOp::AVG) {
                ParallelTensorSpaceCoordinate output_coord =
                    parallel_tensor_space_coordinate_from_bounded_orthotope_components(
                        /*sum_degree=*/trivial_bounded_component(),
                        /*discard_copy_degree=*/trivial_bounded_component(),
                        /*shard_coords=*/
                        orthotope_bounded_coord_product(
                            data_parallelism_coord,
                            lift_bounded_component(
                                output_channel_parallelism_coord)));

                ParallelTensorSpaceCoordinate weight_coord =
                    parallel_tensor_space_coordinate_from_bounded_orthotope_components(
                        /*sum_degree=*/trivial_bounded_component(),
                        /*discard_copy_degree=*/
                        assert_unwrap(flatten_orthotope_bounded_coord(
                            data_parallelism_coord)),
                        /*shard_coords=*/
                        make_2d_orthotope_bounded_coord(
                            trivial_bounded_component(),
                            output_channel_parallelism_coord));
                return std::pair{output_coord, weight_coord};
              } else {
                PANIC(fmt::format("Unknown AggregateOp {}",
                                  assert_unwrap(attrs.aggr)));
              }
            }();

            ASSERT(parallel_tensor_space_contains_coord(output_degrees,
                                                        output_coord));
            ASSERT(parallel_tensor_space_contains_coord(weight_degrees,
                                                        weight_coord));

            return GenericOperatorTaskShardBinding{
                /*tensor_coords=*/{
                    {
                        TensorSlotName::INPUT,
                        input_coord,
                    },
                    {
                        TensorSlotName::WEIGHT,
                        weight_coord,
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

InitializerAttrs embedding_get_weight_initializer(
    EmbeddingAttrs const &,
    std::optional<InitializerAttrs> const &maybe_initializer_attrs) {
  InitializerAttrs default_initializer_attrs = InitializerAttrs{
      NormInitializerAttrs{
          /*seed=*/0,
          /*mean=*/0.0,
          /*stddev=*/1.0,
      },
  };

  return maybe_initializer_attrs.value_or(default_initializer_attrs);
}

} // namespace FlexFlow
