#include "op-attrs/ops/embedding.h"
#include "op-attrs/ff_ordered/ff_ordered_slice.h"
#include "op-attrs/ff_ordered/ff_ordered_transform.h"
#include "op-attrs/ops/embedding_attrs.dtg.h"
#include "op-attrs/parallel_tensor_dims.h"
#include "op-attrs/tensor_dims.h"
#include "utils/containers/copy_with_modification.h"
#include "utils/containers/product.h"
#include "utils/fmt/optional.h"
#include "utils/integer_conversions.h"
#include "utils/optional.h"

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
  SumDegree sum_degree = SumDegree{
      input_dim_degrees.shard_degrees.at(relative_ff_dim_t{-1}),
  };

  DiscardCopyDegree discard_copy_degree = DiscardCopyDegree{1_p};
  FFOrdered<positive_int> shard_degrees = input_dim_degrees.shard_degrees;
  shard_degrees.at(relative_ff_dim_t{-1}) =
      input_dim_degrees.discard_copy_degree.value;

  return ParallelTensorDimDegrees{
      /*sum_degree=*/sum_degree,
      /*discard_copy_degree=*/discard_copy_degree,
      /*shard_degrees=*/shard_degrees,
  };
}

ParallelTensorDimDegrees embedding_get_weights_parallel_dim_degrees(
    EmbeddingAttrs const &attrs,
    ParallelTensorDimDegrees const &input_dim_degrees) {
  SumDegree sum_degree = SumDegree{1_p};
  DiscardCopyDegree discard_copy_degree =
      DiscardCopyDegree{product(input_dim_degrees.shard_degrees)};

  positive_int entry_dim_degree = 1_p;
  positive_int out_channel_degree = input_dim_degrees.discard_copy_degree.value;
  FFOrdered<positive_int> shard_degrees = FFOrdered{
      entry_dim_degree,
      out_channel_degree,
  };

  return ParallelTensorDimDegrees{
      /*sum_degree=*/sum_degree,
      /*discard_copy_degree=*/discard_copy_degree,
      /*shard_degrees=*/shard_degrees,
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
