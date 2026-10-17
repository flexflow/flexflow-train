#include "kernels/attention_kernels_cpu.h"
#include "kernels/accessor.h"
#include "kernels/allocation.h"
#include "kernels/format_accessor_contents.h"
#include "kernels/local_cpu_allocator.h"
#include "kernels/tensor_accessor_binary_ops.h"
#include "kernels/tensor_accessor_promote_dims.h"
#include "kernels/tensor_accessor_reshape.h"
#include "kernels/tensor_accessor_split.h"
#include "kernels/tensor_accessor_unary_ops.h"
#include "op-attrs/tensor_dims.h"
#include "utils/not_implemented.h"
#include "utils/optional.h"

namespace FlexFlow {

static GenericTensorAccessorW attention_input_projection(
    GenericTensorAccessorR const &input,
    GenericTensorAccessorR const &projection,
    std::optional<GenericTensorAccessorR> const &bias,
    Allocator &allocator) {
  ASSERT(bias.has_value());

  ASSERT(get_num_dims(input.shape.dims) == 3);
  ASSERT(get_num_dims(projection.shape.dims) == 3);

  positive_int batch_size = dim_at_idx(input.shape.dims, ff_dim_t{0_n});

  positive_int num_heads = dim_at_idx(projection.shape.dims, ff_dim_t{0_n});

  positive_int seq_len_size = dim_at_idx(input.shape.dims, ff_dim_t{1_n});
  positive_int inner_dim_size =
      require_same(dim_at_idx(input.shape.dims, ff_dim_t{2_n}),
                   dim_at_idx(projection.shape.dims, ff_dim_t{1_n}));

  positive_int output_dim_size =
      dim_at_idx(projection.shape.dims, ff_dim_t{2_n});

  if (bias.has_value()) {
    TensorDims bias_dims = assert_unwrap(bias).shape.dims;
    ASSERT(get_num_dims(bias_dims) == 2);

    ASSERT(dim_at_idx(bias_dims, ff_dim_t{0_n}) == num_heads);
    ASSERT(dim_at_idx(bias_dims, ff_dim_t{1_n}) == output_dim_size);
  }

  // input        = (b,    s, i)
  // flat input   = (     bs, i)
  // weights      = (   n, i, o)
  // tran weights = (   i, n, o)
  // flat weights = (      i,no)
  // flat output  = (     bs,no)
  // unfl output  = (b, s, n, o)
  // output       = (b, n, s, o)
  // bias         = (      n, o)

  TensorDims flattened_input_dims = TensorDims{
      FFOrdered<positive_int>{
          batch_size * seq_len_size,
          inner_dim_size,
      },
  };

  GenericTensorAccessorW flattened_input =
      tensor_accessor_reshape(input, flattened_input_dims, allocator);

  ff_dim_t d0 = ff_dim_t{0_n};
  ff_dim_t d1 = ff_dim_t{1_n};
  ff_dim_t d2 = ff_dim_t{2_n};
  ff_dim_t d3 = ff_dim_t{3_n};

  TensorDimPermutation projection_dim_permutation =
      TensorDimPermutation{bidict<ff_dim_t, ff_dim_t>{
          {d0, d1},
          {d1, d0},
          {d2, d2},
      }};

  GenericTensorAccessorW transposed_projection = tensor_accessor_transpose(
      projection, projection_dim_permutation, allocator);

  TensorDims flattened_projection_dims = TensorDims{
      FFOrdered<positive_int>{
          inner_dim_size,
          num_heads * output_dim_size,
      },
  };

  GenericTensorAccessorW flattened_projection = tensor_accessor_reshape(
      transposed_projection, flattened_projection_dims, allocator);

  GenericTensorAccessorW flattened_output =
      tensor_accessor_matmul(flattened_input, flattened_projection, allocator);

  TensorDims unflattened_output_dims = TensorDims{
      FFOrdered<positive_int>{
          batch_size,
          seq_len_size,
          num_heads,
          output_dim_size,
      },
  };

  GenericTensorAccessorW unflattened_output = tensor_accessor_reshape(
      flattened_output, unflattened_output_dims, allocator);

  TensorDimPermutation output_dim_permutation =
      TensorDimPermutation{bidict<ff_dim_t, ff_dim_t>{
          {d0, d0},
          {d1, d2},
          {d2, d1},
          {d3, d3},
      }};

  GenericTensorAccessorW output = tensor_accessor_transpose(
      unflattened_output, output_dim_permutation, allocator);

  TensorDims correct_output_dims = TensorDims{
      FFOrdered<positive_int>{
          batch_size,
          num_heads,
          seq_len_size,
          output_dim_size,
      },
  };

  ASSERT(output.shape.dims == correct_output_dims);

  if (bias.has_value()) {
    TensorDims promoted_bias_dims = TensorDims{
        FFOrdered<positive_int>{
            num_heads,
            1_p,
            output_dim_size,
        },
    };

    GenericTensorAccessorR promoted_bias =
        tensor_accessor_promote_dims(bias.value(), promoted_bias_dims);
    GenericTensorAccessorW broadcasted_bias =
        tensor_accessor_broadcast(promoted_bias, output.shape.dims, allocator);
    tensor_accessor_elementwise_add_to_inplace(
        read_only_accessor_from_write_accessor(broadcasted_bias), output);
  }

  return output;
}

static GenericTensorAccessorW attention_output_projection(
    GenericTensorAccessorR const &unprojected_output,
    GenericTensorAccessorR const &projection,
    std::optional<GenericTensorAccessorR> const &bias,
    Allocator &allocator) {
  ASSERT(get_num_dims(unprojected_output.shape.dims) == 4);
  ASSERT(get_num_dims(projection.shape.dims) == 3);

  positive_int batch_size =
      dim_at_idx(unprojected_output.shape.dims, ff_dim_t{0_n});

  positive_int num_heads =
      require_same(dim_at_idx(unprojected_output.shape.dims, ff_dim_t{1_n}),
                   dim_at_idx(projection.shape.dims, ff_dim_t{0_n}));

  positive_int seq_len_size =
      dim_at_idx(unprojected_output.shape.dims, ff_dim_t{2_n});

  positive_int inner_dim_size =
      require_same(dim_at_idx(unprojected_output.shape.dims, ff_dim_t{3_n}),
                   dim_at_idx(projection.shape.dims, ff_dim_t{1_n}));

  positive_int output_dim_size =
      dim_at_idx(projection.shape.dims, ff_dim_t{2_n});

  if (bias.has_value()) {
    TensorDims bias_dims = assert_unwrap(bias).shape.dims;
    ASSERT(get_num_dims(bias_dims) == 1);

    ASSERT(dim_at_idx(bias_dims, ff_dim_t{0_n}) == output_dim_size);
  }

  ff_dim_t d0 = ff_dim_t{0_n};
  ff_dim_t d1 = ff_dim_t{1_n};
  ff_dim_t d2 = ff_dim_t{2_n};
  ff_dim_t d3 = ff_dim_t{3_n};

  TensorDimPermutation unprojected_output_dim_permutation =
      TensorDimPermutation{bidict<ff_dim_t, ff_dim_t>{
          {d0, d0},
          {d1, d2},
          {d2, d1},
          {d3, d3},
      }};

  GenericTensorAccessorW permuted_unprojected_output =
      tensor_accessor_transpose(
          unprojected_output, unprojected_output_dim_permutation, allocator);

  TensorDims flattened_unprojected_output_dims = TensorDims{
      FFOrdered<positive_int>{
          batch_size * seq_len_size,
          num_heads * inner_dim_size,
      },
  };

  GenericTensorAccessorW flattened_unprojected_output =
      tensor_accessor_reshape(permuted_unprojected_output,
                              flattened_unprojected_output_dims,
                              allocator);

  TensorDims flattened_projection_dims = TensorDims{
      FFOrdered<positive_int>{
          num_heads * inner_dim_size,
          output_dim_size,
      },
  };

  GenericTensorAccessorW flattened_projection =
      tensor_accessor_reshape(projection, flattened_projection_dims, allocator);

  GenericTensorAccessorW flattened_projected = tensor_accessor_matmul(
      flattened_unprojected_output,
      tensor_accessor_transpose_2d(flattened_projection, allocator),
      allocator);

  TensorDims output_dims = TensorDims{
      FFOrdered<positive_int>{
          batch_size,
          seq_len_size,
          output_dim_size,
      },
  };

  GenericTensorAccessorW output =
      tensor_accessor_reshape(flattened_projected, output_dims, allocator);

  if (bias.has_value()) {
    GenericTensorAccessorW broadcasted_bias =
        tensor_accessor_broadcast(assert_unwrap(bias), output_dims, allocator);

    tensor_accessor_elementwise_add_to_inplace(
        read_only_accessor_from_write_accessor(broadcasted_bias), output);
  }

  return output;
}

void attention_cpu_forward_kernel(
    MultiHeadAttentionAttrs const &attrs,
    GenericTensorAccessorR const &query,
    GenericTensorAccessorR const &key,
    GenericTensorAccessorR const &value,
    GenericTensorAccessorR const &weights,
    std::optional<GenericTensorAccessorR> const &input_bias,
    std::optional<GenericTensorAccessorR> const &maybe_output_bias,
    GenericTensorAccessorW const &output) {
  Allocator allocator = create_local_cpu_memory_allocator();

  ASSERT(attrs.add_bias_kv == false);

  ASSERT(get_num_dims(query.shape.dims) == 3);
  ASSERT(get_num_dims(key.shape.dims) == 3);
  ASSERT(get_num_dims(value.shape.dims) == 3);

  positive_int batch_size =
      require_same(assert_unwrap(tensor_dims_head(query.shape.dims)),
                   assert_unwrap(tensor_dims_head(key.shape.dims)),
                   assert_unwrap(tensor_dims_head(value.shape.dims)));

  positive_int seq_len_size =
      require_same(dim_at_idx(query.shape.dims, ff_dim_t{1_n}),
                   dim_at_idx(key.shape.dims, ff_dim_t{1_n}),
                   dim_at_idx(value.shape.dims, ff_dim_t{1_n}));

  positive_int query_num_channels =
      assert_unwrap(tensor_dims_last(query.shape.dims));
  positive_int key_num_channels =
      assert_unwrap(tensor_dims_last(key.shape.dims));
  positive_int value_num_channels =
      assert_unwrap(tensor_dims_last(value.shape.dims));

  positive_int internal_num_channels =
      positive_int{attrs.embed_dim / attrs.num_heads};

  TensorShape query_projection_shape = TensorShape{
      TensorDims{
          FFOrdered<positive_int>{
              attrs.num_heads,
              internal_num_channels,
              query_num_channels,
          },
      },
      DataType::FLOAT,
  };

  TensorShape query_bias_shape = TensorShape{
      TensorDims{
          FFOrdered<positive_int>{
              attrs.num_heads,
              internal_num_channels,
          },
      },
      DataType::FLOAT,
  };

  TensorShape key_projection_shape = TensorShape{
      TensorDims{
          FFOrdered<positive_int>{
              attrs.num_heads,
              internal_num_channels,
              key_num_channels,
          },
      },
      DataType::FLOAT,
  };

  TensorShape key_bias_shape = query_bias_shape;

  TensorShape value_projection_shape = TensorShape{
      TensorDims{
          FFOrdered<positive_int>{
              attrs.num_heads,
              internal_num_channels,
              value_num_channels,
          },
      },
      DataType::FLOAT,
  };

  TensorShape value_bias_shape = TensorShape{
      TensorDims{
          FFOrdered<positive_int>{
              attrs.num_heads,
              internal_num_channels,
          },
      },
      DataType::FLOAT,
  };

  TensorShape output_projection_shape = TensorShape{
      TensorDims{
          FFOrdered<positive_int>{
              attrs.num_heads,
              internal_num_channels,
              attrs.embed_dim,
          },
      },
      DataType::FLOAT,
  };

  TensorShape output_bias_shape = TensorShape{
      TensorDims{
          FFOrdered<positive_int>{
              attrs.embed_dim,
          },
      },
      DataType::FLOAT,
  };

  std::vector<GenericTensorAccessorW> split_weights = tensor_accessor_split(
      /*input=*/weights,
      /*axis=*/ff_dim_t{0_n},
      /*sizes=*/
      std::vector<positive_int>{
          get_num_elements(query_projection_shape.dims),
          get_num_elements(key_projection_shape.dims),
          get_num_elements(value_projection_shape.dims),
          get_num_elements(output_projection_shape.dims),
      },
      /*allocator=*/allocator);

  ASSERT(split_weights.size() == 4);
  GenericTensorAccessorR query_projection_weights =
      tensor_accessor_batch_transpose(
          tensor_accessor_reshape(
              split_weights.at(0), query_projection_shape.dims, allocator),
          allocator);
  GenericTensorAccessorR key_projection_weights =
      tensor_accessor_batch_transpose(
          tensor_accessor_reshape(
              split_weights.at(1), key_projection_shape.dims, allocator),
          allocator);
  GenericTensorAccessorR value_projection_weights =
      tensor_accessor_batch_transpose(
          tensor_accessor_reshape(
              split_weights.at(2), value_projection_shape.dims, allocator),
          allocator);
  GenericTensorAccessorR output_projection_weights = tensor_accessor_reshape(
      split_weights.at(3), output_projection_shape.dims, allocator);

  std::optional<GenericTensorAccessorR> query_bias = std::nullopt;
  std::optional<GenericTensorAccessorR> key_bias = std::nullopt;
  std::optional<GenericTensorAccessorR> value_bias = std::nullopt;

  if (input_bias.has_value()) {
    std::vector<GenericTensorAccessorW> split_input_bias =
        tensor_accessor_split(
            /*input=*/assert_unwrap(input_bias),
            /*axis=*/ff_dim_t{0_n},
            /*sizes=*/
            std::vector<positive_int>{
                attrs.embed_dim,
                attrs.embed_dim,
                attrs.embed_dim,
            },
            allocator);

    ASSERT(split_input_bias.size() == 3);
    query_bias = tensor_accessor_reshape(
        split_input_bias.at(0), query_bias_shape.dims, allocator);
    key_bias = tensor_accessor_reshape(
        split_input_bias.at(1), key_bias_shape.dims, allocator);
    value_bias = tensor_accessor_reshape(
        split_input_bias.at(2), value_bias_shape.dims, allocator);

    ASSERT(assert_unwrap(query_bias).shape == query_bias_shape);
    ASSERT(assert_unwrap(key_bias).shape == key_bias_shape);
    ASSERT(assert_unwrap(value_bias).shape == value_bias_shape);
  }

  std::optional<GenericTensorAccessorR> output_bias = std::nullopt;
  if (maybe_output_bias.has_value()) {
    output_bias = assert_unwrap(maybe_output_bias);

    ASSERT(assert_unwrap(output_bias).shape == output_bias_shape);
  }

  GenericTensorAccessorR projected_query = attention_input_projection(
      query, query_projection_weights, query_bias, allocator);

  GenericTensorAccessorR projected_key = attention_input_projection(
      key, key_projection_weights, key_bias, allocator);

  GenericTensorAccessorR projected_value = attention_input_projection(
      value, value_projection_weights, value_bias, allocator);

  {
    TensorDims projected_expected_dims = TensorDims{
        FFOrdered<positive_int>{
            batch_size,
            attrs.num_heads,
            seq_len_size,
            internal_num_channels,
        },
    };

    ASSERT(projected_query.shape.dims == projected_expected_dims);
    ASSERT(projected_key.shape.dims == projected_expected_dims);
    ASSERT(projected_value.shape.dims == projected_expected_dims);
  }

  TensorDims flattened_projected_dims = TensorDims{
      FFOrdered<positive_int>{
          batch_size * attrs.num_heads,
          seq_len_size,
          internal_num_channels,
      },
  };

  GenericTensorAccessorR flattened_query = tensor_accessor_reshape(
      projected_query, flattened_projected_dims, allocator);

  GenericTensorAccessorR flattened_key = tensor_accessor_reshape(
      projected_key, flattened_projected_dims, allocator);

  GenericTensorAccessorR flattened_value = tensor_accessor_reshape(
      projected_value, flattened_projected_dims, allocator);

  GenericTensorAccessorR kv_product = tensor_accessor_batch_matmul(
      flattened_query,
      read_only_accessor_from_write_accessor(
          tensor_accessor_batch_transpose(flattened_key, allocator)),
      allocator);

  GenericTensorAccessorR kv_scaled = tensor_accessor_scale_by_constant(
      kv_product,
      1.0 / std::sqrt(static_cast<float>(internal_num_channels)),
      allocator);

  GenericTensorAccessorR kv_softmaxed =
      tensor_accessor_softmax(kv_scaled,
                              nonempty_set<ff_dim_t>{
                                  ff_dim_t{2_n},
                              },
                              allocator);

  GenericTensorAccessorR unprojected_output =
      tensor_accessor_batch_matmul(kv_softmaxed, flattened_value, allocator);

  TensorDims unflattened_unprojected_output_dims = TensorDims{
      FFOrdered<positive_int>{
          batch_size,
          attrs.num_heads,
          seq_len_size,
          internal_num_channels,
      },
  };

  GenericTensorAccessorW unflattened_unprojected_output =
      tensor_accessor_reshape(
          unprojected_output, unflattened_unprojected_output_dims, allocator);

  GenericTensorAccessorR projected_output =
      attention_output_projection(unflattened_unprojected_output,
                                  output_projection_weights,
                                  output_bias,
                                  allocator);

  copy_accessor_data_to_l_from_r_strict(output, projected_output);
}

void attention_cpu_backward_kernel(
    MultiHeadAttentionAttrs const &attrs,
    GenericTensorAccessorR const &query,
    GenericTensorAccessorW const &query_grad,
    GenericTensorAccessorR const &key,
    GenericTensorAccessorW const &key_grad,
    GenericTensorAccessorR const &value,
    GenericTensorAccessorW const &value_grad,
    GenericTensorAccessorR const &weights,
    GenericTensorAccessorW const &weights_grad,
    std::optional<GenericTensorAccessorR> const &input_bias,
    std::optional<GenericTensorAccessorW> const &input_bias_grad,
    std::optional<GenericTensorAccessorR> const &output_bias,
    std::optional<GenericTensorAccessorW> const &output_bias_grad,
    GenericTensorAccessorR const &output,
    GenericTensorAccessorR const &output_grad) {
  NOT_IMPLEMENTED();
}

} // namespace FlexFlow
