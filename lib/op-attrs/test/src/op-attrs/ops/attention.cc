#include "op-attrs/ops/attention.h"
#include "kernels/attention_kernels_cpu.h"
#include "kernels/create_random_filled_accessor.h"
#include "kernels/emulated_parallel_tensor/shard_signature_instance_is_valid.h"
#include "kernels/local_cpu_allocator.h"
#include "op-attrs/parallel_tensor_shape.h"
#include "test/utils/doctest/fmt/expected.h"
#include "utils/integer_conversions.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

static ParallelTensorDimDegrees mk_1d_dim_degrees(int sum_degree,
                                                  int discard_copy_degree,
                                                  int inner_degree) {
  return ParallelTensorDimDegrees{
      SumDegree{positive_int{sum_degree}},
      DiscardCopyDegree{positive_int{discard_copy_degree}},
      FFOrdered<positive_int>{
          positive_int{inner_degree},
      },
  };
}

static ParallelTensorDimDegrees mk_2d_dim_degrees(int sum_degree,
                                                  int discard_copy_degree,
                                                  int embedding_dim_degree,
                                                  int head_dim_degree) {
  return ParallelTensorDimDegrees{
      SumDegree{positive_int{sum_degree}},
      DiscardCopyDegree{positive_int{discard_copy_degree}},
      FFOrdered<positive_int>{
          positive_int{embedding_dim_degree},
          positive_int{head_dim_degree},
      },
  };
}

static ParallelTensorDimDegrees mk_3d_dim_degrees(int sum_degree,
                                                  int discard_copy_degree,
                                                  int batch_degree,
                                                  int sequence_degree,
                                                  int inner_degree) {
  return ParallelTensorDimDegrees{
      SumDegree{positive_int{sum_degree}},
      DiscardCopyDegree{positive_int{discard_copy_degree}},
      FFOrdered<positive_int>{
          positive_int{batch_degree},
          positive_int{sequence_degree},
          positive_int{inner_degree},
      },
  };
}

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("get_attention_incoming_tensor_roles") {
    auto make_attrs = [](bool bias) {
      return MultiHeadAttentionAttrs{
          /*embed_dim=*/32_p,
          /*num_heads=*/10_p,
          /*kdim=*/32_p,
          /*vdim=*/32_p,
          /*dropout=*/0.0,
          /*bias=*/bias,
          /*add_bias_kv=*/false,
          /*add_zero_attn=*/false,
      };
    };

    SUBCASE("without bias") {
      MultiHeadAttentionAttrs attrs = make_attrs(/*bias=*/false);

      std::map<TensorSlotName, IncomingTensorRole> result =
          get_attention_incoming_tensor_roles(attrs);
      std::map<TensorSlotName, IncomingTensorRole> correct =
          std::map<TensorSlotName, IncomingTensorRole>{
              {
                  TensorSlotName::KEY,
                  IncomingTensorRole::INPUT,
              },
              {
                  TensorSlotName::QUERY,
                  IncomingTensorRole::INPUT,
              },
              {
                  TensorSlotName::VALUE,
                  IncomingTensorRole::INPUT,
              },
              {
                  TensorSlotName::WEIGHT,
                  IncomingTensorRole::WEIGHT,
              },
          };

      CHECK(result == correct);
    }

    SUBCASE("with bias") {
      MultiHeadAttentionAttrs attrs = make_attrs(/*bias=*/true);

      std::map<TensorSlotName, IncomingTensorRole> result =
          get_attention_incoming_tensor_roles(attrs);
      std::map<TensorSlotName, IncomingTensorRole> correct =
          std::map<TensorSlotName, IncomingTensorRole>{
              {
                  TensorSlotName::KEY,
                  IncomingTensorRole::INPUT,
              },
              {
                  TensorSlotName::QUERY,
                  IncomingTensorRole::INPUT,
              },
              {
                  TensorSlotName::VALUE,
                  IncomingTensorRole::INPUT,
              },
              {
                  TensorSlotName::WEIGHT,
                  IncomingTensorRole::WEIGHT,
              },
              {
                  TensorSlotName::INPUT_BIAS,
                  IncomingTensorRole::WEIGHT,
              },
              {
                  TensorSlotName::OUTPUT_BIAS,
                  IncomingTensorRole::WEIGHT,
              },
          };

      CHECK(result == correct);
    }
  }

  TEST_CASE("attention_get_weights_shape") {
    MultiHeadAttentionAttrs attrs = MultiHeadAttentionAttrs{
        /*embed_dim=*/32_p,
        /*num_heads=*/10_p,
        /*kdim=*/32_p,
        /*vdim=*/32_p,
        /*dropout=*/0.0,
        /*bias=*/true,
        /*add_bias_kv=*/false,
        /*add_zero_attn=*/false,
    };

    TensorShape input_q = TensorShape{
        TensorDims{
            FFOrdered{
                40_p,
                48_p,
                36_p,
            },
        },
        DataType::FLOAT,
    };

    TensorShape input_k = input_q;
    TensorShape input_v = input_q;

    TensorShape result =
        attention_get_weights_shape(attrs, input_q, input_k, input_v);

    TensorShape correct = TensorShape{
        TensorDims{
            FFOrdered{
                (32_p * 36_p) * 3_p + (32_p * 32_p),
                10_p,
            },
        },
        DataType::FLOAT,
    };

    CHECK(result == correct);
  }

  TEST_CASE("attention_get_input_bias_shape") {
    MultiHeadAttentionAttrs attrs = MultiHeadAttentionAttrs{
        /*embed_dim=*/32_p,
        /*num_heads=*/10_p,
        /*kdim=*/32_p,
        /*vdim=*/32_p,
        /*dropout=*/0.0,
        /*bias=*/true,
        /*add_bias_kv=*/false,
        /*add_zero_attn=*/false,
    };

    TensorShape input_q = TensorShape{
        TensorDims{
            FFOrdered{
                40_p,
                48_p,
                36_p,
            },
        },
        DataType::FLOAT,
    };

    TensorShape input_k = input_q;
    TensorShape input_v = input_q;

    TensorShape result =
        attention_get_input_bias_shape(attrs, input_q, input_k, input_v);

    TensorShape correct = TensorShape{
        TensorDims{
            FFOrdered{
                32_p * 3_p,
            },
        },
        DataType::FLOAT,
    };

    CHECK(result == correct);
  }

  TEST_CASE("attention_get_output_bias_shape") {
    MultiHeadAttentionAttrs attrs = MultiHeadAttentionAttrs{
        /*embed_dim=*/32_p,
        /*num_heads=*/10_p,
        /*kdim=*/32_p,
        /*vdim=*/32_p,
        /*dropout=*/0.0,
        /*bias=*/true,
        /*add_bias_kv=*/false,
        /*add_zero_attn=*/false,
    };

    TensorShape input_q = TensorShape{
        TensorDims{
            FFOrdered{
                40_p,
                48_p,
                36_p,
            },
        },
        DataType::FLOAT,
    };

    TensorShape input_k = input_q;
    TensorShape input_v = input_q;

    TensorShape result =
        attention_get_output_bias_shape(attrs, input_q, input_k, input_v);

    TensorShape correct = TensorShape{
        TensorDims{
            FFOrdered{
                32_p,
            },
        },
        DataType::FLOAT,
    };

    ASSERT(result == correct);
  }

  TEST_CASE("attention_get_output_shape") {
    MultiHeadAttentionAttrs attrs = MultiHeadAttentionAttrs{
        /*embed_dim=*/32_p,
        /*num_heads=*/10_p,
        /*kdim=*/32_p,
        /*vdim=*/32_p,
        /*dropout=*/0.0,
        /*bias=*/true,
        /*add_bias_kv=*/false,
        /*add_zero_attn=*/false,
    };

    TensorShape input_q = TensorShape{
        TensorDims{
            FFOrdered{
                40_p,
                48_p,
                36_p,
            },
        },
        DataType::FLOAT,
    };

    TensorShape input_k = input_q;
    TensorShape input_v = input_q;

    TensorShape result =
        attention_get_output_shape(attrs, input_q, input_k, input_v);

    TensorShape correct = TensorShape{
        TensorDims{
            FFOrdered{
                40_p,
                48_p,
                attrs.embed_dim,
            },
        },
        DataType::FLOAT,
    };
    CHECK(result == correct);
  }

  TEST_CASE("attention_get_weights_parallel_dim_degrees") {
    MultiHeadAttentionAttrs attrs = MultiHeadAttentionAttrs{
        /*embed_dim=*/32_p,
        /*num_heads=*/10_p,
        /*kdim=*/32_p,
        /*vdim=*/32_p,
        /*dropout=*/0.0,
        /*bias=*/true,
        /*add_bias_kv=*/false,
        /*add_zero_attn=*/false,
    };

    SUBCASE("data parallelism") {
      ParallelTensorDimDegrees q = mk_3d_dim_degrees(1, 1, 4, 1, 1);
      ParallelTensorDimDegrees k = q;
      ParallelTensorDimDegrees v = q;

      ParallelTensorDimDegrees result =
          attention_get_weights_parallel_dim_degrees(attrs, q, k, v);
      ParallelTensorDimDegrees correct = mk_2d_dim_degrees(1, 4, 1, 1);

      CHECK(result == correct);
    }

    SUBCASE("attention head parallelism") {
      ParallelTensorDimDegrees q = mk_3d_dim_degrees(1, 2, 1, 1, 1);
      ParallelTensorDimDegrees k = q;
      ParallelTensorDimDegrees v = q;

      ParallelTensorDimDegrees result =
          attention_get_weights_parallel_dim_degrees(attrs, q, k, v);
      ParallelTensorDimDegrees correct = mk_2d_dim_degrees(1, 1, 1, 2);

      CHECK(result == correct);
    }

    SUBCASE("combined data & attention head parallelism") {
      ParallelTensorDimDegrees q = mk_3d_dim_degrees(1, 2, 4, 1, 1);
      ParallelTensorDimDegrees k = q;
      ParallelTensorDimDegrees v = q;

      ParallelTensorDimDegrees result =
          attention_get_weights_parallel_dim_degrees(attrs, q, k, v);
      ParallelTensorDimDegrees correct = mk_2d_dim_degrees(1, 4, 1, 2);

      CHECK(result == correct);
    }
  }

  TEST_CASE("attention_get_input_bias_parallel_dim_degrees") {
    MultiHeadAttentionAttrs attrs = MultiHeadAttentionAttrs{
        /*embed_dim=*/32_p,
        /*num_heads=*/10_p,
        /*kdim=*/32_p,
        /*vdim=*/32_p,
        /*dropout=*/0.0,
        /*bias=*/true,
        /*add_bias_kv=*/false,
        /*add_zero_attn=*/false,
    };

    SUBCASE("data parallelism") {
      ParallelTensorDimDegrees q = mk_3d_dim_degrees(1, 1, 4, 1, 1);
      ParallelTensorDimDegrees k = q;
      ParallelTensorDimDegrees v = q;

      ParallelTensorDimDegrees result =
          attention_get_input_bias_parallel_dim_degrees(attrs, q, k, v);
      ParallelTensorDimDegrees correct = mk_1d_dim_degrees(1, 4, 1);

      CHECK(result == correct);
    }

    SUBCASE("attention head parallelism") {
      ParallelTensorDimDegrees q = mk_3d_dim_degrees(1, 2, 1, 1, 1);
      ParallelTensorDimDegrees k = q;
      ParallelTensorDimDegrees v = q;

      ParallelTensorDimDegrees result =
          attention_get_input_bias_parallel_dim_degrees(attrs, q, k, v);
      ParallelTensorDimDegrees correct = mk_1d_dim_degrees(1, 2, 1);

      CHECK(result == correct);
    }

    SUBCASE("combined data & attention head parallelism") {
      ParallelTensorDimDegrees q = mk_3d_dim_degrees(1, 2, 4, 1, 1);
      ParallelTensorDimDegrees k = q;
      ParallelTensorDimDegrees v = q;

      ParallelTensorDimDegrees result =
          attention_get_input_bias_parallel_dim_degrees(attrs, q, k, v);
      ParallelTensorDimDegrees correct = mk_1d_dim_degrees(1, 2 * 4, 1);

      CHECK(result == correct);
    }
  }

  TEST_CASE("attention_get_output_bias_parallel_dim_degrees") {
    MultiHeadAttentionAttrs attrs = MultiHeadAttentionAttrs{
        /*embed_dim=*/32_p,
        /*num_heads=*/10_p,
        /*kdim=*/32_p,
        /*vdim=*/32_p,
        /*dropout=*/0.0,
        /*bias=*/true,
        /*add_bias_kv=*/false,
        /*add_zero_attn=*/false,
    };

    SUBCASE("data parallelism") {
      ParallelTensorDimDegrees q = mk_3d_dim_degrees(1, 1, 4, 1, 1);
      ParallelTensorDimDegrees k = q;
      ParallelTensorDimDegrees v = q;

      ParallelTensorDimDegrees result =
          attention_get_output_bias_parallel_dim_degrees(attrs, q, k, v);
      ParallelTensorDimDegrees correct = mk_1d_dim_degrees(1, 4, 1);

      CHECK(result == correct);
    }

    SUBCASE("attention head parallelism") {
      ParallelTensorDimDegrees q = mk_3d_dim_degrees(1, 2, 1, 1, 1);
      ParallelTensorDimDegrees k = q;
      ParallelTensorDimDegrees v = q;

      ParallelTensorDimDegrees result =
          attention_get_output_bias_parallel_dim_degrees(attrs, q, k, v);
      ParallelTensorDimDegrees correct = mk_1d_dim_degrees(1, 2, 1);

      CHECK(result == correct);
    }

    SUBCASE("combined data & attention head parallelism") {
      ParallelTensorDimDegrees q = mk_3d_dim_degrees(1, 2, 4, 1, 1);
      ParallelTensorDimDegrees k = q;
      ParallelTensorDimDegrees v = q;

      ParallelTensorDimDegrees result =
          attention_get_output_bias_parallel_dim_degrees(attrs, q, k, v);
      ParallelTensorDimDegrees correct = mk_1d_dim_degrees(1, 2 * 4, 1);

      CHECK(result == correct);
    }
  }

  TEST_CASE("attention_get_output_parallel_dim_degrees") {
    MultiHeadAttentionAttrs attrs = MultiHeadAttentionAttrs{
        /*embed_dim=*/32_p,
        /*num_heads=*/10_p,
        /*kdim=*/32_p,
        /*vdim=*/32_p,
        /*dropout=*/0.0,
        /*bias=*/true,
        /*add_bias_kv=*/false,
        /*add_zero_attn=*/false,
    };

    SUBCASE("data parallelism") {
      ParallelTensorDimDegrees q = mk_3d_dim_degrees(1, 1, 4, 1, 1);
      ParallelTensorDimDegrees k = q;
      ParallelTensorDimDegrees v = q;

      ParallelTensorDimDegrees result =
          attention_get_output_parallel_dim_degrees(attrs, q, k, v);
      ParallelTensorDimDegrees correct = mk_3d_dim_degrees(1, 1, 4, 1, 1);

      CHECK(result == correct);
    }

    SUBCASE("attention head parallelism") {
      ParallelTensorDimDegrees q = mk_3d_dim_degrees(1, 2, 1, 1, 1);
      ParallelTensorDimDegrees k = q;
      ParallelTensorDimDegrees v = q;

      ParallelTensorDimDegrees result =
          attention_get_output_parallel_dim_degrees(attrs, q, k, v);
      ParallelTensorDimDegrees correct = mk_3d_dim_degrees(2, 1, 1, 1, 1);

      CHECK(result == correct);
    }

    SUBCASE("combined data & attention head parallelism") {
      ParallelTensorDimDegrees q = mk_3d_dim_degrees(1, 2, 4, 1, 1);
      ParallelTensorDimDegrees k = q;
      ParallelTensorDimDegrees v = q;

      ParallelTensorDimDegrees result =
          attention_get_output_parallel_dim_degrees(attrs, q, k, v);
      ParallelTensorDimDegrees correct = mk_3d_dim_degrees(2, 1, 4, 1, 1);

      CHECK(result == correct);
    }
  }

  TEST_CASE("attention_get_task_group") {
    Allocator cpu_allocator = create_local_cpu_memory_allocator();

    MultiHeadAttentionAttrs attrs = MultiHeadAttentionAttrs{
        /*embed_dim=*/4_p,
        /*num_heads=*/2_p,
        /*kdim=*/2_p,
        /*vdim=*/6_p,
        /*dropout=*/0.0f,
        /*bias=*/true,
        /*add_bias_kv=*/false,
        /*add_zero_attn=*/false,
    };

    TensorShape input_shape = TensorShape{
        TensorDims{
            FFOrdered{
                6_p,
                4_p,
                5_p,
                3_p,
            },
        },
        DataType::FLOAT,
    };

    TensorShape query_shape = TensorShape{
        TensorDims{
            FFOrdered{
                2_p,
                3_p,
                4_p,
            },
        },
        DataType::FLOAT,
    };

    TensorShape key_shape = TensorShape{
        TensorDims{
            FFOrdered{
                2_p,
                3_p,
                2_p,
            },
        },
        DataType::FLOAT,
    };

    TensorShape value_shape = TensorShape{
        TensorDims{
            FFOrdered{
                2_p,
                3_p,
                6_p,
            },
        },
        DataType::FLOAT,
    };

    TensorShape weights_shape = TensorShape{
        TensorDims{
            FFOrdered{
                64_p,
            },
        },
        DataType::FLOAT,
    };

    TensorShape input_bias_shape = TensorShape{
        TensorDims{
            FFOrdered{
                12_p,
            },
        },
        DataType::FLOAT,
    };

    TensorShape output_bias_shape = TensorShape{
        TensorDims{
            FFOrdered{
                4_p,
            },
        },
        DataType::FLOAT,
    };

    auto mk_dim_degrees =
        [&](int sum_degree,
            int discard_copy_degree,
            int batch_shard_degree,
            int sequence_shard_degree,
            int channel_shard_degree) -> ParallelTensorDimDegrees {
      return ParallelTensorDimDegrees{
          /*sum_degree=*/SumDegree{positive_int{sum_degree}},
          /*discard_copy_degree=*/
          DiscardCopyDegree{positive_int{discard_copy_degree}},
          /*shard_degrees=*/
          FFOrdered{
              positive_int{batch_shard_degree},
              positive_int{sequence_shard_degree},
              positive_int{channel_shard_degree},
          },
      };
    };

    auto run_attention =
        [&](std::map<TensorSlotName, GenericTensorAccessorR> const
                &incoming_shards)
        -> std::map<TensorSlotName, GenericTensorAccessorR> {
      GenericTensorAccessorR query_shard =
          incoming_shards.at(TensorSlotName::QUERY);
      GenericTensorAccessorR key_shard =
          incoming_shards.at(TensorSlotName::KEY);
      GenericTensorAccessorR value_shard =
          incoming_shards.at(TensorSlotName::VALUE);
      GenericTensorAccessorR weights_shard =
          incoming_shards.at(TensorSlotName::WEIGHT);
      GenericTensorAccessorR input_bias_shard =
          incoming_shards.at(TensorSlotName::INPUT_BIAS);
      GenericTensorAccessorR output_bias_shard =
          incoming_shards.at(TensorSlotName::OUTPUT_BIAS);

      TensorShape output_shard_shape = attention_get_output_shape(
          attrs,
          get_tensor_shape_for_accessor_r(query_shard),
          get_tensor_shape_for_accessor_r(key_shard),
          get_tensor_shape_for_accessor_r(value_shard));

      GenericTensorAccessorW output_shard =
          create_random_filled_accessor_w(output_shard_shape, cpu_allocator);

      attention_cpu_forward_kernel(
          /*attrs=*/attrs,
          /*query=*/query_shard,
          /*key=*/key_shard,
          /*value=*/value_shard,
          /*weights=*/weights_shard,
          /*input_bias=*/input_bias_shard,
          /*output_bias=*/output_bias_shard,
          /*output=*/output_shard);

      return std::map<TensorSlotName, GenericTensorAccessorR>{
          {
              TensorSlotName::OUTPUT,
              read_only_accessor_from_write_accessor(output_shard),
          },
      };
    };

    auto attention_shard_signature_instance_is_valid =
        [&](ParallelTensorDimDegrees const &query_degrees,
            ParallelTensorDimDegrees const &key_degrees,
            ParallelTensorDimDegrees const &value_degrees) -> bool {
      ParallelTensorShape query_parallel_shape =
          parallel_tensor_shape_from_dim_degrees_and_reduced_shape(
              query_degrees, query_shape);

      ParallelTensorShape key_parallel_shape =
          parallel_tensor_shape_from_dim_degrees_and_reduced_shape(key_degrees,
                                                                   key_shape);

      ParallelTensorShape value_parallel_shape =
          parallel_tensor_shape_from_dim_degrees_and_reduced_shape(
              value_degrees, value_shape);

      ParallelTensorShape weights_parallel_shape =
          parallel_tensor_shape_from_dim_degrees_and_reduced_shape(
              attention_get_weights_parallel_dim_degrees(
                  attrs, query_degrees, key_degrees, value_degrees),
              weights_shape);

      ParallelTensorShape input_bias_parallel_shape =
          parallel_tensor_shape_from_dim_degrees_and_reduced_shape(
              attention_get_input_bias_parallel_dim_degrees(
                  attrs, query_degrees, key_degrees, value_degrees),
              input_bias_shape);

      ParallelTensorShape output_bias_parallel_shape =
          parallel_tensor_shape_from_dim_degrees_and_reduced_shape(
              attention_get_output_bias_parallel_dim_degrees(
                  attrs, query_degrees, key_degrees, value_degrees),
              output_bias_shape);

      std::map<TensorSlotName, ParallelTensorShape> incoming_shapes = {
          {
              TensorSlotName::QUERY,
              query_parallel_shape,
          },
          {
              TensorSlotName::KEY,
              key_parallel_shape,
          },
          {
              TensorSlotName::VALUE,
              value_parallel_shape,
          },
          {
              TensorSlotName::WEIGHT,
              weights_parallel_shape,
          },
          {
              TensorSlotName::INPUT_BIAS,
              input_bias_parallel_shape,
          },
          {
              TensorSlotName::OUTPUT_BIAS,
              output_bias_parallel_shape,
          },
      };

      return standard_operator_shard_signature_instance_is_valid(
          /*attrs=*/ComputationGraphOpAttrs{attrs},
          /*incoming_shapes=*/incoming_shapes,
          /*run_op=*/run_attention,
          /*seed=*/0);
    };

    SUBCASE("data parallelism") {
      ParallelTensorDimDegrees query_dim_degrees =
          mk_dim_degrees(1, 1, 2, 1, 1);
      ParallelTensorDimDegrees key_dim_degrees = mk_dim_degrees(1, 1, 2, 1, 1);
      ParallelTensorDimDegrees value_dim_degrees =
          mk_dim_degrees(1, 1, 2, 1, 1);

      CHECK(attention_shard_signature_instance_is_valid(
          query_dim_degrees, key_dim_degrees, value_dim_degrees));
    }
  }
}
