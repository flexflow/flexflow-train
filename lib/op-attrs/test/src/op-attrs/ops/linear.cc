#include "op-attrs/ops/linear.h"
#include "kernels/accessor.h"
#include "kernels/create_zero_filled_accessor.h"
#include "kernels/emulated_parallel_tensor/shard_signature_instance_is_valid.h"
#include "kernels/linear_kernels_cpu.h"
#include "kernels/local_cpu_allocator.h"
#include "op-attrs/parallel_tensor_shape.h"
#include "test/utils/doctest/fmt/expected.h"
#include "utils/integer_conversions.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

static ParallelTensorDimDegrees mk_1d_dim_degrees(int sum_degree,
                                                  int discard_copy_degree,
                                                  int shard_degree_1) {
  return ParallelTensorDimDegrees{
      /*sum_degree=*/SumDegree{positive_int{sum_degree}},
      /*discard_copy_degree=*/
      DiscardCopyDegree{positive_int{discard_copy_degree}},
      /*shard_degrees=*/
      FFOrdered{
          positive_int{shard_degree_1},
      },
  };
};

static ParallelTensorDimDegrees mk_2d_dim_degrees(int sum_degree,
                                                  int discard_copy_degree,
                                                  int shard_degree_1,
                                                  int shard_degree_2) {
  return ParallelTensorDimDegrees{
      /*sum_degree=*/SumDegree{positive_int{sum_degree}},
      /*discard_copy_degree=*/
      DiscardCopyDegree{positive_int{discard_copy_degree}},
      /*shard_degrees=*/
      FFOrdered{
          positive_int{shard_degree_1},
          positive_int{shard_degree_2},
      },
  };
};

static ParallelTensorDimDegrees mk_3d_dim_degrees(int sum_degree,
                                                  int discard_copy_degree,
                                                  int shard_degree_1,
                                                  int shard_degree_2,
                                                  int shard_degree_3) {
  return ParallelTensorDimDegrees{
      /*sum_degree=*/SumDegree{positive_int{sum_degree}},
      /*discard_copy_degree=*/
      DiscardCopyDegree{positive_int{discard_copy_degree}},
      /*shard_degrees=*/
      FFOrdered{
          positive_int{shard_degree_1},
          positive_int{shard_degree_2},
          positive_int{shard_degree_3},
      },
  };
};

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("get_linear_incoming_tensor_roles") {
    auto make_attrs = [](bool use_bias) {
      return LinearAttrs{
          /*out_channels=*/16_p,
          /*use_bias=*/use_bias,
          /*data_type=*/DataType::FLOAT,
          /*activation=*/Activation::RELU,
          /*regularizer=*/std::nullopt,
      };
    };

    SUBCASE("use_bias = true") {
      LinearAttrs attrs = make_attrs(/*use_bias=*/true);

      std::map<TensorSlotName, IncomingTensorRole> result =
          get_linear_incoming_tensor_roles(attrs);
      std::map<TensorSlotName, IncomingTensorRole> correct = {
          {
              TensorSlotName::INPUT,
              IncomingTensorRole::INPUT,
          },
          {
              TensorSlotName::WEIGHT,
              IncomingTensorRole::WEIGHT,
          },
          {
              TensorSlotName::BIAS,
              IncomingTensorRole::WEIGHT,
          },
      };

      CHECK(result == correct);
    }

    SUBCASE("use_bias = false") {
      LinearAttrs attrs = make_attrs(/*use_bias=*/false);

      std::map<TensorSlotName, IncomingTensorRole> result =
          get_linear_incoming_tensor_roles(attrs);
      std::map<TensorSlotName, IncomingTensorRole> correct = {
          {
              TensorSlotName::INPUT,
              IncomingTensorRole::INPUT,
          },
          {
              TensorSlotName::WEIGHT,
              IncomingTensorRole::WEIGHT,
          },
      };

      CHECK(result == correct);
    }
  }

  TEST_CASE("linear_get_output_shape") {
    LinearAttrs attrs = LinearAttrs{
        /*out_channels=*/16_p,
        /*use_bias=*/true,
        /*data_type=*/DataType::FLOAT,
        /*activation=*/Activation::RELU,
        /*regularizer=*/std::nullopt,
    };

    TensorShape input_shape = TensorShape{
        TensorDims{
            FFOrdered{
                12_p,
                16_p,
                8_p,
            },
        },
        DataType::FLOAT,
    };

    TensorShape weight_shape = TensorShape{
        TensorDims{
            FFOrdered{
                16_p,
                8_p,
            },
        },
        DataType::FLOAT,
    };

    TensorShape bias_shape = TensorShape{
        TensorDims{
            FFOrdered{
                16_p,
            },
        },
        DataType::FLOAT,
    };

    TensorShape result =
        linear_get_output_shape(attrs, input_shape, weight_shape, bias_shape);
    TensorShape correct = TensorShape{
        TensorDims{
            FFOrdered{
                12_p,
                16_p,
                16_p,
            },
        },
        DataType::FLOAT,
    };

    CHECK(result == correct);
  }

  TEST_CASE("linear_get_output_parallel_dim_degrees") {
    LinearAttrs attrs = LinearAttrs{
        /*out_channels=*/16_p,
        /*use_bias=*/true,
        /*data_type=*/DataType::FLOAT,
        /*activation=*/Activation::RELU,
        /*regularizer=*/std::nullopt,
    };

    SUBCASE("data parallelism") {
      ParallelTensorDimDegrees input_degrees = mk_3d_dim_degrees(2, 1, 4, 8, 1);

      ParallelTensorDimDegrees result =
          linear_get_output_parallel_dim_degrees(attrs, input_degrees);
      ParallelTensorDimDegrees correct = mk_3d_dim_degrees(2, 1, 4, 8, 1);

      CHECK(result == correct);
    }

    SUBCASE("reduction parallelism") {
      ParallelTensorDimDegrees input_degrees = mk_3d_dim_degrees(2, 1, 1, 1, 4);

      ParallelTensorDimDegrees result =
          linear_get_output_parallel_dim_degrees(attrs, input_degrees);
      ParallelTensorDimDegrees correct = mk_3d_dim_degrees(8, 1, 1, 1, 1);

      CHECK(result == correct);
    }

    SUBCASE("output channel parallelism") {
      ParallelTensorDimDegrees input_degrees = mk_3d_dim_degrees(2, 4, 1, 1, 1);

      ParallelTensorDimDegrees result =
          linear_get_output_parallel_dim_degrees(attrs, input_degrees);
      ParallelTensorDimDegrees correct = mk_3d_dim_degrees(2, 1, 1, 1, 4);

      CHECK(result == correct);
    }
  }

  TEST_CASE("linear_get_projection_parallel_dim_degrees") {
    LinearAttrs attrs = LinearAttrs{
        /*out_channels=*/16_p,
        /*use_bias=*/true,
        /*data_type=*/DataType::FLOAT,
        /*activation=*/Activation::RELU,
        /*regularizer=*/std::nullopt,
    };

    SUBCASE("data parallelism") {
      ParallelTensorDimDegrees input_degrees = mk_3d_dim_degrees(2, 1, 4, 8, 1);

      ParallelTensorDimDegrees result =
          linear_get_projection_parallel_dim_degrees(attrs, input_degrees);
      ParallelTensorDimDegrees correct = mk_2d_dim_degrees(1, 2 * 4 * 8, 1, 1);

      CHECK(result == correct);
    }

    SUBCASE("reduction parallelism") {
      ParallelTensorDimDegrees input_degrees = mk_3d_dim_degrees(2, 1, 1, 1, 4);

      ParallelTensorDimDegrees result =
          linear_get_projection_parallel_dim_degrees(attrs, input_degrees);
      ParallelTensorDimDegrees correct = mk_2d_dim_degrees(1, 2, 1, 4);

      CHECK(result == correct);
    }

    SUBCASE("output channel parallelism") {
      ParallelTensorDimDegrees input_degrees = mk_3d_dim_degrees(2, 4, 1, 1, 1);

      ParallelTensorDimDegrees result =
          linear_get_projection_parallel_dim_degrees(attrs, input_degrees);
      ParallelTensorDimDegrees correct = mk_2d_dim_degrees(1, 2, 4, 1);

      CHECK(result == correct);
    }
  }

  TEST_CASE("linear_get_bias_parallel_dim_degrees") {
    LinearAttrs attrs = LinearAttrs{
        /*out_channels=*/16_p,
        /*use_bias=*/true,
        /*data_type=*/DataType::FLOAT,
        /*activation=*/Activation::RELU,
        /*regularizer=*/std::nullopt,
    };

    SUBCASE("data parallelism") {
      ParallelTensorDimDegrees input_degrees = mk_3d_dim_degrees(2, 1, 4, 8, 1);

      ParallelTensorDimDegrees result =
          linear_get_bias_parallel_dim_degrees(attrs, input_degrees);
      ParallelTensorDimDegrees correct = mk_1d_dim_degrees(2, 4 * 8, 1);

      CHECK(result == correct);
    }

    SUBCASE("reduction parallelism") {
      ParallelTensorDimDegrees input_degrees = mk_3d_dim_degrees(2, 1, 1, 1, 4);

      ParallelTensorDimDegrees result =
          linear_get_bias_parallel_dim_degrees(attrs, input_degrees);
      ParallelTensorDimDegrees correct = mk_1d_dim_degrees(2 * 4, 1, 1);

      CHECK(result == correct);
    }

    SUBCASE("output channel parallelism") {
      ParallelTensorDimDegrees input_degrees = mk_3d_dim_degrees(2, 4, 1, 1, 1);

      ParallelTensorDimDegrees result =
          linear_get_bias_parallel_dim_degrees(attrs, input_degrees);
      ParallelTensorDimDegrees correct = mk_1d_dim_degrees(2, 1, 4);

      CHECK(result == correct);
    }
  }

  TEST_CASE("linear_get_task_group") {
    Allocator cpu_allocator = create_local_cpu_memory_allocator();

    LinearAttrs attrs = LinearAttrs{
        /*out_channels=*/2_p,
        /*use_bias=*/true,
        /*data_type=*/DataType::FLOAT,
        /*activation=*/Activation::RELU,
        /*regularier=*/std::nullopt,
    };

    TensorShape input_shape = TensorShape{
        TensorDims{
            FFOrdered{
                6_p,
                4_p,
            },
        },
        DataType::FLOAT,
    };

    TensorShape projection_shape = TensorShape{
        TensorDims{
            FFOrdered{
                2_p,
                4_p,
            },
        },
        DataType::FLOAT,
    };

    TensorShape bias_shape = TensorShape{
        TensorDims{
            FFOrdered{
                2_p,
            },
        },
        DataType::FLOAT,
    };

    auto mk_dim_degrees =
        [&](int sum_degree,
            int discard_copy_degree,
            int batch_shard_degree,
            int channel_shard_degree) -> ParallelTensorDimDegrees {
      return ParallelTensorDimDegrees{
          /*sum_degree=*/SumDegree{positive_int{sum_degree}},
          /*discard_copy_degree=*/
          DiscardCopyDegree{positive_int{discard_copy_degree}},
          /*shard_degrees=*/
          FFOrdered{
              positive_int{batch_shard_degree},
              positive_int{channel_shard_degree},
          },
      };
    };

    auto run_linear = [&](std::map<TensorSlotName, GenericTensorAccessorR> const
                              &incoming_shards)
        -> std::map<TensorSlotName, GenericTensorAccessorR> {
      GenericTensorAccessorR input_shard =
          incoming_shards.at(TensorSlotName::INPUT);
      GenericTensorAccessorR projection_shard =
          incoming_shards.at(TensorSlotName::WEIGHT);
      GenericTensorAccessorR bias_shard =
          incoming_shards.at(TensorSlotName::BIAS);

      TensorShape output_shard_shape = linear_get_output_shape(
          attrs,
          /*input_shape=*/get_tensor_shape_for_accessor_r(input_shard),
          /*projection_shape=*/
          get_tensor_shape_for_accessor_r(projection_shard),
          /*bias_shape=*/get_tensor_shape_for_accessor_r(bias_shard));
      GenericTensorAccessorW output_shard =
          create_zero_filled_accessor_w(output_shard_shape, cpu_allocator);

      linear_cpu_forward_kernel(
          /*attrs=*/attrs,
          /*input=*/input_shard,
          /*output=*/output_shard,
          /*projection=*/projection_shard,
          /*bias=*/bias_shard);

      return std::map<TensorSlotName, GenericTensorAccessorR>{
          {
              TensorSlotName::OUTPUT,
              read_only_accessor_from_write_accessor(output_shard),
          },
      };
    };

    auto linear_shard_signature_instance_is_valid =
        [&](ParallelTensorDimDegrees const &input_degrees) -> bool {
      ParallelTensorShape input_parallel_shape =
          parallel_tensor_shape_from_dim_degrees_and_reduced_shape(
              input_degrees, input_shape);

      ParallelTensorShape projection_parallel_shape =
          parallel_tensor_shape_from_dim_degrees_and_reduced_shape(
              linear_get_projection_parallel_dim_degrees(attrs, input_degrees),
              projection_shape);

      ParallelTensorShape bias_parallel_shape =
          parallel_tensor_shape_from_dim_degrees_and_reduced_shape(
              linear_get_bias_parallel_dim_degrees(attrs, input_degrees),
              bias_shape);

      std::map<TensorSlotName, ParallelTensorShape> incoming_parallel_shapes = {
          {
              TensorSlotName::INPUT,
              input_parallel_shape,
          },
          {
              TensorSlotName::WEIGHT,
              projection_parallel_shape,
          },
          {
              TensorSlotName::BIAS,
              bias_parallel_shape,
          },
      };

      return standard_operator_shard_signature_instance_is_valid(
          /*attrs=*/ComputationGraphOpAttrs{attrs},
          /*incoming_shapes=*/incoming_parallel_shapes,
          /*run_op=*/run_linear,
          /*seed=*/0);
    };

    SUBCASE("data parallelism") {
      ParallelTensorDimDegrees input_dim_degrees = mk_dim_degrees(1, 1, 2, 1);

      CHECK(linear_shard_signature_instance_is_valid(input_dim_degrees));
    }
  }
}
