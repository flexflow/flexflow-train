#include "op-attrs/ops/layer_norm.h"
#include "kernels/accessor.h"
#include "kernels/create_zero_filled_accessor.h"
#include "kernels/emulated_parallel_tensor/shard_signature_instance_is_valid.h"
#include "kernels/layer_norm_kernels_cpu.h"
#include "kernels/local_cpu_allocator.h"
#include "op-attrs/parallel_tensor_shape.h"
#include "utils/expected.h"
#include "utils/fmt/expected.h"
#include "utils/fmt/optional.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

static LayerNormAttrs mk_attrs(bool elementwise_affine) {
  return LayerNormAttrs{
      /*axes=*/{ff_dim_t{1_n}, ff_dim_t{3_n}},
      /*elementwise_affine=*/elementwise_affine,
      /*eps=*/0.1,
  };
}

template <typename... Args>
static ParallelTensorDimDegrees
    mk_degrees(int o_sum, int o_discard, Args... o_shards) {
  return ParallelTensorDimDegrees{
      SumDegree{positive_int{o_sum}},
      DiscardCopyDegree{positive_int{o_discard}},
      FFOrdered<positive_int>{positive_int{o_shards}...},
  };
}

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("get_layer_norm_incoming_tensor_roles") {
    auto make_attrs = [](bool elementwise_affine) {
      return LayerNormAttrs{
          /*axes=*/{ff_dim_t{0_n}, ff_dim_t{2_n}},
          elementwise_affine,
          /*eps=*/1.0,
      };
    };

    SUBCASE("elementwise_affine = true") {
      LayerNormAttrs attrs = make_attrs(/*elementwise_affine=*/true);

      std::map<TensorSlotName, IncomingTensorRole> result =
          get_layer_norm_incoming_tensor_roles(attrs);
      std::map<TensorSlotName, IncomingTensorRole> correct = {
          {
              TensorSlotName::INPUT,
              IncomingTensorRole::INPUT,
          },
          {
              TensorSlotName::GAMMA,
              IncomingTensorRole::WEIGHT,
          },
          {
              TensorSlotName::BETA,
              IncomingTensorRole::WEIGHT,
          },
      };

      CHECK(result == correct);
    }

    SUBCASE("elementwise_affine = false") {
      LayerNormAttrs attrs = make_attrs(/*elementwise_affine=*/false);

      std::map<TensorSlotName, IncomingTensorRole> result =
          get_layer_norm_incoming_tensor_roles(attrs);
      std::map<TensorSlotName, IncomingTensorRole> correct = {
          {
              TensorSlotName::INPUT,
              IncomingTensorRole::INPUT,
          },
      };

      CHECK(result == correct);
    }
  }

  TEST_CASE("layer_norm_get_output_shape") {
    TensorShape input = TensorShape{
        TensorDims{
            FFOrdered<positive_int>{
                12_p,
                8_p,
                13_p,
                10_p,
            },
        },
        DataType::FLOAT,
    };

    SUBCASE("elementwise_affine = true") {
      LayerNormAttrs attrs = mk_attrs(true);

      TensorShape result = layer_norm_get_output_shape(attrs, input);
      TensorShape correct = input;

      CHECK(result == correct);
    }

    SUBCASE("elementwise_affine = false") {
      LayerNormAttrs attrs = mk_attrs(false);

      TensorShape result = layer_norm_get_output_shape(attrs, input);
      TensorShape correct = input;

      CHECK(result == correct);
    }
  }

  TEST_CASE("layer_norm_get_gamma_weights_shape") {
    TensorShape input = TensorShape{
        TensorDims{
            FFOrdered<positive_int>{
                12_p,
                8_p,
                13_p,
                10_p,
            },
        },
        DataType::FLOAT,
    };

    SUBCASE("elementwise_affine = true") {
      LayerNormAttrs attrs = mk_attrs(true);

      TensorShape result = layer_norm_get_gamma_weights_shape(attrs, input);
      TensorShape correct = TensorShape{
          TensorDims{
              FFOrdered<positive_int>{
                  8_p,
                  10_p,
              },
          },
          DataType::FLOAT,
      };

      CHECK(result == correct);
    }

    SUBCASE("elementwise_affine = false") {
      LayerNormAttrs attrs = mk_attrs(false);

      CHECK_THROWS(layer_norm_get_gamma_weights_shape(attrs, input));
    }
  }

  TEST_CASE("layer_norm_get_beta_weights_shape") {
    TensorShape input = TensorShape{
        TensorDims{
            FFOrdered<positive_int>{
                12_p,
                8_p,
                13_p,
                10_p,
            },
        },
        DataType::FLOAT,
    };

    SUBCASE("elementwise_affine = true") {
      LayerNormAttrs attrs = mk_attrs(true);

      TensorShape result = layer_norm_get_beta_weights_shape(attrs, input);
      TensorShape correct = TensorShape{
          TensorDims{
              FFOrdered<positive_int>{
                  8_p,
                  10_p,
              },
          },
          DataType::FLOAT,
      };

      CHECK(result == correct);
    }

    SUBCASE("elementwise_affine = false") {
      LayerNormAttrs attrs = mk_attrs(false);

      CHECK_THROWS(layer_norm_get_beta_weights_shape(attrs, input));
    }
  }

  TEST_CASE("layer_norm_get_output_parallel_dim_degrees") {
    LayerNormAttrs affine_true_attrs = mk_attrs(true);
    LayerNormAttrs affine_false_attrs = mk_attrs(false);

    SUBCASE("preexisting sum parallelism") {
      ParallelTensorDimDegrees input = mk_degrees(3, 1, 1, 1, 1, 1);

      SUBCASE("elementwise_affine = true") {
        CHECK_THROWS(layer_norm_get_output_parallel_dim_degrees(
            affine_true_attrs, input));
      }

      SUBCASE("elementwise_affine = false") {
        CHECK_THROWS(layer_norm_get_output_parallel_dim_degrees(
            affine_false_attrs, input));
      }
    }

    SUBCASE("preexisting discard copy parallelism") {
      ParallelTensorDimDegrees input = mk_degrees(1, 3, 1, 1, 1, 1);

      SUBCASE("elementwise_affine = true") {
        ParallelTensorDimDegrees result =
            layer_norm_get_output_parallel_dim_degrees(affine_true_attrs,
                                                       input);

        ParallelTensorDimDegrees correct = mk_degrees(3, 1, 1, 1, 1, 1);

        CHECK(result == correct);
      }

      SUBCASE("elementwise_affine = false") {
        ParallelTensorDimDegrees result =
            layer_norm_get_output_parallel_dim_degrees(affine_false_attrs,
                                                       input);

        ParallelTensorDimDegrees correct = mk_degrees(3, 1, 1, 1, 1, 1);

        CHECK(result == correct);
      }
    }

    SUBCASE("shard parallelism in norm axes") {
      ParallelTensorDimDegrees input = mk_degrees(1, 1, 1, 2, 1, 1);

      SUBCASE("elementwise_affine = true") {
        CHECK_THROWS(layer_norm_get_output_parallel_dim_degrees(
            affine_true_attrs, input));
      }

      SUBCASE("elementwise_affine = false") {
        CHECK_THROWS(layer_norm_get_output_parallel_dim_degrees(
            affine_false_attrs, input));
      }
    }

    SUBCASE("shard parallelism not in norm axes") {
      ParallelTensorDimDegrees input = mk_degrees(1, 1, 2, 1, 1, 1);

      SUBCASE("elementwise_affine = true") {
        ParallelTensorDimDegrees result =
            layer_norm_get_output_parallel_dim_degrees(affine_true_attrs,
                                                       input);

        ParallelTensorDimDegrees correct = input;

        CHECK(result == correct);
      }

      SUBCASE("elementwise_affine = false") {
        ParallelTensorDimDegrees result =
            layer_norm_get_output_parallel_dim_degrees(affine_false_attrs,
                                                       input);

        ParallelTensorDimDegrees correct = input;

        CHECK(result == correct);
      }
    }

    SUBCASE("hybrid parallelism") {
      ParallelTensorDimDegrees input = mk_degrees(1, 5, 7, 1, 2, 1);

      SUBCASE("elementwise_affine = true") {
        ParallelTensorDimDegrees result =
            layer_norm_get_output_parallel_dim_degrees(affine_true_attrs,
                                                       input);

        ParallelTensorDimDegrees correct = mk_degrees(5, 1, 7, 1, 2, 1);

        CHECK(result == correct);
      }

      SUBCASE("elementwise_affine = false") {
        ParallelTensorDimDegrees result =
            layer_norm_get_output_parallel_dim_degrees(affine_false_attrs,
                                                       input);

        ParallelTensorDimDegrees correct = mk_degrees(5, 1, 7, 1, 2, 1);

        CHECK(result == correct);
      }
    }
  }

  TEST_CASE("layer_norm_get_gamma_weights_parallel_dim_degrees") {
    LayerNormAttrs affine_true_attrs = mk_attrs(true);
    LayerNormAttrs affine_false_attrs = mk_attrs(false);

    SUBCASE("preexisting sum parallelism") {
      ParallelTensorDimDegrees input = mk_degrees(3, 1, 1, 1, 1, 1);

      SUBCASE("elementwise_affine = true") {
        CHECK_THROWS(layer_norm_get_gamma_weights_parallel_dim_degrees(
            affine_true_attrs, input));
      }

      SUBCASE("elementwise_affine = false") {
        CHECK_THROWS(layer_norm_get_gamma_weights_parallel_dim_degrees(
            affine_false_attrs, input));
      }
    }

    SUBCASE("preexisting discard copy parallelism") {
      ParallelTensorDimDegrees input = mk_degrees(1, 3, 1, 1, 1, 1);

      SUBCASE("elementwise_affine = true") {
        ParallelTensorDimDegrees result =
            layer_norm_get_gamma_weights_parallel_dim_degrees(affine_true_attrs,
                                                              input);

        ParallelTensorDimDegrees correct = mk_degrees(3, 1, 1, 1);

        CHECK(result == correct);
      }

      SUBCASE("elementwise_affine = false") {
        CHECK_THROWS(layer_norm_get_gamma_weights_parallel_dim_degrees(
            affine_false_attrs, input));
      }
    }

    SUBCASE("shard parallelism in norm axes") {
      ParallelTensorDimDegrees input = mk_degrees(1, 1, 1, 2, 1, 1);

      SUBCASE("elementwise_affine = true") {
        CHECK_THROWS(layer_norm_get_gamma_weights_parallel_dim_degrees(
            affine_true_attrs, input));
      }

      SUBCASE("elementwise_affine = false") {
        CHECK_THROWS(layer_norm_get_gamma_weights_parallel_dim_degrees(
            affine_false_attrs, input));
      }
    }

    SUBCASE("shard parallelism not in norm axes") {
      ParallelTensorDimDegrees input = mk_degrees(1, 1, 2, 1, 1, 1);

      SUBCASE("elementwise_affine = true") {
        ParallelTensorDimDegrees result =
            layer_norm_get_gamma_weights_parallel_dim_degrees(affine_true_attrs,
                                                              input);

        ParallelTensorDimDegrees correct = mk_degrees(1, 2, 1, 1);

        CHECK(result == correct);
      }

      SUBCASE("elementwise_affine = false") {
        CHECK_THROWS(layer_norm_get_gamma_weights_parallel_dim_degrees(
            affine_false_attrs, input));
      }
    }

    SUBCASE("hybrid parallelism") {
      ParallelTensorDimDegrees input = mk_degrees(1, 5, 7, 1, 2, 1);

      SUBCASE("elementwise_affine = true") {
        ParallelTensorDimDegrees result =
            layer_norm_get_gamma_weights_parallel_dim_degrees(affine_true_attrs,
                                                              input);

        ParallelTensorDimDegrees correct = mk_degrees(5, 7 * 2, 1, 1);

        CHECK(result == correct);
      }

      SUBCASE("elementwise_affine = false") {
        CHECK_THROWS(layer_norm_get_gamma_weights_parallel_dim_degrees(
            affine_false_attrs, input));
      }
    }
  }

  TEST_CASE("layer_norm_get_beta_weights_parallel_dim_degrees") {
    LayerNormAttrs affine_true_attrs = mk_attrs(true);
    LayerNormAttrs affine_false_attrs = mk_attrs(false);

    SUBCASE("preexisting sum parallelism") {
      ParallelTensorDimDegrees input = mk_degrees(3, 1, 1, 1, 1, 1);

      SUBCASE("elementwise_affine = true") {
        CHECK_THROWS(layer_norm_get_beta_weights_parallel_dim_degrees(
            affine_true_attrs, input));
      }

      SUBCASE("elementwise_affine = false") {
        CHECK_THROWS(layer_norm_get_beta_weights_parallel_dim_degrees(
            affine_false_attrs, input));
      }
    }

    SUBCASE("preexisting discard copy parallelism") {
      ParallelTensorDimDegrees input = mk_degrees(1, 3, 1, 1, 1, 1);

      SUBCASE("elementwise_affine = true") {
        ParallelTensorDimDegrees result =
            layer_norm_get_beta_weights_parallel_dim_degrees(affine_true_attrs,
                                                             input);

        ParallelTensorDimDegrees correct = mk_degrees(3, 1, 1, 1);

        CHECK(result == correct);
      }

      SUBCASE("elementwise_affine = false") {
        CHECK_THROWS(layer_norm_get_beta_weights_parallel_dim_degrees(
            affine_false_attrs, input));
      }
    }

    SUBCASE("shard parallelism in norm axes") {
      ParallelTensorDimDegrees input = mk_degrees(1, 1, 1, 2, 1, 1);

      SUBCASE("elementwise_affine = true") {
        CHECK_THROWS(layer_norm_get_beta_weights_parallel_dim_degrees(
            affine_true_attrs, input));
      }

      SUBCASE("elementwise_affine = false") {
        CHECK_THROWS(layer_norm_get_beta_weights_parallel_dim_degrees(
            affine_false_attrs, input));
      }
    }

    SUBCASE("shard parallelism not in norm axes") {
      ParallelTensorDimDegrees input = mk_degrees(1, 1, 2, 1, 1, 1);

      SUBCASE("elementwise_affine = true") {
        ParallelTensorDimDegrees result =
            layer_norm_get_beta_weights_parallel_dim_degrees(affine_true_attrs,
                                                             input);

        ParallelTensorDimDegrees correct = mk_degrees(1, 2, 1, 1);

        CHECK(result == correct);
      }

      SUBCASE("elementwise_affine = false") {
        CHECK_THROWS(layer_norm_get_beta_weights_parallel_dim_degrees(
            affine_false_attrs, input));
      }
    }

    SUBCASE("hybrid parallelism") {
      ParallelTensorDimDegrees input = mk_degrees(1, 5, 7, 1, 2, 1);

      SUBCASE("elementwise_affine = true") {
        ParallelTensorDimDegrees result =
            layer_norm_get_beta_weights_parallel_dim_degrees(affine_true_attrs,
                                                             input);

        ParallelTensorDimDegrees correct = mk_degrees(5, 7 * 2, 1, 1);

        CHECK(result == correct);
      }

      SUBCASE("elementwise_affine = false") {
        CHECK_THROWS(layer_norm_get_beta_weights_parallel_dim_degrees(
            affine_false_attrs, input));
      }
    }
  }

  TEST_CASE("layer_norm_get_task_group") {
    Allocator cpu_allocator = create_local_cpu_memory_allocator();

    TensorShape input_shape = TensorShape{
        TensorDims{
            FFOrdered{
                6_p,
                4_p,
                5_p,
            },
        },
        DataType::FLOAT,
    };

    auto mk_dim_degrees =
        [&](int sum_degree,
            int discard_copy_degree,
            int dim0_shard_degree,
            int dim1_shard_degree,
            int dim2_shard_degree) -> ParallelTensorDimDegrees {
      return ParallelTensorDimDegrees{
          /*sum_degree=*/SumDegree{positive_int{sum_degree}},
          /*discard_copy_degree=*/
          DiscardCopyDegree{positive_int{discard_copy_degree}},
          /*shard_degrees=*/
          FFOrdered{
              positive_int{dim0_shard_degree},
              positive_int{dim1_shard_degree},
              positive_int{dim2_shard_degree},
          },
      };
    };

    auto run_layer_norm =
        [&](LayerNormAttrs const &attrs,
            std::map<TensorSlotName, GenericTensorAccessorR> const
                &incoming_shards)
        -> std::map<TensorSlotName, GenericTensorAccessorR> {
      GenericTensorAccessorR input_shard =
          incoming_shards.at(TensorSlotName::INPUT);
      TensorShape output_shard_shape = layer_norm_get_output_shape(
          attrs, get_tensor_shape_for_accessor_r(input_shard));
      GenericTensorAccessorW output_shard =
          create_zero_filled_accessor_w(output_shard_shape, cpu_allocator);

      layer_norm_cpu_forward_kernel(
          /*attrs=*/attrs,
          /*input=*/input_shard,
          /*output=*/output_shard,
          /*gamma=*/try_at(incoming_shards, TensorSlotName::GAMMA),
          /*beta=*/try_at(incoming_shards, TensorSlotName::BETA));

      return std::map<TensorSlotName, GenericTensorAccessorR>{
          {
              TensorSlotName::OUTPUT,
              read_only_accessor_from_write_accessor(output_shard),
          },
      };
    };

    auto layer_norm_shard_signature_instance_is_valid =
        [&](LayerNormAttrs const &attrs,
            ParallelTensorDimDegrees const &input_degrees) -> bool {
      ParallelTensorShape input_parallel_shape =
          parallel_tensor_shape_from_dim_degrees_and_reduced_shape(
              input_degrees, input_shape);

      std::map<TensorSlotName, ParallelTensorShape> incoming_shapes = {
          {
              TensorSlotName::INPUT,
              input_parallel_shape,
          },
      };

      if (attrs.elementwise_affine) {
        ParallelTensorShape gamma_weights_parallel_shape =
            parallel_tensor_shape_from_dim_degrees_and_reduced_shape(
                layer_norm_get_gamma_weights_parallel_dim_degrees(
                    attrs, input_degrees),
                layer_norm_get_gamma_weights_shape(attrs, input_shape));

        incoming_shapes.insert(
            {TensorSlotName::GAMMA, gamma_weights_parallel_shape});

        ParallelTensorShape beta_weights_parallel_shape =
            parallel_tensor_shape_from_dim_degrees_and_reduced_shape(
                layer_norm_get_beta_weights_parallel_dim_degrees(attrs,
                                                                 input_degrees),
                layer_norm_get_beta_weights_shape(attrs, input_shape));

        incoming_shapes.insert(
            {TensorSlotName::BETA, beta_weights_parallel_shape});
      }

      return standard_operator_shard_signature_instance_is_valid(
          /*attrs=*/ComputationGraphOpAttrs{attrs},
          /*incoming_shapes=*/incoming_shapes,
          /*run_op=*/
          [&](std::map<TensorSlotName, GenericTensorAccessorR> const
                  &incoming_shards)
              -> std::map<TensorSlotName, GenericTensorAccessorR> {
            return run_layer_norm(attrs, incoming_shards);
          },
          /*seed=*/0);
    };

    SUBCASE("elementwise_affine = true") {
      LayerNormAttrs attrs = LayerNormAttrs{
          /*axes=*/std::set<ff_dim_t>{
              ff_dim_t{1_n},
              ff_dim_t{2_n},
          },
          /*elementwise_affine=*/true,
          /*eps=*/1.0f,
      };

      SUBCASE("data parallelism") {
        ParallelTensorDimDegrees input_dim_degrees =
            mk_dim_degrees(1, 1, 2, 1, 1);

        CHECK(layer_norm_shard_signature_instance_is_valid(attrs,
                                                           input_dim_degrees));
      }
    }

    SUBCASE("elementwise_affine = false") {
      LayerNormAttrs attrs = LayerNormAttrs{
          /*axes=*/std::set<ff_dim_t>{
              ff_dim_t{1_n},
              ff_dim_t{2_n},
          },
          /*elementwise_affine=*/false,
          /*eps=*/1.0f,
      };

      SUBCASE("data parallelism") {
        ParallelTensorDimDegrees input_dim_degrees =
            mk_dim_degrees(1, 1, 2, 1, 1);

        CHECK(layer_norm_shard_signature_instance_is_valid(attrs,
                                                           input_dim_degrees));
      }
    }
  }
}
