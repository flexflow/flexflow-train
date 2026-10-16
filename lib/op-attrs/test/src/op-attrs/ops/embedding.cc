#include "op-attrs/ops/embedding.h"
#include "kernels/create_random_filled_accessor.h"
#include "kernels/embedding_kernels_cpu.h"
#include "kernels/emulated_parallel_tensor/shard_signature_instance_is_valid.h"
#include "kernels/local_cpu_allocator.h"
#include "op-attrs/parallel_tensor_shape.h"
#include "test/utils/doctest/fmt/expected.h"
#include "utils/integer_conversions.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("embedding_get_output_shape") {
    TensorShape input_shape = TensorShape{
        TensorDims{
            FFOrdered<positive_int>{
                48_p,
                56_p,
            },
        },
        DataType::INT32,
    };

    TensorShape weight_shape = TensorShape{
        TensorDims{
            FFOrdered<positive_int>{
                128_p,
                1024_p,
            },
        },
        DataType::FLOAT,
    };

    SUBCASE("without aggregation") {
      EmbeddingAttrs attrs = EmbeddingAttrs{
          /*aggr=*/std::nullopt,
      };

      TensorShape result =
          embedding_get_output_shape(attrs, input_shape, weight_shape);

      TensorShape correct = TensorShape{
          TensorDims{
              FFOrdered{
                  48_p,
                  56_p,
                  1024_p,
              },
          },
          DataType::FLOAT,
      };

      CHECK(result == correct);
    }

    SUBCASE("with aggregation") {
      EmbeddingAttrs attrs = EmbeddingAttrs{
          /*aggr=*/AggregateOp::SUM,
      };

      TensorShape result =
          embedding_get_output_shape(attrs, input_shape, weight_shape);

      TensorShape correct = TensorShape{
          TensorDims{
              FFOrdered{
                  48_p,
                  1024_p,
              },
          },
          DataType::FLOAT,
      };

      CHECK(result == correct);
    }
  }

  TEST_CASE("embedding_get_output_parallel_dim_degrees") {

    auto mk_attrs =
        [&](std::optional<AggregateOp> const &aggr) -> EmbeddingAttrs {
      return EmbeddingAttrs{
          /*aggr=*/aggr,
      };
    };

    auto mk_input = [&](int sum_degree,
                        int discard_copy_degree,
                        int shard_degree1,
                        int shard_degree2,
                        int shard_degree3) -> ParallelTensorDimDegrees {
      return ParallelTensorDimDegrees{
          SumDegree{positive_int{sum_degree}},
          DiscardCopyDegree{positive_int{discard_copy_degree}},
          FFOrdered<positive_int>{
              positive_int{shard_degree1},
              positive_int{shard_degree2},
              positive_int{shard_degree3},
          },
      };
    };

    SUBCASE("without aggregation") {
      EmbeddingAttrs attrs = mk_attrs(std::nullopt);

      auto mk_output = [&](int sum_degree,
                           int discard_copy_degree,
                           int shard_degree1,
                           int shard_degree2,
                           int shard_degree3,
                           int shard_degree4) -> ParallelTensorDimDegrees {
        return ParallelTensorDimDegrees{
            SumDegree{positive_int{sum_degree}},
            DiscardCopyDegree{positive_int{discard_copy_degree}},
            FFOrdered<positive_int>{
                positive_int{shard_degree1},
                positive_int{shard_degree2},
                positive_int{shard_degree3},
                positive_int{shard_degree4},
            },
        };
      };

      SUBCASE("data parallelism") {
        ParallelTensorDimDegrees input = mk_input(1, 1, 2, 3, 1);

        ParallelTensorDimDegrees result =
            embedding_get_output_parallel_dim_degrees(attrs, input);
        ParallelTensorDimDegrees correct = mk_output(1, 1, 2, 3, 1, 1);

        CHECK(result == correct);
      }

      SUBCASE("input channel parallelism") {
        ParallelTensorDimDegrees input = mk_input(1, 1, 1, 1, 2);

        ParallelTensorDimDegrees result =
            embedding_get_output_parallel_dim_degrees(attrs, input);
        ParallelTensorDimDegrees correct = mk_output(1, 1, 1, 1, 2, 1);

        CHECK(result == correct);
      }

      SUBCASE("output channel parallelism") {
        ParallelTensorDimDegrees input = mk_input(1, 2, 1, 1, 1);

        ParallelTensorDimDegrees result =
            embedding_get_output_parallel_dim_degrees(attrs, input);
        ParallelTensorDimDegrees correct = mk_output(1, 1, 1, 1, 1, 2);

        CHECK(result == correct);
      }
    }

    SUBCASE("sum aggregation") {
      EmbeddingAttrs attrs = mk_attrs(AggregateOp::SUM);

      auto mk_output = [&](int sum_degree,
                           int discard_copy_degree,
                           int shard_degree1,
                           int shard_degree2,
                           int shard_degree3) -> ParallelTensorDimDegrees {
        return ParallelTensorDimDegrees{
            SumDegree{positive_int{sum_degree}},
            DiscardCopyDegree{positive_int{discard_copy_degree}},
            FFOrdered<positive_int>{
                positive_int{shard_degree1},
                positive_int{shard_degree2},
                positive_int{shard_degree3},
            },
        };
      };

      SUBCASE("data parallelism") {
        ParallelTensorDimDegrees input = mk_input(1, 1, 2, 3, 1);

        ParallelTensorDimDegrees result =
            embedding_get_output_parallel_dim_degrees(attrs, input);
        ParallelTensorDimDegrees correct = mk_output(1, 1, 2, 3, 1);

        CHECK(result == correct);
      }

      SUBCASE("input channel parallelism") {
        ParallelTensorDimDegrees input = mk_input(1, 1, 1, 1, 2);

        ParallelTensorDimDegrees result =
            embedding_get_output_parallel_dim_degrees(attrs, input);
        ParallelTensorDimDegrees correct = mk_output(2, 1, 1, 1, 1);

        CHECK(result == correct);
      }

      SUBCASE("output channel parallelism") {
        ParallelTensorDimDegrees input = mk_input(1, 2, 1, 1, 1);

        ParallelTensorDimDegrees result =
            embedding_get_output_parallel_dim_degrees(attrs, input);
        ParallelTensorDimDegrees correct = mk_output(1, 1, 1, 1, 2);

        CHECK(result == correct);
      }
    }

    SUBCASE("avg aggregation") {
      EmbeddingAttrs attrs = mk_attrs(AggregateOp::AVG);

      auto mk_output = [&](int sum_degree,
                           int discard_copy_degree,
                           int shard_degree1,
                           int shard_degree2,
                           int shard_degree3) -> ParallelTensorDimDegrees {
        return ParallelTensorDimDegrees{
            SumDegree{positive_int{sum_degree}},
            DiscardCopyDegree{positive_int{discard_copy_degree}},
            FFOrdered<positive_int>{
                positive_int{shard_degree1},
                positive_int{shard_degree2},
                positive_int{shard_degree3},
            },
        };
      };

      SUBCASE("data parallelism") {
        ParallelTensorDimDegrees input = mk_input(1, 1, 2, 3, 1);

        ParallelTensorDimDegrees result =
            embedding_get_output_parallel_dim_degrees(attrs, input);
        ParallelTensorDimDegrees correct = mk_output(1, 1, 2, 3, 1);

        CHECK(result == correct);
      }

      SUBCASE("input channel parallelism") {
        ParallelTensorDimDegrees input = mk_input(1, 1, 1, 1, 2);

        CHECK_THROWS(embedding_get_output_parallel_dim_degrees(attrs, input));
      }

      SUBCASE("output channel parallelism") {
        ParallelTensorDimDegrees input = mk_input(1, 2, 1, 1, 1);

        ParallelTensorDimDegrees result =
            embedding_get_output_parallel_dim_degrees(attrs, input);
        ParallelTensorDimDegrees correct = mk_output(1, 1, 1, 1, 2);

        CHECK(result == correct);
      }
    }
  }

  TEST_CASE("embedding_get_weights_parallel_dim_degrees") {
    auto mk_attrs =
        [&](std::optional<AggregateOp> const &aggr) -> EmbeddingAttrs {
      return EmbeddingAttrs{
          /*aggr=*/aggr,
      };
    };

    auto mk_input = [&](int sum_degree,
                        int discard_copy_degree,
                        int shard_degree1,
                        int shard_degree2,
                        int shard_degree3) -> ParallelTensorDimDegrees {
      return ParallelTensorDimDegrees{
          SumDegree{positive_int{sum_degree}},
          DiscardCopyDegree{positive_int{discard_copy_degree}},
          FFOrdered<positive_int>{
              positive_int{shard_degree1},
              positive_int{shard_degree2},
              positive_int{shard_degree3},
          },
      };
    };

    auto mk_weights = [&](int sum_degree,
                          int discard_copy_degree,
                          int shard_degree1,
                          int shard_degree2) -> ParallelTensorDimDegrees {
      return ParallelTensorDimDegrees{
          SumDegree{positive_int{sum_degree}},
          DiscardCopyDegree{positive_int{discard_copy_degree}},
          FFOrdered<positive_int>{
              positive_int{shard_degree1},
              positive_int{shard_degree2},
          },
      };
    };

    SUBCASE("without aggregation") {
      EmbeddingAttrs attrs = mk_attrs(std::nullopt);

      SUBCASE("data parallelism") {
        ParallelTensorDimDegrees input = mk_input(1, 1, 2, 3, 1);

        ParallelTensorDimDegrees result =
            embedding_get_weights_parallel_dim_degrees(attrs, input);
        ParallelTensorDimDegrees correct = mk_weights(1, 6, 1, 1);

        CHECK(result == correct);
      }

      SUBCASE("input channel parallelism") {
        ParallelTensorDimDegrees input = mk_input(1, 1, 1, 1, 2);

        ParallelTensorDimDegrees result =
            embedding_get_weights_parallel_dim_degrees(attrs, input);
        ParallelTensorDimDegrees correct = mk_weights(1, 2, 1, 1);

        CHECK(result == correct);
      }

      SUBCASE("output channel parallelism") {
        ParallelTensorDimDegrees input = mk_input(1, 2, 1, 1, 1);

        ParallelTensorDimDegrees result =
            embedding_get_weights_parallel_dim_degrees(attrs, input);
        ParallelTensorDimDegrees correct = mk_weights(1, 1, 1, 2);

        CHECK(result == correct);
      }
    }

    SUBCASE("sum aggregation") {
      EmbeddingAttrs attrs = mk_attrs(AggregateOp::SUM);

      SUBCASE("data parallelism") {
        ParallelTensorDimDegrees input = mk_input(1, 1, 2, 3, 1);

        ParallelTensorDimDegrees result =
            embedding_get_weights_parallel_dim_degrees(attrs, input);
        ParallelTensorDimDegrees correct = mk_weights(1, 6, 1, 1);

        CHECK(result == correct);
      }

      SUBCASE("input channel parallelism") {
        ParallelTensorDimDegrees input = mk_input(1, 1, 1, 1, 2);

        ParallelTensorDimDegrees result =
            embedding_get_weights_parallel_dim_degrees(attrs, input);
        ParallelTensorDimDegrees correct = mk_weights(1, 2, 1, 1);

        CHECK(result == correct);
      }

      SUBCASE("output channel parallelism") {
        ParallelTensorDimDegrees input = mk_input(1, 2, 1, 1, 1);

        ParallelTensorDimDegrees result =
            embedding_get_weights_parallel_dim_degrees(attrs, input);
        ParallelTensorDimDegrees correct = mk_weights(1, 1, 1, 2);

        CHECK(result == correct);
      }
    }

    SUBCASE("avg aggregation") {
      EmbeddingAttrs attrs = mk_attrs(AggregateOp::AVG);

      SUBCASE("data parallelism") {
        ParallelTensorDimDegrees input = mk_input(1, 1, 2, 3, 1);

        ParallelTensorDimDegrees result =
            embedding_get_weights_parallel_dim_degrees(attrs, input);
        ParallelTensorDimDegrees correct = mk_weights(1, 6, 1, 1);

        CHECK(result == correct);
      }

      SUBCASE("input channel parallelism") {
        ParallelTensorDimDegrees input = mk_input(1, 1, 1, 1, 2);

        CHECK_THROWS(embedding_get_weights_parallel_dim_degrees(attrs, input));
      }

      SUBCASE("output channel parallelism") {
        ParallelTensorDimDegrees input = mk_input(1, 2, 1, 1, 1);

        ParallelTensorDimDegrees result =
            embedding_get_weights_parallel_dim_degrees(attrs, input);
        ParallelTensorDimDegrees correct = mk_weights(1, 1, 1, 2);

        CHECK(result == correct);
      }
    }
  }

  TEST_CASE("embedding_get_task_group") {
    Allocator cpu_allocator = create_local_cpu_memory_allocator();

    TensorShape input_shape = TensorShape{
        TensorDims{
            FFOrdered{
                6_p,
                4_p,
            },
        },
        DataType::INT32,
    };

    TensorShape weight_shape = TensorShape{
        TensorDims{
            FFOrdered{
                100_p,
                10_p,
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

    auto run_embedding =
        [&](EmbeddingAttrs const &attrs,
            std::map<TensorSlotName, GenericTensorAccessorR> const
                &incoming_shards)
        -> std::map<TensorSlotName, GenericTensorAccessorR> {
      GenericTensorAccessorR input_shard =
          incoming_shards.at(TensorSlotName::INPUT);
      GenericTensorAccessorR weight_shard =
          incoming_shards.at(TensorSlotName::WEIGHT);

      TensorShape output_shard_shape = embedding_get_output_shape(
          attrs,
          get_tensor_shape_for_accessor_r(input_shard),
          get_tensor_shape_for_accessor_r(weight_shard));
      GenericTensorAccessorW output_shard =
          create_random_filled_accessor_w(output_shard_shape, cpu_allocator);

      embedding_cpu_forward_kernel(
          /*input=*/input_shard,
          /*output=*/output_shard,
          /*weight=*/weight_shard,
          /*aggr=*/attrs.aggr);

      return std::map<TensorSlotName, GenericTensorAccessorR>{
          {
              TensorSlotName::OUTPUT,
              read_only_accessor_from_write_accessor(output_shard),
          },
      };
    };

    auto embedding_shard_signature_instance_is_valid =
        [&](EmbeddingAttrs const &attrs,
            ParallelTensorDimDegrees const &input_degrees) -> bool {
      ParallelTensorShape input_parallel_shape =
          parallel_tensor_shape_from_dim_degrees_and_reduced_shape(
              input_degrees, input_shape);

      ParallelTensorDimDegrees weight_degrees =
          embedding_get_weights_parallel_dim_degrees(attrs, input_degrees);

      ParallelTensorShape weights_parallel_shape =
          parallel_tensor_shape_from_dim_degrees_and_reduced_shape(
              weight_degrees, weight_shape);

      std::map<TensorSlotName, ParallelTensorShape> incoming_parallel_shapes = {
          {
              TensorSlotName::INPUT,
              input_parallel_shape,
          },
          {
              TensorSlotName::WEIGHT,
              weights_parallel_shape,
          },
      };

      auto run_op = [&](std::map<TensorSlotName, GenericTensorAccessorR> const
                            &incoming_shards)
          -> std::map<TensorSlotName, GenericTensorAccessorR> {
        return run_embedding(attrs, incoming_shards);
      };

      return standard_operator_shard_signature_instance_is_valid(
          /*attrs=*/ComputationGraphOpAttrs{attrs},
          /*incoming_shapes=*/incoming_parallel_shapes,
          /*run_op=*/run_op,
          /*seed=*/0);
    };

    auto mk_attrs =
        [&](std::optional<AggregateOp> const &aggr) -> EmbeddingAttrs {
      return EmbeddingAttrs{
          /*aggr=*/std::nullopt,
      };
    };

    SUBCASE("without aggregation") {
      EmbeddingAttrs attrs = mk_attrs(/*aggr=*/std::nullopt);

      SUBCASE("data parallelism") {
        ParallelTensorDimDegrees input_dim_degrees = mk_dim_degrees(1, 1, 2, 1);

        CHECK(embedding_shard_signature_instance_is_valid(attrs,
                                                          input_dim_degrees));
      }

      SUBCASE("input channel parallelism") {
        ParallelTensorDimDegrees input_dim_degrees = mk_dim_degrees(1, 1, 1, 2);

        CHECK(embedding_shard_signature_instance_is_valid(attrs,
                                                          input_dim_degrees));
      }

      SUBCASE("output channel parallelism") {
        ParallelTensorDimDegrees input_dim_degrees = mk_dim_degrees(1, 2, 1, 1);

        CHECK(embedding_shard_signature_instance_is_valid(attrs,
                                                          input_dim_degrees));
      }
    }

    SUBCASE("sum aggregation") {
      EmbeddingAttrs attrs = mk_attrs(/*aggr=*/AggregateOp::SUM);

      SUBCASE("data parallelism") {
        ParallelTensorDimDegrees input_dim_degrees = mk_dim_degrees(1, 1, 2, 1);

        CHECK(embedding_shard_signature_instance_is_valid(attrs,
                                                          input_dim_degrees));
      }

      SUBCASE("input channel parallelism") {
        ParallelTensorDimDegrees input_dim_degrees = mk_dim_degrees(1, 1, 1, 2);

        CHECK(embedding_shard_signature_instance_is_valid(attrs,
                                                          input_dim_degrees));
      }

      SUBCASE("output channel parallelism") {
        ParallelTensorDimDegrees input_dim_degrees = mk_dim_degrees(1, 2, 1, 1);

        CHECK(embedding_shard_signature_instance_is_valid(attrs,
                                                          input_dim_degrees));
      }
    }

    SUBCASE("avg aggregation") {
      EmbeddingAttrs attrs = mk_attrs(/*aggr=*/AggregateOp::AVG);

      SUBCASE("data parallelism") {
        ParallelTensorDimDegrees input_dim_degrees = mk_dim_degrees(1, 1, 2, 1);

        CHECK(embedding_shard_signature_instance_is_valid(attrs,
                                                          input_dim_degrees));
      }

      SUBCASE("output channel parallelism") {
        ParallelTensorDimDegrees input_dim_degrees = mk_dim_degrees(1, 2, 1, 1);

        CHECK(embedding_shard_signature_instance_is_valid(attrs,
                                                          input_dim_degrees));
      }
    }
  }
}
