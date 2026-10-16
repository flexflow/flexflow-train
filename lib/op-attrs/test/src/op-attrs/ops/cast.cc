#include "op-attrs/ops/cast.h"
#include "kernels/accessor.h"
#include "kernels/cast_kernels_cpu.h"
#include "kernels/create_random_filled_accessor.h"
#include "kernels/emulated_parallel_tensor/shard_signature_instance_is_valid.h"
#include "kernels/local_cpu_allocator.h"
#include "op-attrs/parallel_tensor_shape.h"
#include "test/utils/doctest/fmt/expected.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("cast_get_output_shape") {
    CastAttrs attrs = CastAttrs{DataType::DOUBLE};

    TensorShape input = TensorShape{
        TensorDims{FFOrdered{12_p, 16_p}},
        DataType::FLOAT,
    };

    TensorShape result = cast_get_output_shape(attrs, input);

    TensorShape correct = TensorShape{
        TensorDims{FFOrdered{12_p, 16_p}},
        DataType::DOUBLE,
    };

    CHECK(result == correct);
  }

  TEST_CASE("cast_get_output_parallel_dim_degrees") {
    CastAttrs attrs = CastAttrs{DataType::DOUBLE};

    ParallelTensorDimDegrees input = ParallelTensorDimDegrees{
        SumDegree{2_p},
        DiscardCopyDegree{3_p},
        FFOrdered<positive_int>{
            4_p,
            8_p,
        },
    };

    ParallelTensorDimDegrees result =
        cast_get_output_parallel_dim_degrees(attrs, input);

    ParallelTensorDimDegrees correct = input;

    CHECK(result == correct);
  }

  TEST_CASE("cast_get_task_group") {
    Allocator cpu_allocator = create_local_cpu_memory_allocator();

    auto mk_dim_degrees =
        [&](int sum_degree,
            int discard_copy_degree,
            int dim0_shard_degree,
            int dim1_shard_degree,
            int dim2_shard_degree,
            int dim3_shard_degree) -> ParallelTensorDimDegrees {
      return ParallelTensorDimDegrees{
          /*sum_degree=*/SumDegree{positive_int{sum_degree}},
          /*discard_copy_degree=*/
          DiscardCopyDegree{positive_int{discard_copy_degree}},
          /*shard_degrees=*/
          FFOrdered{
              positive_int{dim0_shard_degree},
              positive_int{dim1_shard_degree},
              positive_int{dim2_shard_degree},
              positive_int{dim3_shard_degree},
          },
      };
    };

    auto run_cast = [&](CastAttrs const &attrs,
                        std::map<TensorSlotName, GenericTensorAccessorR> const
                            &incoming_shards)
        -> std::map<TensorSlotName, GenericTensorAccessorR> {
      GenericTensorAccessorR input_shard =
          incoming_shards.at(TensorSlotName::INPUT);
      TensorShape output_shard_shape = cast_get_output_shape(
          attrs, get_tensor_shape_for_accessor_r(input_shard));
      GenericTensorAccessorW output_shard =
          create_random_filled_accessor_w(output_shard_shape, cpu_allocator);

      cast_cpu_forward_kernel(
          /*input=*/input_shard,
          /*output=*/output_shard);

      return std::map<TensorSlotName, GenericTensorAccessorR>{
          {
              TensorSlotName::OUTPUT,
              read_only_accessor_from_write_accessor(output_shard),
          },
      };
    };

    auto cast_shard_signature_instance_is_valid =
        [&](DataType input_data_type,
            DataType output_data_type,
            ParallelTensorDimDegrees const &input_degrees) -> bool {
      TensorShape input_shape = TensorShape{
          TensorDims{
              FFOrdered{
                  9_p,
                  6_p,
                  10_p,
                  4_p,
              },
          },
          input_data_type,
      };

      ParallelTensorShape input_parallel_shape =
          parallel_tensor_shape_from_dim_degrees_and_reduced_shape(
              input_degrees, input_shape);

      CastAttrs attrs = CastAttrs{
          /*dtype=*/output_data_type,
      };

      auto run_op = [&](std::map<TensorSlotName, GenericTensorAccessorR> const
                            &input_shards)
          -> std::map<TensorSlotName, GenericTensorAccessorR> {
        return run_cast(attrs, input_shards);
      };

      std::map<TensorSlotName, ParallelTensorShape> incoming_shapes = {
          {
              TensorSlotName::INPUT,
              input_parallel_shape,
          },
      };

      return standard_operator_shard_signature_instance_is_valid(
          /*attrs=*/ComputationGraphOpAttrs{attrs},
          /*incoming_shapes=*/incoming_shapes,
          /*run_op=*/run_op,
          /*seed=*/0);
    };

    SUBCASE("cast FLOAT to INT32") {
      auto signature_is_valid =
          [&](ParallelTensorDimDegrees const &input) -> bool {
        return cast_shard_signature_instance_is_valid(
            DataType::FLOAT, DataType::INT32, input);
      };

      SUBCASE("shard parallelism") {
        ParallelTensorDimDegrees input_dim_degrees =
            mk_dim_degrees(1, 1, 3, 1, 2, 1);

        CHECK(signature_is_valid(input_dim_degrees));
      }

      SUBCASE("pre-existing sum parallelism") {
        ParallelTensorDimDegrees input_dim_degrees =
            mk_dim_degrees(2, 1, 1, 1, 1, 1);

        // fails due to e.g.,
        // cast(0.4 + 0.4) = 1
        // !=
        // cast(0.4) + cast(0.4) = 0
        CHECK_FALSE(signature_is_valid(input_dim_degrees));
      }

      SUBCASE("pre-existing discard-copy parallelism") {
        ParallelTensorDimDegrees input_dim_degrees =
            mk_dim_degrees(1, 2, 1, 1, 1, 1);

        CHECK(signature_is_valid(input_dim_degrees));
      }
    }

    SUBCASE("cast INT32 to INT64") {
      auto signature_is_valid =
          [&](ParallelTensorDimDegrees const &input) -> bool {
        return cast_shard_signature_instance_is_valid(
            DataType::INT32, DataType::INT64, input);
      };

      SUBCASE("shard parallelism") {
        ParallelTensorDimDegrees input_dim_degrees =
            mk_dim_degrees(1, 1, 3, 1, 2, 1);

        CHECK(signature_is_valid(input_dim_degrees));
      }

      SUBCASE("pre-existing sum parallelism") {
        ParallelTensorDimDegrees input_dim_degrees =
            mk_dim_degrees(2, 1, 1, 1, 1, 1);

        CHECK(signature_is_valid(input_dim_degrees));
      }

      SUBCASE("pre-existing discard-copy parallelism") {
        ParallelTensorDimDegrees input_dim_degrees =
            mk_dim_degrees(1, 2, 1, 1, 1, 1);

        CHECK(signature_is_valid(input_dim_degrees));
      }
    }

    SUBCASE("cast FLOAT to DOUBLE") {
      auto signature_is_valid =
          [&](ParallelTensorDimDegrees const &input) -> bool {
        return cast_shard_signature_instance_is_valid(
            DataType::FLOAT, DataType::DOUBLE, input);
      };

      SUBCASE("shard parallelism") {
        ParallelTensorDimDegrees input_dim_degrees =
            mk_dim_degrees(1, 1, 3, 1, 2, 1);

        CHECK(signature_is_valid(input_dim_degrees));
      }

      SUBCASE("pre-existing sum parallelism") {
        ParallelTensorDimDegrees input_dim_degrees =
            mk_dim_degrees(2, 1, 1, 1, 1, 1);

        CHECK(signature_is_valid(input_dim_degrees));
      }

      SUBCASE("pre-existing discard-copy parallelism") {
        ParallelTensorDimDegrees input_dim_degrees =
            mk_dim_degrees(1, 2, 1, 1, 1, 1);

        CHECK(signature_is_valid(input_dim_degrees));
      }
    }
  }
}
