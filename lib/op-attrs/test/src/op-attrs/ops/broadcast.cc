#include "op-attrs/ops/broadcast.h"
#include "kernels/accessor.h"
#include "kernels/broadcast_kernels_cpu.h"
#include "kernels/create_zero_filled_accessor.h"
#include "kernels/emulated_parallel_tensor/shard_signature_instance_is_valid.h"
#include "kernels/local_cpu_allocator.h"
#include "op-attrs/parallel_tensor_shape.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

static ParallelTensorDimDegrees mk_2d_degrees(int sum_degree,
                                              int discard_copy_degree,
                                              int shard_degree1,
                                              int shard_degree2) {
  return ParallelTensorDimDegrees{
      /*sum_degree=*/SumDegree{positive_int{sum_degree}},
      /*discard_copy_degree=*/
      DiscardCopyDegree{positive_int{discard_copy_degree}},
      /*shard_degrees=*/
      FFOrdered<positive_int>{
          positive_int{shard_degree1},
          positive_int{shard_degree2},
      },
  };
};

static ParallelTensorDimDegrees mk_4d_degrees(int sum_degree,
                                              int discard_copy_degree,
                                              int shard_degree1,
                                              int shard_degree2,
                                              int shard_degree3,
                                              int shard_degree4) {
  return ParallelTensorDimDegrees{
      /*sum_degree=*/SumDegree{positive_int{sum_degree}},
      /*discard_copy_degree=*/
      DiscardCopyDegree{positive_int{discard_copy_degree}},
      /*shard_degrees=*/
      FFOrdered<positive_int>{
          positive_int{shard_degree1},
          positive_int{shard_degree2},
          positive_int{shard_degree3},
          positive_int{shard_degree4},
      },
  };
};

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("broadcast_get_output_shape") {
    BroadcastAttrs attrs = BroadcastAttrs{
        /*dimension_scaling_factors=*/FFOrdered<positive_int>{
            4_p,
            1_p,
            1_p,
            2_p,
        },
    };

    TensorShape input_shape = TensorShape{
        TensorDims{
            FFOrdered<positive_int>{
                3_p,
                1_p,
            },
        },
        DataType::FLOAT,
    };

    TensorShape result = broadcast_get_output_shape(attrs, input_shape);
    TensorShape correct = TensorShape{
        TensorDims{
            FFOrdered<positive_int>{
                4_p,
                1_p,
                3_p,
                2_p,
            },
        },
        DataType::FLOAT,
    };

    CHECK(result == correct);
  }

  TEST_CASE("broadcast_get_output_parallel_dim_degrees") {
    BroadcastAttrs attrs = BroadcastAttrs{
        /*dimension_scaling_factors=*/FFOrdered<positive_int>{
            4_p,
            1_p,
            1_p,
            2_p,
        },
    };

    SUBCASE("pre-existing shard parallelism in unmodified dimension") {
      ParallelTensorDimDegrees input_degrees = mk_2d_degrees(1, 1, 3, 1);

      ParallelTensorDimDegrees result =
          broadcast_get_output_parallel_dim_degrees(attrs, input_degrees);
      ParallelTensorDimDegrees correct = mk_4d_degrees(1, 1, 1, 1, 3, 1);

      CHECK(result == correct);
    }

    SUBCASE("pre-existing sum parallelism") {
      ParallelTensorDimDegrees input_degrees = mk_2d_degrees(4, 1, 1, 1);

      ParallelTensorDimDegrees result =
          broadcast_get_output_parallel_dim_degrees(attrs, input_degrees);
      ParallelTensorDimDegrees correct = mk_4d_degrees(4, 1, 1, 1, 1, 1);

      CHECK(result == correct);
    }

    SUBCASE("pre-existing discard-copy parallelism") {
      ParallelTensorDimDegrees input_degrees = mk_2d_degrees(1, 5, 1, 1);

      ParallelTensorDimDegrees result =
          broadcast_get_output_parallel_dim_degrees(attrs, input_degrees);
      ParallelTensorDimDegrees correct = mk_4d_degrees(1, 5, 1, 1, 1, 1);

      CHECK(result == correct);
    }
  }

  TEST_CASE("broadcast_get_task_group") {
    Allocator cpu_allocator = create_local_cpu_memory_allocator();

    BroadcastAttrs attrs = BroadcastAttrs{
        /*dimension_scaling_factors=*/FFOrdered<positive_int>{
            4_p,
            1_p,
            1_p,
            2_p,
        },
    };

    TensorShape input_shape = TensorShape{
        TensorDims{
            FFOrdered<positive_int>{
                3_p,
                1_p,
            },
        },
        DataType::FLOAT,
    };

    auto run_broadcast =
        [&](std::map<TensorSlotName, GenericTensorAccessorR> const
                &incoming_shards)
        -> std::map<TensorSlotName, GenericTensorAccessorR> {
      GenericTensorAccessorR input_shard =
          incoming_shards.at(TensorSlotName::INPUT);
      TensorShape output_shard_shape = broadcast_get_output_shape(
          attrs, get_tensor_shape_for_accessor_r(input_shard));
      GenericTensorAccessorW output_shard =
          create_zero_filled_accessor_w(output_shard_shape, cpu_allocator);

      broadcast_cpu_forward_kernel(
          /*input=*/input_shard,
          /*output=*/output_shard);

      return std::map<TensorSlotName, GenericTensorAccessorR>{
          {
              TensorSlotName::OUTPUT,
              read_only_accessor_from_write_accessor(output_shard),
          },
      };
    };

    auto broadcast_shard_signature_instance_is_valid =
        [&](ParallelTensorDimDegrees const &input_degrees) -> bool {
      ParallelTensorShape input_parallel_shape =
          parallel_tensor_shape_from_dim_degrees_and_reduced_shape(
              input_degrees, input_shape);

      std::map<TensorSlotName, ParallelTensorShape> incoming_shapes = {
          {
              TensorSlotName::INPUT,
              input_parallel_shape,
          },
      };

      return standard_operator_shard_signature_instance_is_valid(
          /*attrs=*/ComputationGraphOpAttrs{attrs},
          /*incoming_shapes=*/incoming_shapes,
          /*run_op=*/run_broadcast,
          /*seed=*/0);
    };

    SUBCASE("pre-existing shard parallelism in unmodified dimension") {
      ParallelTensorDimDegrees input_dim_degrees = mk_2d_degrees(1, 1, 3, 1);

      CHECK(broadcast_shard_signature_instance_is_valid(input_dim_degrees));
    }

    SUBCASE("pre-existing sum parallelism") {
      ParallelTensorDimDegrees input_dim_degrees = mk_2d_degrees(4, 1, 1, 1);

      CHECK(broadcast_shard_signature_instance_is_valid(input_dim_degrees));
    }

    SUBCASE("pre-existing discard-copy parallelism") {
      ParallelTensorDimDegrees input_dim_degrees = mk_2d_degrees(1, 5, 1, 1);

      CHECK(broadcast_shard_signature_instance_is_valid(input_dim_degrees));
    }
  }
}
