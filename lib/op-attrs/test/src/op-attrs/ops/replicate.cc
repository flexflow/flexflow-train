#include "op-attrs/ops/replicate.h"
#include "kernels/emulated_parallel_tensor/emulated_parallelism_operators.h"
#include "kernels/emulated_parallel_tensor/shard_signature_instance_is_valid.h"
#include "kernels/local_cpu_allocator.h"
#include "op-attrs/operator_task_space.h"
#include "op-attrs/parallel_tensor_shape.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("replicate_get_output_parallel_shape") {
    ReplicateAttrs attrs = ReplicateAttrs{
        /*replicate_degree=*/4_ge2,
    };

    ParallelTensorShape input = ParallelTensorShape{
        ParallelTensorDims{
            FFOrdered<ShardParallelDim>{
                ShardParallelDim{10_p, 2_p},
                ShardParallelDim{12_p, 1_p},
                ShardParallelDim{14_p, 2_p},
                ShardParallelDim{16_p, 2_p},
            },
            ReplicaParallelDimSet{
                SumDegree{3_p},
                DiscardCopyDegree{2_p},
            },
        },
        DataType::FLOAT,
    };

    ParallelTensorShape result =
        replicate_get_output_parallel_shape(attrs, input);

    ParallelTensorShape correct_output = input;
    correct_output.dims.replica_dims.discard_copy_degree =
        DiscardCopyDegree{8_p};

    CHECK(result == correct_output);
  }

  TEST_CASE("replicate_get_output_parallel_dim_degrees") {
    ReplicateAttrs attrs = ReplicateAttrs{
        /*replicate_degree=*/3_ge2,
    };

    ParallelTensorDimDegrees input_degrees = ParallelTensorDimDegrees{
        SumDegree{2_p},
        DiscardCopyDegree{2_p},
        FFOrdered<positive_int>{
            1_p,
            3_p,
        },
    };

    ParallelTensorDimDegrees result =
        replicate_get_output_parallel_dim_degrees(attrs, input_degrees);

    ParallelTensorDimDegrees correct = ParallelTensorDimDegrees{
        SumDegree{2_p},
        DiscardCopyDegree{6_p},
        FFOrdered<positive_int>{
            1_p,
            3_p,
        },
    };

    CHECK(result == correct);
  }

  TEST_CASE("replicate_get_task_group") {
    Allocator cpu_allocator = create_local_cpu_memory_allocator();

    auto mk_degrees =
        [](int sum_degree,
           int discard_copy_degree,
           int batch_dim_degree,
           int inner_dimension_1_degree,
           int inner_dimension_2_degree) -> ParallelTensorDimDegrees {
      return ParallelTensorDimDegrees{
          /*sum_degree=*/SumDegree{positive_int{sum_degree}},
          /*discard_copy_degree=*/
          DiscardCopyDegree{positive_int{discard_copy_degree}},
          /*shard_degrees=*/
          FFOrdered<positive_int>{
              positive_int{batch_dim_degree},
              positive_int{inner_dimension_1_degree},
              positive_int{inner_dimension_2_degree},
          },
      };
    };

    TensorShape input_shard_shape = TensorShape{
        /*dims=*/TensorDims{
            FFOrdered<positive_int>{
                4_p,
                2_p,
                6_p,
            },
        },
        /*data_type=*/DataType::FLOAT,
    };

    ReplicateAttrs attrs = ReplicateAttrs{
        /*replicate_degree=*/4_ge2,
    };

    auto run_replicate =
        [&](GenericTensorAccessorR const &sub_input) -> EmulatedParallelTensor {
      return perform_emulated_replicate(attrs, sub_input, cpu_allocator);
    };

    auto replicate_shard_signature_instance_is_valid =
        [&](ParallelTensorDimDegrees const &input_degrees) -> bool {
      ParallelTensorShape input_shape =
          parallel_tensor_shape_from_dim_degrees_and_piece_shape(
              input_degrees, input_shard_shape);

      return expansive_parallelism_operator_shard_signature_instance_is_valid(
          /*attrs=*/ExpansiveParallelOpAttrs{attrs},
          /*input_shape=*/input_shape,
          /*run_op=*/run_replicate,
          /*seed=*/0);
    };

    SUBCASE("basic") {
      ParallelTensorDimDegrees input_degrees = mk_degrees(1, 2, 1, 1, 1);

      CHECK(replicate_shard_signature_instance_is_valid(input_degrees));
    }
  }
}
