#include "op-attrs/ops/reduction.h"
#include "kernels/emulated_parallel_tensor/emulated_parallelism_operators.h"
#include "kernels/emulated_parallel_tensor/shard_signature_instance_is_valid.h"
#include "kernels/local_cpu_allocator.h"
#include "op-attrs/operator_task_space.h"
#include "op-attrs/parallel_tensor_shape.h"
#include "test/utils/doctest/fmt/expected.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("reduction_get_output_parallel_shape") {

    ParallelTensorShape input = ParallelTensorShape{
        ParallelTensorDims{
            FFOrdered<ShardParallelDim>{
                ShardParallelDim{12_p, 2_p},
                ShardParallelDim{14_p, 1_p},
                ShardParallelDim{16_p, 3_p},
                ShardParallelDim{18_p, 2_p},
            },
            ReplicaParallelDimSet{
                SumDegree{3_p},
                DiscardCopyDegree{2_p},
            },
        },
        DataType::FLOAT,
    };

    SUBCASE("valid") {
      ReductionAttrs attrs = ReductionAttrs{
          /*repartition_degree=*/3_ge2,
      };

      ParallelTensorShape result =
          reduction_get_output_parallel_shape(attrs, input);

      ParallelTensorShape correct = [&] {
        ParallelTensorShape output = input;
        output.dims.replica_dims.sum_degree.value = 1_p;
        return output;
      }();

      CHECK(result == correct);
    }

    SUBCASE("invalid") {
      ReductionAttrs attrs = ReductionAttrs{
          /*repartition_degree=*/4_ge2,
      };

      CHECK_THROWS(reduction_get_output_parallel_shape(attrs, input));
    }
  }

  TEST_CASE("reduction_get_output_parallel_dim_degrees") {
    ReductionAttrs attrs = ReductionAttrs{
        /*reduction_degree=*/3_ge2,
    };

    ParallelTensorDimDegrees input_degrees = ParallelTensorDimDegrees{
        SumDegree{6_p},
        DiscardCopyDegree{2_p},
        FFOrdered<positive_int>{
            1_p,
            3_p,
        },
    };

    ParallelTensorDimDegrees result =
        reduction_get_output_parallel_dim_degrees(attrs, input_degrees);

    ParallelTensorDimDegrees correct = ParallelTensorDimDegrees{
        SumDegree{2_p},
        DiscardCopyDegree{2_p},
        FFOrdered<positive_int>{
            1_p,
            3_p,
        },
    };

    CHECK(result == correct);
  }

  TEST_CASE("reduction_get_task_group") {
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

    ReductionAttrs attrs = ReductionAttrs{
        /*reduction_degree=*/4_ge2,
    };

    auto run_reduction =
        [&](EmulatedParallelTensor const &sub_input) -> GenericTensorAccessorR {
      return perform_emulated_reduction(attrs, sub_input, cpu_allocator);
    };

    auto reduction_shard_signature_instance_is_valid =
        [&](ParallelTensorDimDegrees const &input_degrees) -> bool {
      ParallelTensorShape input_shape =
          parallel_tensor_shape_from_dim_degrees_and_piece_shape(
              input_degrees, input_shard_shape);

      return contractive_parallelism_operator_shard_signature_instance_is_valid(
          /*attrs=*/ContractiveParallelOpAttrs{attrs},
          /*input_shape=*/input_shape,
          /*run_op=*/run_reduction,
          /*seed=*/0);
    };

    SUBCASE("basic") {
      ParallelTensorDimDegrees input_degrees = mk_degrees(8, 1, 1, 1, 1);

      CHECK(reduction_shard_signature_instance_is_valid(input_degrees));
    }
  }
}
