#include "op-attrs/ops/combine.h"
#include "kernels/emulated_parallel_tensor/emulated_parallelism_operators.h"
#include "kernels/emulated_parallel_tensor/shard_signature_instance_is_valid.h"
#include "kernels/local_cpu_allocator.h"
#include "op-attrs/operator_task_space.h"
#include "op-attrs/parallel_tensor_dim_degrees.h"
#include "op-attrs/parallel_tensor_dim_idx_t.h"
#include "op-attrs/parallel_tensor_shape.h"
#include "test/utils/doctest/fmt/expected.h"
#include "utils/orthotope/minimal_dim_domain.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("combine_get_output_parallel_shape") {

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
      ff_dim_t dim = ff_dim_t{2_n};
      int_ge_two degree = 3_ge2;
      CombineAttrs attrs = CombineAttrs{
          /*combine_dim=*/dim,
          /*combine_degree=*/degree,
      };

      ParallelTensorShape result =
          combine_get_output_parallel_shape(attrs, input);

      ParallelTensorShape correct = [&] {
        ParallelTensorShape output = input;
        output.dims.shard_dims.at(dim).degree = 1_p;
        return output;
      }();

      CHECK(result == correct);
    }

    SUBCASE("invalid") {
      ff_dim_t dim = ff_dim_t{2_n};
      int_ge_two degree = 4_ge2;
      CombineAttrs attrs = CombineAttrs{
          /*combine_dim=*/dim,
          /*combine_degree=*/degree,
      };

      CHECK_THROWS(combine_get_output_parallel_shape(attrs, input));
    }
  }

  TEST_CASE("combine_get_output_parallel_dim_degrees") {
    CombineAttrs attrs = CombineAttrs{
        /*combine_dim=*/ff_dim_t{0_n},
        /*combine_degree=*/3_ge2,
    };

    ParallelTensorDimDegrees input_degrees = ParallelTensorDimDegrees{
        SumDegree{2_p},
        DiscardCopyDegree{1_p},
        FFOrdered<positive_int>{
            6_p,
            3_p,
        },
    };

    ParallelTensorDimDegrees result =
        combine_get_output_parallel_dim_degrees(attrs, input_degrees);

    ParallelTensorDimDegrees correct = ParallelTensorDimDegrees{
        SumDegree{2_p},
        DiscardCopyDegree{1_p},
        FFOrdered<positive_int>{
            2_p,
            3_p,
        },
    };

    CHECK(result == correct);
  }

  TEST_CASE("combine_get_task_group") {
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

    CombineAttrs attrs = CombineAttrs{
        /*combine_dim=*/ff_dim_t{1_n},
        /*combine_degree=*/4_ge2,
    };

    auto run_combine =
        [&](EmulatedParallelTensor const &sub_input) -> GenericTensorAccessorR {
      return perform_emulated_combine(attrs, sub_input, cpu_allocator);
    };

    auto combine_shard_signature_instance_is_valid =
        [&](ParallelTensorDimDegrees const &input_degrees) -> bool {
      ParallelTensorShape input_shape =
          parallel_tensor_shape_from_dim_degrees_and_piece_shape(
              input_degrees, input_shard_shape);

      return contractive_parallelism_operator_shard_signature_instance_is_valid(
          /*attrs=*/ContractiveParallelOpAttrs{attrs},
          /*input_shape=*/input_shape,
          /*run_op=*/run_combine,
          /*seed=*/0);
    };

    SUBCASE("basic") {
      ParallelTensorDimDegrees input_degrees = mk_degrees(1, 1, 1, 8, 1);

      CHECK(combine_shard_signature_instance_is_valid(input_degrees));
    }
  }
}
