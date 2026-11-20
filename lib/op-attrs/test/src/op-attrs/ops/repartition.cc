#include "op-attrs/ops/repartition.h"
#include "kernels/emulated_parallel_tensor/emulated_parallelism_operators.h"
#include "kernels/emulated_parallel_tensor/shard_signature_instance_is_valid.h"
#include "kernels/local_cpu_allocator.h"
#include "op-attrs/operator_task_space.h"
#include "op-attrs/parallel_tensor_dim_degrees.h"
#include "op-attrs/parallel_tensor_dim_idx_t.h"
#include "op-attrs/parallel_tensor_shape.h"
#include "op-attrs/parallel_tensor_space_coordinate_interval.h"
#include "test/utils/doctest/fmt/expected.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("repartition_get_output_parallel_shape") {
    ff_dim_t dim = ff_dim_t{2_n};
    RepartitionAttrs attrs = RepartitionAttrs{
        /*repartition_dim=*/dim,
        /*repartition_degree=*/4_ge2,
    };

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

    ParallelTensorShape result =
        repartition_get_output_parallel_shape(attrs, input);

    ParallelTensorShape correct = [&] {
      ParallelTensorShape output = input;
      output.dims.shard_dims.at(dim).degree = 12_p;
      return output;
    }();

    CHECK(result == correct);
  }

  TEST_CASE("repartition_get_output_parallel_dim_degrees") {
    RepartitionAttrs attrs = RepartitionAttrs{
        /*repartition_dim=*/ff_dim_t{1_n},
        /*repartition_degree=*/2_ge2,
    };

    ParallelTensorDimDegrees input_degrees = ParallelTensorDimDegrees{
        SumDegree{2_p},
        DiscardCopyDegree{1_p},
        FFOrdered<positive_int>{
            2_p,
            3_p,
        },
    };

    ParallelTensorDimDegrees result =
        repartition_get_output_parallel_dim_degrees(attrs, input_degrees);

    ParallelTensorDimDegrees correct = ParallelTensorDimDegrees{
        SumDegree{2_p},
        DiscardCopyDegree{1_p},
        FFOrdered<positive_int>{
            2_p,
            6_p,
        },
    };

    CHECK(result == correct);
  }

  TEST_CASE("repartition_get_task_group") {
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
                8_p,
                6_p,
            },
        },
        /*data_type=*/DataType::FLOAT,
    };

    RepartitionAttrs attrs = RepartitionAttrs{
        /*repartition_dim=*/ff_dim_t{1_n},
        /*repartition_degree=*/4_ge2,
    };

    auto run_repartition =
        [&](GenericTensorAccessorR const &sub_input) -> EmulatedParallelTensor {
      return perform_emulated_repartition(attrs, sub_input, cpu_allocator);
    };

    auto repartition_shard_signature_instance_is_valid =
        [&](ParallelTensorDimDegrees const &input_degrees) -> bool {
      ParallelTensorShape input_shape =
          parallel_tensor_shape_from_dim_degrees_and_piece_shape(
              input_degrees, input_shard_shape);

      return expansive_parallelism_operator_shard_signature_instance_is_valid(
          /*attrs=*/ExpansiveParallelOpAttrs{attrs},
          /*input_shape=*/input_shape,
          /*run_op=*/run_repartition,
          /*seed=*/0);
    };

    SUBCASE("basic") {
      ParallelTensorDimDegrees input_degrees = mk_degrees(1, 1, 2, 1, 1);

      CHECK(repartition_shard_signature_instance_is_valid(input_degrees));
    }
  }
}
