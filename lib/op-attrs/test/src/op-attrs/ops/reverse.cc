#include "op-attrs/ops/reverse.h"
#include "kernels/create_random_filled_accessor.h"
#include "kernels/emulated_parallel_tensor/shard_signature_instance_is_valid.h"
#include "kernels/local_cpu_allocator.h"
#include "kernels/reverse_kernels_cpu.h"
#include "op-attrs/parallel_tensor_shape.h"
#include "utils/not_implemented.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("reverse_get_output_shape") {
    ReverseAttrs attrs = ReverseAttrs{
        /*axis=*/ff_dim_t{1_n},
    };

    SUBCASE("tensor has axis dim") {
      TensorShape input = TensorShape{
          TensorDims{FFOrdered<positive_int>{4_p, 5_p, 5_p}},
          DataType::FLOAT,
      };

      TensorShape result = reverse_get_output_shape(attrs, input);
      TensorShape correct = input;

      CHECK(result == input);
    }

    SUBCASE("tensor does not have axis dim") {
      TensorShape input = TensorShape{
          TensorDims{FFOrdered<positive_int>{5_p}},
          DataType::FLOAT,
      };

      CHECK_THROWS(reverse_get_output_shape(attrs, input));
    }
  }

  TEST_CASE("reverse_get_output_parallel_dim_degrees") {
    ReverseAttrs attrs = ReverseAttrs{
        /*axis=*/ff_dim_t{1_n},
    };

    SUBCASE("tensor does not have axis dim") {
      ParallelTensorDimDegrees input = ParallelTensorDimDegrees{
          /*sum_degree=*/SumDegree{1_p},
          /*discard_copy_degree=*/DiscardCopyDegree{1_p},
          /*shard_degrees=*/
          FFOrdered<positive_int>{
              1_p,
          }};

      CHECK_THROWS(reverse_get_output_parallel_dim_degrees(attrs, input));
    }

    SUBCASE("tensor is parallel in axis dim") {
      ParallelTensorDimDegrees input = ParallelTensorDimDegrees{
          /*sum_degree=*/SumDegree{1_p},
          /*discard_copy_degree=*/DiscardCopyDegree{1_p},
          /*shard_degrees=*/
          FFOrdered<positive_int>{
              1_p,
              2_p,
              1_p,
          }};

      ParallelTensorDimDegrees result =
          reverse_get_output_parallel_dim_degrees(attrs, input);
      ParallelTensorDimDegrees correct = input;

      CHECK(result == input);
    }

    SUBCASE("tensor is parallel in non-axis dims") {
      ParallelTensorDimDegrees input = ParallelTensorDimDegrees{
          /*sum_degree=*/SumDegree{1_p},
          /*discard_copy_degree=*/DiscardCopyDegree{1_p},
          /*shard_degrees=*/
          FFOrdered<positive_int>{
              3_p,
              1_p,
              2_p,
              1_p,
          }};

      ParallelTensorDimDegrees result =
          reverse_get_output_parallel_dim_degrees(attrs, input);
      ParallelTensorDimDegrees correct = input;

      CHECK(result == input);
    }
  }

  TEST_CASE("reverse_get_task_group") {
    Allocator cpu_allocator = create_local_cpu_memory_allocator();

    ReverseAttrs attrs = ReverseAttrs{
        /*axis=*/ff_dim_t{1_n},
    };

    TensorShape input_shape = TensorShape{
        TensorDims{
            FFOrdered{
                9_p,
                6_p,
                10_p,
                4_p,
            },
        },
        DataType::FLOAT,
    };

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

    auto run_reverse =
        [&](std::map<TensorSlotName, GenericTensorAccessorR> const
                &incoming_shards)
        -> std::map<TensorSlotName, GenericTensorAccessorR> {
      GenericTensorAccessorR input_shard =
          incoming_shards.at(TensorSlotName::INPUT);
      TensorShape output_shard_shape = reverse_get_output_shape(
          attrs, get_tensor_shape_for_accessor_r(input_shard));
      GenericTensorAccessorW output_shard =
          create_random_filled_accessor_w(output_shard_shape, cpu_allocator);

      reverse_cpu_forward_kernel(
          /*attrs=*/attrs,
          /*input=*/input_shard,
          /*output=*/output_shard);

      return std::map<TensorSlotName, GenericTensorAccessorR>{
          {
              TensorSlotName::OUTPUT,
              read_only_accessor_from_write_accessor(output_shard),
          },
      };
    };

    auto reverse_shard_signature_instance_is_valid =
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
          /*run_op=*/run_reverse,
          /*seed=*/0);
    };

    SUBCASE("shard parallelism not in axis") {
      ParallelTensorDimDegrees input_dim_degrees =
          mk_dim_degrees(1, 1, 3, 1, 2, 1);

      CHECK(reverse_shard_signature_instance_is_valid(input_dim_degrees));
    }

    SUBCASE("shard parallelism in axis") {
      ParallelTensorDimDegrees input_dim_degrees =
          mk_dim_degrees(1, 1, 1, 2, 1, 1);

      CHECK(reverse_shard_signature_instance_is_valid(input_dim_degrees));
    }

    SUBCASE("pre-existing sum parallelism") {
      ParallelTensorDimDegrees input_dim_degrees =
          mk_dim_degrees(2, 1, 1, 1, 1, 1);

      CHECK(reverse_shard_signature_instance_is_valid(input_dim_degrees));
    }

    SUBCASE("pre-existing discard-copy parallelism") {
      ParallelTensorDimDegrees input_dim_degrees =
          mk_dim_degrees(1, 2, 1, 1, 1, 1);

      CHECK(reverse_shard_signature_instance_is_valid(input_dim_degrees));
    }
  }
}
