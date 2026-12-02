#include "kernels/emulated_parallel_tensor/emulated_parallelism_operators.h"
#include "kernels/accessors_are_equal.h"
#include "kernels/create_accessor_with_contents.h"
#include "kernels/emulated_parallel_tensor/emulated_parallel_tensor.h"
#include "kernels/format_accessor_contents.h"
#include "kernels/local_cpu_allocator.h"
#include "test/utils/doctest/check_kv.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("perform_emulated_partition") {
    Allocator cpu_allocator = create_local_cpu_memory_allocator();

    auto coord =
        [&](int repartition_component) -> ParallelTensorSpaceCoordinate {
      return ParallelTensorSpaceCoordinate{
          /*sum_component=*/0_n,
          /*discard_copy_component=*/0_n,
          /*shard_components=*/
          FFOrdered<nonnegative_int>{
              0_n,
              nonnegative_int{repartition_component},
              0_n,
          },
      };
    };

    GenericTensorAccessorR input = create_3d_accessor_r_with_contents<float>(
        {
            {
                {1, 3, -5},
                {8, 0, 1},
                {12, 0, 2},
                {6, -4, 2},
            },
        },
        cpu_allocator);

    RepartitionAttrs attrs = RepartitionAttrs{
        /*repartition_dim=*/ff_dim_t{1_n},
        /*repartition_degree=*/2_ge2,
    };

    EmulatedParallelTensor result =
        perform_emulated_repartition(attrs, input, cpu_allocator);

    auto mk_output_shard =
        [&](float x00, float x01, float x02, float x10, float x11, float x12)
        -> GenericTensorAccessorR {
      return create_3d_accessor_r_with_contents<float>(
          {
              {
                  {x00, x01, x02},
                  {x10, x11, x12},
              },
          },
          cpu_allocator);
    };

    EmulatedParallelTensor correct = EmulatedParallelTensor::from_piece_map(
        std::map<ParallelTensorSpaceCoordinate, GenericTensorAccessorR>{
            {
                coord(0),
                mk_output_shard(1, 3, -5, 8, 0, 1),
            },
            {
                coord(1),
                mk_output_shard(12, 0, 2, 6, -4, 2),
            },
        });

    CHECK_MESSAGE(emulated_parallel_tensors_are_equal(result, correct),
                  check_kv("result", format_emulated_parallel_tensor(result)));
  }

  TEST_CASE("perform_emulated_combine") {
    Allocator cpu_allocator = create_local_cpu_memory_allocator();

    auto coord =
        [&](int repartition_component) -> ParallelTensorSpaceCoordinate {
      return ParallelTensorSpaceCoordinate{
          /*sum_component=*/0_n,
          /*discard_copy_component=*/0_n,
          /*shard_components=*/
          FFOrdered<nonnegative_int>{
              0_n,
              nonnegative_int{repartition_component},
              0_n,
          },
      };
    };

    auto mk_input_shard =
        [&](float x00, float x01, float x02, float x10, float x11, float x12)
        -> GenericTensorAccessorR {
      return create_3d_accessor_r_with_contents<float>(
          {
              {
                  {x00, x01, x02},
                  {x10, x11, x12},
              },
          },
          cpu_allocator);
    };

    EmulatedParallelTensor input = EmulatedParallelTensor::from_piece_map(
        std::map<ParallelTensorSpaceCoordinate, GenericTensorAccessorR>{
            {
                coord(0),
                mk_input_shard(1, 3, -5, 2, 0.5, 3),
            },
            {
                coord(1),
                mk_input_shard(8, 0, 1, 12, 0, -2),
            },
        });

    CombineAttrs attrs = CombineAttrs{
        /*combine_dim=*/ff_dim_t{1_n},
        /*combine_degree=*/2_ge2,
    };

    GenericTensorAccessorR result =
        perform_emulated_combine(attrs, input, cpu_allocator);

    GenericTensorAccessorR correct = create_3d_accessor_r_with_contents<float>(
        {
            {
                {1, 3, -5},
                {2, 0.5, 3},
                {8, 0, 1},
                {12, 0, -2},
            },
        },
        cpu_allocator);

    CHECK_MESSAGE(accessors_are_equal(result, correct),
                  check_kv("result", format_accessor_r_contents(result)));
  }

  TEST_CASE("perform_emulated_replicate") {
    Allocator cpu_allocator = create_local_cpu_memory_allocator();

    auto coord =
        [&](int discard_copy_component) -> ParallelTensorSpaceCoordinate {
      return ParallelTensorSpaceCoordinate{
          /*sum_component=*/0_n,
          /*discard_copy_component=*/nonnegative_int{discard_copy_component},
          /*shard_components=*/
          FFOrdered<nonnegative_int>{
              0_n,
              0_n,
          },
      };
    };

    GenericTensorAccessorR input = create_2d_accessor_r_with_contents<float>(
        {
            {1, 3, -5},
            {8, 0, 1},
        },
        cpu_allocator);

    ReplicateAttrs attrs = ReplicateAttrs{
        /*replicate_degree=*/3_ge2,
    };

    EmulatedParallelTensor result =
        perform_emulated_replicate(attrs, input, cpu_allocator);

    EmulatedParallelTensor correct = EmulatedParallelTensor::from_piece_map(
        std::map<ParallelTensorSpaceCoordinate, GenericTensorAccessorR>{
            {
                coord(0),
                input,
            },
            {
                coord(1),
                input,
            },
            {
                coord(2),
                input,
            },
        });

    CHECK_MESSAGE(emulated_parallel_tensors_are_equal(result, correct),
                  check_kv("result", format_emulated_parallel_tensor(result)));
  }

  TEST_CASE("perform_emulated_reduction") {
    Allocator cpu_allocator = create_local_cpu_memory_allocator();

    auto coord = [&](int sum_component) -> ParallelTensorSpaceCoordinate {
      return ParallelTensorSpaceCoordinate{
          /*sum_component=*/nonnegative_int{sum_component},
          /*discard_copy_component=*/0_n,
          /*shard_components=*/
          FFOrdered<nonnegative_int>{
              0_n,
              0_n,
          },
      };
    };

    auto mk_shard =
        [&](float x00, float x01, float x02, float x10, float x11, float x12)
        -> GenericTensorAccessorR {
      return create_2d_accessor_r_with_contents<float>(
          {
              {x00, x01, x02},
              {x10, x11, x12},
          },
          cpu_allocator);
    };

    EmulatedParallelTensor input = EmulatedParallelTensor::from_piece_map(
        std::map<ParallelTensorSpaceCoordinate, GenericTensorAccessorR>{
            {
                coord(0),
                mk_shard(1, 3, -5, 12, 0, -2),
            },
            {
                coord(1),
                mk_shard(8, 0, 1, 0.3, 0.5, -6),
            },
        });

    ReductionAttrs attrs = ReductionAttrs{
        /*reduction_degree=*/2_ge2,
    };

    GenericTensorAccessorR result =
        perform_emulated_reduction(attrs, input, cpu_allocator);

    GenericTensorAccessorR correct = mk_shard(9, 3, -4, 12.3, 0.5, -8);

    CHECK_MESSAGE(accessors_are_equal(result, correct),
                  check_kv("result", format_accessor_r_contents(result)));
  }
}
