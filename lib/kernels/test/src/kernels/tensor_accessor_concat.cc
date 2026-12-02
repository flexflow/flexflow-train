#include "kernels/tensor_accessor_concat.h"
#include "kernels/accessors_are_equal.h"
#include "kernels/create_accessor_with_contents.h"
#include "kernels/create_random_filled_accessor.h"
#include "kernels/format_accessor_contents.h"
#include "kernels/local_cpu_allocator.h"
#include "test/utils/doctest/check_kv.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("tensor_accessor_concat") {
    Allocator cpu_allocator = create_local_cpu_memory_allocator();

    GenericTensorAccessorR input_0 = create_2d_accessor_r_with_contents<float>(
        {
            {1, 3, 2},
            {2, 1, 5},
        },
        cpu_allocator);

    GenericTensorAccessorR input_1 = create_2d_accessor_r_with_contents<float>(
        {
            {12},
            {9},
        },
        cpu_allocator);

    GenericTensorAccessorR input_2 = create_2d_accessor_r_with_contents<float>(
        {
            {-1, 2},
            {5, 10},
        },
        cpu_allocator);

    std::vector<GenericTensorAccessorR> inputs = {input_0, input_1, input_2};

    GenericTensorAccessorW result =
        tensor_accessor_concat(inputs, ff_dim_t{1_n}, cpu_allocator);

    GenericTensorAccessorR correct = create_2d_accessor_r_with_contents<float>(
        {
            {1, 3, 2, 12, -1, 2},
            {2, 1, 5, 9, 5, 10},
        },
        cpu_allocator);

    CHECK_MESSAGE(accessors_are_equal(result, correct),
                  check_kv("result", format_accessor_w_contents(result)));
  }

  TEST_CASE("tensor_accessor_concat_to") {
    Allocator cpu_allocator = create_local_cpu_memory_allocator();

    GenericTensorAccessorR input_0 = create_2d_accessor_r_with_contents<float>(
        {
            {1, 3, 2},
            {2, 1, 5},
        },
        cpu_allocator);

    GenericTensorAccessorR input_1 = create_2d_accessor_r_with_contents<float>(
        {
            {12},
            {9},
        },
        cpu_allocator);

    GenericTensorAccessorR input_2 = create_2d_accessor_r_with_contents<float>(
        {
            {-1, 2},
            {5, 10},
        },
        cpu_allocator);

    std::vector<GenericTensorAccessorR> inputs = {input_0, input_1, input_2};

    TensorShape output_shape = TensorShape{
        TensorDims{
            FFOrdered<positive_int>{
                2_p,
                6_p,
            },
        },
        DataType::FLOAT,
    };

    GenericTensorAccessorW result =
        create_random_filled_accessor_w(output_shape, cpu_allocator);

    tensor_accessor_concat_to(inputs, ff_dim_t{1_n}, result);

    GenericTensorAccessorR correct = create_2d_accessor_r_with_contents<float>(
        {
            {1, 3, 2, 12, -1, 2},
            {2, 1, 5, 9, 5, 10},
        },
        cpu_allocator);

    CHECK_MESSAGE(accessors_are_equal(result, correct),
                  check_kv("result", format_accessor_w_contents(result)));
  }
}
