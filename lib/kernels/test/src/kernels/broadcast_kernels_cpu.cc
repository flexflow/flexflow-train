#include "kernels/broadcast_kernels_cpu.h"
#include "kernels/accessors_are_equal.h"
#include "kernels/create_accessor_with_contents.h"
#include "kernels/create_random_filled_accessor.h"
#include "kernels/format_accessor_contents.h"
#include "kernels/local_cpu_allocator.h"
#include "test/utils/doctest/check_kv.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("broadcast_cpu_forward_kernel") {
    Allocator cpu_allocator = create_local_cpu_memory_allocator();

    GenericTensorAccessorR input = create_2d_accessor_r_with_contents<float>(
        {
            {3},
            {0},
            {4},
        },
        cpu_allocator);

    TensorShape output_shape = TensorShape{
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

    GenericTensorAccessorW result =
        create_random_filled_accessor_w(output_shape, cpu_allocator);

    broadcast_cpu_forward_kernel(input, result);

    GenericTensorAccessorR correct = create_4d_accessor_r_with_contents<float>(
        {
            {
                {
                    {3, 3},
                    {0, 0},
                    {4, 4},
                },
            },
            {
                {
                    {3, 3},
                    {0, 0},
                    {4, 4},
                },
            },
            {
                {
                    {3, 3},
                    {0, 0},
                    {4, 4},
                },
            },
            {
                {
                    {3, 3},
                    {0, 0},
                    {4, 4},
                },
            },
        },
        cpu_allocator);

    CHECK_MESSAGE(accessors_are_equal(result, correct),
                  check_kv("result", format_accessor_w_contents(result)));
  }

  TEST_CASE("broadcast_cpu_backward_kernel") {
    Allocator cpu_allocator = create_local_cpu_memory_allocator();

    GenericTensorAccessorR output_grad =
        create_4d_accessor_r_with_contents<float>(
            {
                {
                    {
                        {2.1, 4},
                        {-1, -0.2},
                        {3, 5},
                    },
                },
                {
                    {
                        {1, 0},
                        {-2, 1},
                        {-0.5, 7},
                    },
                },
                {
                    {
                        {2, 1},
                        {-3, 4},
                        {3, -3},
                    },
                },
                {
                    {
                        {9, 0.1},
                        {5.2, 6},
                        {2, 11},
                    },
                },
            },
            cpu_allocator);

    TensorShape input_grad_shape = TensorShape{
        TensorDims{
            FFOrdered<positive_int>{
                3_p,
                1_p,
            },
        },
        DataType::FLOAT,
    };

    GenericTensorAccessorW result =
        create_random_filled_accessor_w(input_grad_shape, cpu_allocator);

    broadcast_cpu_backward_kernel(output_grad, result);

    GenericTensorAccessorR correct = create_2d_accessor_r_with_contents<float>(
        {
            {2.1 + 4 + 1 + 0 + 2 + 1 + 9 + 0.1},
            {(-1) + (-0.2) + (-2) + 1 + (-3) + 4 + 5.2 + 6},
            {3 + 5 + (-0.5) + 7 + 3 + (-3) + 2 + 11},
        },
        cpu_allocator);

    CHECK_MESSAGE(accessors_are_equal(result, correct),
                  check_kv("result", format_accessor_w_contents(result)));
  }
}
