#include "kernels/embedding_kernels_cpu.h"
#include "kernels/accessors_are_equal.h"
#include "kernels/create_accessor_with_contents.h"
#include "kernels/create_random_filled_accessor.h"
#include "kernels/format_accessor_contents.h"
#include "kernels/local_cpu_allocator.h"
#include "test/utils/doctest/check_kv.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("embedding_cpu_forward_kernel") {
    Allocator cpu_allocator = create_local_cpu_memory_allocator();

    GenericTensorAccessorR weights = create_2d_accessor_r_with_contents<float>(
        {
            {3, -3, 6, 1},
            {0, 1, 5, 5},
            {1, 2, -2, 2},
            {-8, 0.5, -3, 0},
            {0.2, 2, 6, 4},
        },
        cpu_allocator);

    SUBCASE("input values out of range") {
      GenericTensorAccessorR input =
          create_2d_accessor_r_with_contents<int32_t>(
              {
                  {3, 1},
                  {0, 5},
                  {4, 4},
              },
              cpu_allocator);

      TensorShape output_shape = TensorShape{
          TensorDims{
              FFOrdered<positive_int>{
                  3_p,
                  2_p,
                  4_p,
              },
          },
          DataType::FLOAT,
      };

      GenericTensorAccessorW result =
          create_random_filled_accessor_w(output_shape, cpu_allocator);

      CHECK_THROWS(embedding_cpu_forward_kernel(input,
                                                result,
                                                weights,
                                                /*aggr=*/std::nullopt));
    }

    GenericTensorAccessorR input = create_2d_accessor_r_with_contents<int32_t>(
        {
            {3, 1},
            {0, 3},
            {4, 4},
        },
        cpu_allocator);

    SUBCASE("without aggregation") {
      TensorShape output_shape = TensorShape{
          TensorDims{
              FFOrdered<positive_int>{
                  3_p,
                  2_p,
                  4_p,
              },
          },
          DataType::FLOAT,
      };

      GenericTensorAccessorW result =
          create_random_filled_accessor_w(output_shape, cpu_allocator);

      embedding_cpu_forward_kernel(input,
                                   result,
                                   weights,
                                   /*aggr=*/std::nullopt);

      GenericTensorAccessorR correct =
          create_3d_accessor_r_with_contents<float>(
              {
                  {
                      {-8, 0.5, -3, 0},
                      {0, 1, 5, 5},
                  },
                  {
                      {3, -3, 6, 1},
                      {-8, 0.5, -3, 0},
                  },
                  {
                      {0.2, 2, 6, 4},
                      {0.2, 2, 6, 4},
                  },
              },
              cpu_allocator);

      CHECK_MESSAGE(accessors_are_equal(result, correct),
                    check_kv("result", format_accessor_w_contents(result)));
    }

    SUBCASE("with aggregation") {
      TensorShape output_shape = TensorShape{
          TensorDims{
              FFOrdered<positive_int>{
                  3_p,
                  4_p,
              },
          },
          DataType::FLOAT,
      };

      GenericTensorAccessorW result =
          create_random_filled_accessor_w(output_shape, cpu_allocator);

      SUBCASE("aggr = SUM") {
        embedding_cpu_forward_kernel(input,
                                     result,
                                     weights,
                                     /*aggr=*/AggregateOp::SUM);

        GenericTensorAccessorR correct =
            create_2d_accessor_r_with_contents<float>(
                {
                    {-8, 1.5, 2, 5},
                    {-5, -2.5, 3, 1},
                    {0.4, 4, 12, 8},
                },
                cpu_allocator);

        CHECK_MESSAGE(accessors_are_equal(result, correct),
                      check_kv("result", format_accessor_w_contents(result)));
      }

      SUBCASE("aggr = AVG") {
        embedding_cpu_forward_kernel(input,
                                     result,
                                     weights,
                                     /*aggr=*/AggregateOp::AVG);

        GenericTensorAccessorR correct =
            create_2d_accessor_r_with_contents<float>(
                {
                    {-4, 0.75, 1, 2.5},
                    {-2.5, -1.25, 1.5, 0.5},
                    {0.2, 2, 6, 4},
                },
                cpu_allocator);

        CHECK_MESSAGE(accessors_are_equal(result, correct),
                      check_kv("result", format_accessor_w_contents(result)));
      }
    }
  }

  TEST_CASE("embedding_cpu_backward_kernel") {
    Allocator cpu_allocator = create_local_cpu_memory_allocator();

    GenericTensorAccessorR input = create_2d_accessor_r_with_contents<int32_t>(
        {
            {3, 1},
            {0, 3},
            {4, 4},
        },
        cpu_allocator);

    TensorShape weight_shape = TensorShape{
        TensorDims{
            FFOrdered<positive_int>{
                5_p,
                4_p,
            },
        },
        DataType::FLOAT,
    };

    SUBCASE("without aggregation") {
      GenericTensorAccessorR output_grad =
          create_3d_accessor_r_with_contents<float>(
              {
                  {
                      {1, 3, 2, 5},
                      {-1, 1, 0.2, 3},
                  },
                  {
                      {2, 0, 3, -4},
                      {-0.5, -0.1, 5, 1},
                  },
                  {
                      {2, 3, 3, 0},
                      {6, 0, 0.1, -4},
                  },
              },
              cpu_allocator);

      GenericTensorAccessorW weight_grad =
          create_random_filled_accessor_w(weight_shape, cpu_allocator);

      embedding_cpu_backward_kernel(
          /*output_grad=*/output_grad,
          /*input=*/input,
          /*weight_grad=*/weight_grad,
          /*aggr=*/std::nullopt);

      GenericTensorAccessorR correct =
          create_2d_accessor_r_with_contents<float>(
              {
                  {2, 0, 3, -4},
                  {-1, 1, 0.2, 3},
                  {0, 0, 0, 0},
                  {0.5, 2.9, 7, 6},
                  {8, 3, 3.1, -4},
              },
              cpu_allocator);

      CHECK_MESSAGE(
          accessors_are_equal(weight_grad, correct),
          check_kv("weight_grad", format_accessor_w_contents(weight_grad)));
    }

    SUBCASE("with aggregation") {
      GenericTensorAccessorR output_grad =
          create_2d_accessor_r_with_contents<float>(
              {
                  {1, 3, 2, 5},
                  {-1, 1, 0.2, 3},
                  {2, 0, 3, -4},
              },
              cpu_allocator);

      GenericTensorAccessorW weight_grad =
          create_random_filled_accessor_w(weight_shape, cpu_allocator);

      SUBCASE("aggr = SUM") {
        embedding_cpu_backward_kernel(
            /*output_grad=*/output_grad,
            /*input=*/input,
            /*weight_grad=*/weight_grad,
            /*aggr=*/AggregateOp::SUM);

        GenericTensorAccessorR correct =
            create_2d_accessor_r_with_contents<float>(
                {
                    {-1, 1, 0.2, 3},
                    {1, 3, 2, 5},
                    {0, 0, 0, 0},
                    {0, 4, 2.2, 8},
                    {4, 0, 6, -8},
                },
                cpu_allocator);

        CHECK_MESSAGE(
            accessors_are_equal(weight_grad, correct),
            check_kv("weight_grad", format_accessor_w_contents(weight_grad)));
      }

      SUBCASE("aggr = AVG") {
        embedding_cpu_backward_kernel(
            /*output_grad=*/output_grad,
            /*input=*/input,
            /*weight_grad=*/weight_grad,
            /*aggr=*/AggregateOp::AVG);

        GenericTensorAccessorR correct =
            create_2d_accessor_r_with_contents<float>(
                {
                    {-0.5, 0.5, 0.1, 1.5},
                    {0.5, 1.5, 1, 2.5},
                    {0, 0, 0, 0},
                    {0, 2, 1.1, 4},
                    {2, 0, 3, -4},
                },
                cpu_allocator);

        CHECK_MESSAGE(
            accessors_are_equal(weight_grad, correct),
            check_kv("weight_grad", format_accessor_w_contents(weight_grad)));
      }
    }
  }
}
