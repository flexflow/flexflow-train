#include "kernels/tensor_accessor_reshape.h"
#include "kernels/accessors_are_equal.h"
#include "kernels/create_accessor_with_contents.h"
#include "kernels/format_accessor_contents.h"
#include "kernels/local_cpu_allocator.h"
#include "test/utils/doctest/check_kv.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("tensor_accessor_reshape") {
    Allocator cpu_allocator = create_local_cpu_memory_allocator();

    GenericTensorAccessorR input = create_3d_accessor_r_with_contents<float>(
        {
            {
                {3, 3, 6},
                {2, 1, 5},
                {1, 2, -2},
                {8, 0.5, -3},
            },
            {
                {5, 1, -2},
                {-8, 0, -1},
                {0.25, -0.3, -2},
                {0, -1, -5},
            },
        },
        cpu_allocator);

    SUBCASE("output dims are the same as input dims") {
      TensorDims target_dims = TensorDims{
          FFOrdered<positive_int>{
              2_p,
              4_p,
              3_p,
          },
      };

      GenericTensorAccessorW result =
          tensor_accessor_reshape(input, target_dims, cpu_allocator);

      GenericTensorAccessorR correct =
          create_3d_accessor_r_with_contents<float>(
              {
                  {
                      {3, 3, 6},
                      {2, 1, 5},
                      {1, 2, -2},
                      {8, 0.5, -3},
                  },
                  {
                      {5, 1, -2},
                      {-8, 0, -1},
                      {0.25, -0.3, -2},
                      {0, -1, -5},
                  },
              },
              cpu_allocator);

      CHECK_MESSAGE(accessors_are_equal(result, correct),
                    check_kv("result=", format_accessor_w_contents(result)));
    }

    SUBCASE("changes number of elements") {
      TensorDims target_dims = TensorDims{
          FFOrdered<positive_int>{
              2_p,
              5_p,
              3_p,
          },
      };

      CHECK_THROWS(tensor_accessor_reshape(input, target_dims, cpu_allocator));
    }

    SUBCASE("fuses dimensions") {
      TensorDims target_dims = TensorDims{
          FFOrdered<positive_int>{
              2_p,
              12_p,
          },
      };

      GenericTensorAccessorW result =
          tensor_accessor_reshape(input, target_dims, cpu_allocator);

      GenericTensorAccessorR correct =
          create_2d_accessor_r_with_contents<float>(
              {
                  {3, 3, 6, 2, 1, 5, 1, 2, -2, 8, 0.5, -3},
                  {5, 1, -2, -8, 0, -1, 0.25, -0.3, -2, 0, -1, -5},
              },
              cpu_allocator);

      CHECK_MESSAGE(accessors_are_equal(result, correct),
                    check_kv("result=", format_accessor_w_contents(result)));
    }

    SUBCASE("splits dimensions") {
      TensorDims target_dims = TensorDims{
          FFOrdered<positive_int>{
              2_p,
              2_p,
              2_p,
              3_p,
          },
      };

      GenericTensorAccessorW result =
          tensor_accessor_reshape(input, target_dims, cpu_allocator);

      GenericTensorAccessorR correct =
          create_4d_accessor_r_with_contents<float>(
              {
                  {
                      {
                          {3, 3, 6},
                          {2, 1, 5},
                      },
                      {
                          {1, 2, -2},
                          {8, 0.5, -3},
                      },
                  },
                  {
                      {
                          {5, 1, -2},
                          {-8, 0, -1},
                      },
                      {
                          {0.25, -0.3, -2},
                          {0, -1, -5},
                      },
                  },
              },
              cpu_allocator);

      CHECK_MESSAGE(accessors_are_equal(result, correct),
                    check_kv("result=", format_accessor_w_contents(result)));
    }

    SUBCASE("reorders dimensions") {
      TensorDims target_dims = TensorDims{
          FFOrdered<positive_int>{
              2_p,
              3_p,
              4_p,
          },
      };

      GenericTensorAccessorW result =
          tensor_accessor_reshape(input, target_dims, cpu_allocator);

      GenericTensorAccessorR correct =
          create_3d_accessor_r_with_contents<float>(
              {
                  {
                      {3, 3, 6, 2},
                      {1, 5, 1, 2},
                      {-2, 8, 0.5, -3},
                  },
                  {
                      {5, 1, -2, -8},
                      {0, -1, 0.25, -0.3},
                      {-2, 0, -1, -5},
                  },
              },
              cpu_allocator);

      CHECK_MESSAGE(accessors_are_equal(result, correct),
                    check_kv("result=", format_accessor_w_contents(result)));
    }

    SUBCASE("does not just fuse and split dimensions") {
      TensorDims target_dims = TensorDims{
          FFOrdered<positive_int>{
              4_p,
              6_p,
          },
      };

      GenericTensorAccessorW result =
          tensor_accessor_reshape(input, target_dims, cpu_allocator);

      GenericTensorAccessorR correct =
          create_2d_accessor_r_with_contents<float>(
              {
                  {3, 3, 6, 2, 1, 5},
                  {1, 2, -2, 8, 0.5, -3},
                  {5, 1, -2, -8, 0, -1},
                  {0.25, -0.3, -2, 0, -1, -5},
              },
              cpu_allocator);

      CHECK_MESSAGE(accessors_are_equal(result, correct),
                    check_kv("result=", format_accessor_w_contents(result)));
    }
  }
}
