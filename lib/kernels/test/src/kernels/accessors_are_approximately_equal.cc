#include "kernels/accessors_are_approximately_equal.h"
#include "kernels/create_accessor_with_contents.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("accessors_are_approximately_equal") {
    Allocator cpu_allocator = create_local_cpu_memory_allocator();

    SUBCASE("datatype is FLOAT") {
      GenericTensorAccessorR lhs = create_2d_accessor_r_with_contents<float>(
          {
              {1, 2},
              {3, 4},
          },
          cpu_allocator);

      SUBCASE("accessors are the same") {
        CHECK(accessors_are_approximately_equal(lhs, lhs));
      }

      SUBCASE("accessors are very different") {
        GenericTensorAccessorR rhs = create_2d_accessor_r_with_contents<float>(
            {
                {1, 2},
                {4, 4},
            },
            cpu_allocator);

        CHECK_FALSE(accessors_are_approximately_equal(lhs, rhs));
      }

      SUBCASE("accessors are within the error margin") {
        GenericTensorAccessorR rhs = create_2d_accessor_r_with_contents<float>(
            {
                {1, 2},
                {3.001, 4},
            },
            cpu_allocator);

        CHECK(accessors_are_approximately_equal(lhs, rhs, 0.0005));
      }
    }

    SUBCASE("datatype is INT32") {
      GenericTensorAccessorR lhs = create_2d_accessor_r_with_contents<int32_t>(
          {
              {1, 2},
              {3, 4},
          },
          cpu_allocator);

      SUBCASE("accessors are the same") {
        CHECK(accessors_are_approximately_equal(lhs, lhs));
      }

      SUBCASE("accessors are different") {
        GenericTensorAccessorR rhs =
            create_2d_accessor_r_with_contents<int32_t>(
                {
                    {1, 2},
                    {4, 4},
                },
                cpu_allocator);

        CHECK_FALSE(accessors_are_approximately_equal(lhs, rhs));
      }

      SUBCASE("error margin is ignored for exact types") {
        GenericTensorAccessorR rhs =
            create_2d_accessor_r_with_contents<int32_t>(
                {
                    {1, 2},
                    {3, 4},
                },
                cpu_allocator);

        CHECK(accessors_are_approximately_equal(lhs, rhs, 10.0));
      }
    }
  }
}
