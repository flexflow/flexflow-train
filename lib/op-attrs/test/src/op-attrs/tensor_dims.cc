#include "op-attrs/tensor_dims.h"
#include "test/utils/doctest/fmt/optional.h"
#include "test/utils/doctest/fmt/set.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("tensor_dims_has_dim") {
    SUBCASE("nonempty tensor_dims") {
      TensorDims tensor_dims = TensorDims{FFOrdered{6_p, 9_p, 8_p}};

      SUBCASE("does have dim") {
        bool correct = true;
        SUBCASE("leading dim") {
          ff_dim_t dim = ff_dim_t{0_n};

          bool result = tensor_dims_has_dim(tensor_dims, dim);

          CHECK(result == correct);
        }

        SUBCASE("internal dim") {
          ff_dim_t dim = ff_dim_t{1_n};

          bool result = tensor_dims_has_dim(tensor_dims, dim);

          CHECK(result == correct);
        }

        SUBCASE("trailing dim") {
          ff_dim_t dim = ff_dim_t{2_n};

          bool result = tensor_dims_has_dim(tensor_dims, ff_dim_t{1_n});

          CHECK(result == correct);
        }
      }

      SUBCASE("dim is too large") {
        ff_dim_t dim = ff_dim_t{3_n};

        bool result = tensor_dims_has_dim(tensor_dims, dim);
        bool correct = false;

        CHECK(result == correct);
      }
    }

    SUBCASE("empty tensor_dims") {
      TensorDims tensor_dims = TensorDims{FFOrdered<positive_int>{}};
      ff_dim_t dim = ff_dim_t{0_n};

      bool result = tensor_dims_has_dim(tensor_dims, dim);
      bool correct = false;

      CHECK(result == correct);
    }
  }

  TEST_CASE("tensor_dims_is_broadcastable_to") {
    TensorDims goal = TensorDims{FFOrdered{1_p, 1_p, 4_p, 3_p}};

    SUBCASE("dims match") {
      bool result = tensor_dims_is_broadcastable_to(goal, goal);
      bool correct = true;

      CHECK(result == correct);
    }

    SUBCASE("curr only needs num_dims promotion") {
      TensorDims curr = TensorDims{FFOrdered{4_p, 3_p}};

      bool result = tensor_dims_is_broadcastable_to(curr, goal);
      bool correct = true;

      CHECK(result == correct);
    }

    SUBCASE("curr only needs dim expansion") {
      TensorDims curr = TensorDims{FFOrdered{1_p, 1_p, 1_p, 3_p}};

      bool result = tensor_dims_is_broadcastable_to(curr, goal);
      bool correct = true;

      CHECK(result == correct);
    }

    SUBCASE("curr needs both num_dims promotion and dim expansion") {
      TensorDims curr = TensorDims{FFOrdered{1_p, 3_p}};

      bool result = tensor_dims_is_broadcastable_to(curr, goal);
      bool correct = true;

      CHECK(result == correct);
    }

    SUBCASE("curr needs invalid dim promotion") {
      TensorDims curr = TensorDims{FFOrdered{1_p, 1_p, 2_p, 3_p}};

      bool result = tensor_dims_is_broadcastable_to(curr, goal);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("num_dims(goal) < num_dims(curr)") {
      TensorDims curr = TensorDims{FFOrdered{1_p, 1_p, 10_p, 4_p, 3_p}};

      bool result = tensor_dims_is_broadcastable_to(curr, goal);
      bool correct = false;

      CHECK(result == correct);
    }
  }

  TEST_CASE("get_tensor_dims_coord_set") {
    SUBCASE("TensorDims is not empty") {
      TensorDims input = TensorDims{
          FFOrdered{3_p, 1_p, 2_p},
      };

      std::set<TensorDimsCoord> result = get_tensor_dims_coord_set(input);
      std::set<TensorDimsCoord> correct = {
          TensorDimsCoord{FFOrdered{0_n, 0_n, 0_n}},
          TensorDimsCoord{FFOrdered{0_n, 0_n, 1_n}},
          TensorDimsCoord{FFOrdered{1_n, 0_n, 0_n}},
          TensorDimsCoord{FFOrdered{1_n, 0_n, 1_n}},
          TensorDimsCoord{FFOrdered{2_n, 0_n, 0_n}},
          TensorDimsCoord{FFOrdered{2_n, 0_n, 1_n}},
      };

      CHECK(result == correct);
    }

    SUBCASE("TensorDims is zero-dimensional") {
      TensorDims input = TensorDims{FFOrdered<positive_int>{}};

      std::set<TensorDimsCoord> result = get_tensor_dims_coord_set(input);
      std::set<TensorDimsCoord> correct = {
          TensorDimsCoord{FFOrdered<nonnegative_int>{}},
      };

      CHECK(result == correct);
    }
  }

  TEST_CASE("get_broadcast_target_dims(std::set<TensorDims>)") {
    TensorDims d1 = TensorDims{FFOrdered{1_p, 10_p, 4_p, 3_p}};

    TensorDims d2 = TensorDims{FFOrdered{10_p, 4_p, 1_p}};

    SUBCASE("has target in inputs") {
      TensorDims d3 = TensorDims{FFOrdered{1_p, 1_p, 4_p, 3_p}};

      std::optional<TensorDims> result =
          get_broadcast_target_dims({d1, d2, d3});
      std::optional<TensorDims> correct = d1;

      CHECK(result == correct);
    }

    SUBCASE("has no possible target") {
      TensorDims d3 = TensorDims{FFOrdered{1_p, 1_p, 1_p, 4_p}};

      std::optional<TensorDims> result =
          get_broadcast_target_dims({d1, d2, d3});
      std::optional<TensorDims> correct = std::nullopt;

      CHECK(result == correct);
    }

    SUBCASE("has possible target, but not in inputs") {
      TensorDims d3 = TensorDims{FFOrdered{1_p, 1_p, 1_p, 4_p, 3_p}};

      TensorDims possible_target =
          TensorDims{FFOrdered{1_p, 1_p, 10_p, 4_p, 3_p}};

      REQUIRE(tensor_dims_is_broadcastable_to(d1, possible_target));
      REQUIRE(tensor_dims_is_broadcastable_to(d2, possible_target));
      REQUIRE(tensor_dims_is_broadcastable_to(d3, possible_target));

      std::optional<TensorDims> result =
          get_broadcast_target_dims({d1, d2, d3});
      std::optional<TensorDims> correct = std::nullopt;

      CHECK(result == correct);
    }

    SUBCASE("inputs is empty") {
      std::optional<TensorDims> result = get_broadcast_target_dims({});
      std::optional<TensorDims> correct = std::nullopt;

      CHECK(result == correct);
    }

    SUBCASE("all inputs are same") {
      std::optional<TensorDims> result =
          get_broadcast_target_dims({d1, d1, d1, d1, d1});
      std::optional<TensorDims> correct = d1;

      CHECK(result == correct);
    }
  }

  TEST_CASE("tensor_dims_drop_dims") {
    TensorDims dims = TensorDims{
        FFOrdered{3_p, 5_p, 1_p, 2_p},
    };

    SUBCASE("removes dims specified to be dropped") {
      std::function<bool(ff_dim_t)> should_drop_dim = [](ff_dim_t d) {
        return d.value % 2_n == 0_n;
      };

      TensorDims result = tensor_dims_drop_dims(dims, should_drop_dim);
      TensorDims correct = TensorDims{
          FFOrdered{5_p, 2_p},
      };

      CHECK(result == correct);
    }

    SUBCASE(
        "is identity function if no dimensions are specified to be dropped") {
      std::function<bool(ff_dim_t)> should_drop_dim = [](ff_dim_t d) {
        return false;
      };

      TensorDims result = tensor_dims_drop_dims(dims, should_drop_dim);
      TensorDims correct = dims;

      CHECK(result == correct);
    }

    SUBCASE(
        "returns empty dims if all dimensions are specified to be dropped") {
      std::function<bool(ff_dim_t)> should_drop_dim = [](ff_dim_t d) {
        return true;
      };

      TensorDims result = tensor_dims_drop_dims(dims, should_drop_dim);
      TensorDims correct = TensorDims{FFOrdered<positive_int>{}};

      CHECK(result == correct);
    }
  }

  TEST_CASE("concat_tensor_dims") {
    SUBCASE("inputs are nonempty") {
      TensorDims lhs = TensorDims{
          FFOrdered{3_p, 5_p, 1_p, 2_p},
      };

      TensorDims rhs = TensorDims{
          FFOrdered{3_p, 4_p},
      };

      TensorDims result = concat_tensor_dims(lhs, rhs);
      TensorDims correct = TensorDims{
          FFOrdered{3_p, 5_p, 1_p, 2_p, 3_p, 4_p},
      };

      CHECK(result == correct);
    }

    SUBCASE("inputs are empty") {
      TensorDims lhs = TensorDims{FFOrdered<positive_int>{}};

      TensorDims rhs = TensorDims{FFOrdered<positive_int>{}};

      TensorDims result = concat_tensor_dims(lhs, rhs);
      TensorDims correct = TensorDims{FFOrdered<positive_int>{}};

      CHECK(result == correct);
    }
  }

  TEST_CASE("tensor_dims_get_shared_leading_dims") {
    SUBCASE("input has size 0") {
      std::set<TensorDims> inputs = {};

      CHECK_THROWS(tensor_dims_get_shared_leading_dims(inputs));
    }

    SUBCASE("input has size 1") {
      std::set<TensorDims> inputs = {
          TensorDims{
              FFOrdered<positive_int>{8_p, 1_p, 3_p, 3_p, 8_p, 1_p, 3_p, 4_p},
          },
      };

      TensorDims result = tensor_dims_get_shared_leading_dims(inputs);
      TensorDims correct = TensorDims{
          FFOrdered<positive_int>{8_p, 1_p, 3_p, 3_p, 8_p, 1_p, 3_p, 4_p},
      };

      CHECK(result == correct);
    }

    SUBCASE("input has size > 2") {
      std::set<TensorDims> inputs = {
          TensorDims{
              FFOrdered<positive_int>{8_p, 1_p, 3_p, 3_p, 8_p, 1_p, 3_p, 4_p},
          },
          TensorDims{
              FFOrdered<positive_int>{8_p, 1_p, 2_p, 3_p, 8_p, 1_p, 3_p, 4_p},
          },
          TensorDims{
              FFOrdered<positive_int>{8_p, 1_p, 3_p, 2_p, 8_p, 1_p, 3_p, 4_p},
          },
      };

      TensorDims result = tensor_dims_get_shared_leading_dims(inputs);
      TensorDims correct = TensorDims{
          FFOrdered<positive_int>{8_p, 1_p},
      };

      CHECK(result == correct);
    }

    SUBCASE("tensors have shared leading dims") {
      std::set<TensorDims> inputs = {
          TensorDims{
              FFOrdered<positive_int>{8_p, 1_p, 3_p, 3_p, 8_p, 1_p, 3_p, 4_p},
          },
          TensorDims{
              FFOrdered<positive_int>{8_p, 1_p, 3_p, 2_p, 6_p, 1_p, 3_p, 4_p},
          },
      };

      TensorDims result = tensor_dims_get_shared_leading_dims(inputs);
      TensorDims correct = TensorDims{
          FFOrdered<positive_int>{8_p, 1_p, 3_p},
      };

      CHECK(result == correct);
    }

    SUBCASE("tensors have shared leading when restricted to nontrivial dims, "
            "but not in general") {
      std::set<TensorDims> inputs = {
          TensorDims{
              FFOrdered<positive_int>{1_p, 3_p, 3_p, 8_p, 1_p, 3_p, 4_p},
          },
          TensorDims{
              FFOrdered<positive_int>{3_p, 2_p, 6_p, 1_p, 3_p, 4_p},
          },
      };

      TensorDims result = tensor_dims_get_shared_leading_dims(inputs);
      TensorDims correct = TensorDims{
          FFOrdered<positive_int>{},
      };

      CHECK(result == correct);
    }

    SUBCASE("tensor leading dims are completely different") {
      std::set<TensorDims> inputs = {
          TensorDims{
              FFOrdered<positive_int>{5_p, 3_p, 3_p, 8_p, 1_p, 3_p, 4_p},
          },
          TensorDims{
              FFOrdered<positive_int>{3_p, 3_p, 3_p, 8_p, 1_p, 3_p, 4_p},
          },
      };

      TensorDims result = tensor_dims_get_shared_leading_dims(inputs);
      TensorDims correct = TensorDims{
          FFOrdered<positive_int>{},
      };

      CHECK(result == correct);
    }

    SUBCASE("one tensor dims is empty") {
      std::set<TensorDims> inputs = {
          TensorDims{
              FFOrdered<positive_int>{5_p, 3_p, 3_p, 8_p, 1_p, 3_p, 4_p},
          },
          TensorDims{
              FFOrdered<positive_int>{},
          },
      };

      TensorDims result = tensor_dims_get_shared_leading_dims(inputs);
      TensorDims correct = TensorDims{
          FFOrdered<positive_int>{},
      };

      CHECK(result == correct);
    }

    SUBCASE("all tensor dims are empty") {
      std::set<TensorDims> inputs = {
          TensorDims{
              FFOrdered<positive_int>{},
          },
          TensorDims{
              FFOrdered<positive_int>{},
          },
      };

      TensorDims result = tensor_dims_get_shared_leading_dims(inputs);
      TensorDims correct = TensorDims{
          FFOrdered<positive_int>{},
      };

      CHECK(result == correct);
    }
  }

  TEST_CASE("tensor_dims_remove_leading_dims") {
    TensorDims tensor_dims = TensorDims{
        FFOrdered<positive_int>{8_p, 3_p, 3_p, 8_p, 1_p, 3_p, 4_p},
    };

    SUBCASE("leading dims match") {
      TensorDims leading_dims = TensorDims{
          FFOrdered<positive_int>{8_p, 3_p},
      };

      TensorDims result =
          tensor_dims_remove_leading_dims(tensor_dims, leading_dims);
      TensorDims correct = TensorDims{
          FFOrdered<positive_int>{3_p, 8_p, 1_p, 3_p, 4_p},
      };

      CHECK(result == correct);
    }

    SUBCASE("leading dims do not match") {
      TensorDims leading_dims = TensorDims{
          FFOrdered<positive_int>{8_p, 1_p},
      };

      CHECK_THROWS(tensor_dims_remove_leading_dims(tensor_dims, leading_dims));
    }

    SUBCASE("leading dims are empty") {
      TensorDims leading_dims = TensorDims{
          FFOrdered<positive_int>{},
      };

      TensorDims result =
          tensor_dims_remove_leading_dims(tensor_dims, leading_dims);
      TensorDims correct = tensor_dims;

      CHECK(result == correct);
    }

    SUBCASE("same number input dims as leading dims") {
      TensorDims leading_dims = tensor_dims;

      TensorDims result =
          tensor_dims_remove_leading_dims(tensor_dims, leading_dims);
      TensorDims correct = TensorDims{
          FFOrdered<positive_int>{},
      };

      CHECK(result == correct);
    }

    SUBCASE("fewer input dims than leading dims") {
      TensorDims leading_dims = TensorDims{
          FFOrdered<positive_int>{8_p, 3_p, 3_p, 8_p, 1_p, 3_p, 4_p, 1_p},
      };

      CHECK_THROWS(tensor_dims_remove_leading_dims(tensor_dims, leading_dims));
    }

    SUBCASE("input dims are empty") {
      TensorDims empty_dims = TensorDims{
          FFOrdered<positive_int>{},
      };

      TensorDims result =
          tensor_dims_remove_leading_dims(empty_dims, empty_dims);
      TensorDims correct = empty_dims;

      CHECK(result == correct);
    }
  }

  TEST_CASE("tensor_dims_remove_trailing_dims") {
    TensorDims tensor_dims = TensorDims{
        FFOrdered<positive_int>{4_p, 3_p, 1_p, 8_p, 3_p, 3_p, 8_p},
    };

    SUBCASE("trailing dims match") {
      TensorDims trailing_dims = TensorDims{
          FFOrdered<positive_int>{3_p, 8_p},
      };

      TensorDims result =
          tensor_dims_remove_trailing_dims(tensor_dims, trailing_dims);
      TensorDims correct = TensorDims{
          FFOrdered<positive_int>{4_p, 3_p, 1_p, 8_p, 3_p},
      };

      CHECK(result == correct);
    }

    SUBCASE("trailing dims do not match") {
      TensorDims trailing_dims = TensorDims{
          FFOrdered<positive_int>{1_p, 8_p},
      };

      CHECK_THROWS(
          tensor_dims_remove_trailing_dims(tensor_dims, trailing_dims));
    }

    SUBCASE("trailing dims are empty") {
      TensorDims trailing_dims = TensorDims{
          FFOrdered<positive_int>{},
      };

      TensorDims result =
          tensor_dims_remove_trailing_dims(tensor_dims, trailing_dims);
      TensorDims correct = tensor_dims;

      CHECK(result == correct);
    }

    SUBCASE("same number input dims as trailing dims") {
      TensorDims trailing_dims = tensor_dims;

      TensorDims result =
          tensor_dims_remove_trailing_dims(tensor_dims, trailing_dims);
      TensorDims correct = TensorDims{
          FFOrdered<positive_int>{},
      };

      CHECK(result == correct);
    }

    SUBCASE("fewer input dims than trailing dims") {
      TensorDims trailing_dims = TensorDims{
          FFOrdered<positive_int>{1_p, 4_p, 3_p, 1_p, 8_p, 3_p, 3_p, 8_p},
      };

      CHECK_THROWS(
          tensor_dims_remove_trailing_dims(tensor_dims, trailing_dims));
    }

    SUBCASE("input dims are empty") {
      TensorDims empty_dims = TensorDims{
          FFOrdered<positive_int>{},
      };

      TensorDims result =
          tensor_dims_remove_trailing_dims(empty_dims, empty_dims);
      TensorDims correct = empty_dims;

      CHECK(result == correct);
    }
  }
}
