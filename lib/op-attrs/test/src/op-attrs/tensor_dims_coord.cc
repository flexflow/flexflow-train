#include "op-attrs/tensor_dims_coord.h"
#include "test/utils/doctest/fmt/optional.h"
#include "utils/not_implemented.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("tensor_dims_coord_drop_dims") {
    TensorDimsCoord coord = TensorDimsCoord{
        FFOrdered{3_n, 5_n, 0_n, 1_n},
    };

    SUBCASE("removes dims specified to be dropped") {
      std::function<bool(ff_dim_t)> should_drop_dim = [](ff_dim_t d) {
        return d.value % 2_n == 0_n;
      };

      TensorDimsCoord result =
          tensor_dims_coord_drop_dims(coord, should_drop_dim);
      TensorDimsCoord correct = TensorDimsCoord{
          FFOrdered{5_n, 1_n},
      };

      CHECK(result == correct);
    }

    SUBCASE(
        "is identity function if no dimensions are specified to be dropped") {
      std::function<bool(ff_dim_t)> should_drop_dim = [](ff_dim_t d) {
        return false;
      };

      TensorDimsCoord result =
          tensor_dims_coord_drop_dims(coord, should_drop_dim);
      TensorDimsCoord correct = coord;

      CHECK(result == correct);
    }

    SUBCASE(
        "returns empty coord if all dimensions are specified to be dropped") {
      std::function<bool(ff_dim_t)> should_drop_dim = [](ff_dim_t d) {
        return true;
      };

      TensorDimsCoord result =
          tensor_dims_coord_drop_dims(coord, should_drop_dim);
      TensorDimsCoord correct = TensorDimsCoord{FFOrdered<nonnegative_int>{}};

      CHECK(result == correct);
    }
  }

  TEST_CASE("tensor_dims_coord_head") {
    SUBCASE("coord is empty") {
      TensorDimsCoord coord = TensorDimsCoord{
          FFOrdered<nonnegative_int>{},
      };

      std::optional<nonnegative_int> result = tensor_dims_coord_head(coord);
      std::optional<nonnegative_int> correct = std::nullopt;

      CHECK(result == correct);
    }

    SUBCASE("coord is not empty") {
      TensorDimsCoord coord = TensorDimsCoord{
          FFOrdered<nonnegative_int>{3_n, 5_n, 0_n, 1_n},
      };

      std::optional<nonnegative_int> result = tensor_dims_coord_head(coord);
      std::optional<nonnegative_int> correct = 3_n;

      CHECK(result == correct);
    }
  }

  TEST_CASE("tensor_dims_coord_tail") {
    SUBCASE("coord is empty") {
      TensorDimsCoord coord = TensorDimsCoord{
          FFOrdered<nonnegative_int>{},
      };

      std::optional<TensorDimsCoord> result = tensor_dims_coord_tail(coord);
      std::optional<TensorDimsCoord> correct = std::nullopt;

      CHECK(result == correct);
    }

    SUBCASE("coord is not empty") {
      TensorDimsCoord coord = TensorDimsCoord{
          FFOrdered<nonnegative_int>{3_n, 5_n, 0_n, 1_n},
      };

      std::optional<TensorDimsCoord> result = tensor_dims_coord_tail(coord);
      std::optional<TensorDimsCoord> correct = TensorDimsCoord{
          FFOrdered<nonnegative_int>{5_n, 0_n, 1_n},
      };

      CHECK(result == correct);
    }
  }

  TEST_CASE("tensor_dims_coord_last") {
    SUBCASE("coord is empty") {
      TensorDimsCoord coord = TensorDimsCoord{
          FFOrdered<nonnegative_int>{},
      };

      std::optional<nonnegative_int> result = tensor_dims_coord_last(coord);
      std::optional<nonnegative_int> correct = std::nullopt;

      CHECK(result == correct);
    }

    SUBCASE("coord is not empty") {
      TensorDimsCoord coord = TensorDimsCoord{
          FFOrdered<nonnegative_int>{3_n, 5_n, 0_n, 1_n},
      };

      std::optional<nonnegative_int> result = tensor_dims_coord_last(coord);
      std::optional<nonnegative_int> correct = 1_n;

      CHECK(result == correct);
    }
  }

  TEST_CASE("tensor_dims_initial") {
    SUBCASE("coord is empty") {
      TensorDimsCoord coord = TensorDimsCoord{
          FFOrdered<nonnegative_int>{},
      };

      std::optional<TensorDimsCoord> result = tensor_dims_coord_initial(coord);
      std::optional<TensorDimsCoord> correct = std::nullopt;

      CHECK(result == correct);
    }

    SUBCASE("coord is not empty") {
      TensorDimsCoord coord = TensorDimsCoord{
          FFOrdered<nonnegative_int>{3_n, 5_n, 0_n, 1_n},
      };

      std::optional<TensorDimsCoord> result = tensor_dims_coord_initial(coord);
      std::optional<TensorDimsCoord> correct = TensorDimsCoord{
          FFOrdered<nonnegative_int>{3_n, 5_n, 0_n},
      };

      CHECK(result == correct);
    }
  }
}
