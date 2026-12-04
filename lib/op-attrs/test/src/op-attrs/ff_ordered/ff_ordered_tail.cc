#include "op-attrs/ff_ordered/ff_ordered_tail.h"
#include "test/utils/doctest/fmt/optional.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("ff_ordered_tail") {
    SUBCASE("input is empty") {
      FFOrdered<int> input = FFOrdered<int>{};

      std::optional<FFOrdered<int>> result = ff_ordered_tail(input);
      std::optional<FFOrdered<int>> correct = std::nullopt;

      CHECK(result == correct);
    }

    SUBCASE("input is not empty") {
      FFOrdered<int> input = FFOrdered<int>{
          1,
          3,
          1,
          0,
          1,
          0,
          2,
      };

      std::optional<FFOrdered<int>> result = ff_ordered_tail(input);
      std::optional<FFOrdered<int>> correct = FFOrdered<int>{
          3,
          1,
          0,
          1,
          0,
          2,
      };

      CHECK(result == correct);
    }
  }
}
