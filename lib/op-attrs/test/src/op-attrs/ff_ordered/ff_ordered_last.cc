#include "op-attrs/ff_ordered/ff_ordered_last.h"
#include "test/utils/doctest/fmt/optional.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("ff_ordered_last") {
    SUBCASE("input is empty") {
      FFOrdered<int> input = FFOrdered<int>{};

      std::optional<int> result = ff_ordered_last(input);
      std::optional<int> correct = std::nullopt;

      CHECK(result == correct);
    }

    SUBCASE("input is not empty") {
      FFOrdered<int> input = FFOrdered<int>{
          1,
          0,
          1,
          2,
          0,
      };

      std::optional<int> result = ff_ordered_last(input);
      std::optional<int> correct = 0;

      CHECK(result == correct);
    }
  }
}
