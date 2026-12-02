#include "utils/containers/copy_with_modification.h"
#include "test/utils/doctest/fmt/pair.h"
#include <doctest/doctest.h>
#include <utility>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("copy_with_modification") {
    std::pair<int, int> input = {3, 5};

    std::pair<int, int> result = copy_with_modification(
        input, [&](std::pair<int, int> &p) -> void { p.second += 2; });

    std::pair<int, int> correct_input = {3, 5};
    std::pair<int, int> correct_result = {3, 7};

    CHECK(input == correct_input);
    CHECK(result == correct_result);
  }
}
