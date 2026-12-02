#include "utils/containers/copy_and_transform.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("copy_and_transform") {
    int input = 0;

    int result = copy_and_transform(input, [&](int x) -> int { return x + 1; });

    int correct = 1;

    CHECK(input == 0);
    CHECK(result == correct);
  }
}
