#include "utils/inclusive_interval.h"
#include "test/utils/rapidcheck/doctest.h"
#include "utils/positive_int/positive_int.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("InclusiveInterval json serialization and deserialization") {
    RC_SUBCASE([](InclusiveInterval<positive_int> const &original) -> bool {
      nlohmann::json serialized = original;
      InclusiveInterval deserialized =
          serialized.get<InclusiveInterval<positive_int>>();

      return deserialized == original;
    });
  }

  TEST_CASE("Arbitrary<InclusiveInterval<T>>") {
    RC_SUBCASE([](InclusiveInterval<positive_int> const &) {});
  }
}
