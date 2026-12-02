#include "utils/containers/try_transform.h"
#include "test/utils/doctest/fmt/optional.h"
#include "test/utils/doctest/fmt/set.h"
#include <doctest/doctest.h>
#include <libassert/assert.hpp>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("try_transform for set") {
    SUBCASE("one value returns std::nullopt") {
      std::set<int> input = {2, 0, 3, 5};

      std::optional<std::set<std::string>> result =
          try_transform(input, [&](int x) -> std::optional<std::string> {
            if (x == 3) {
              return std::nullopt;
            } else {
              return std::to_string(x);
            }
          });

      std::optional<std::set<std::string>> correct = std::nullopt;

      CHECK(result == correct);
    }

    SUBCASE("all values return std::nullopt") {
      std::set<int> input = {2, 0, 3, 5};

      std::optional<std::set<std::string>> result =
          try_transform(input, [&](int x) -> std::optional<std::string> {
            return std::nullopt;
          });

      std::optional<std::set<std::string>> correct = std::nullopt;

      CHECK(result == correct);
    }

    SUBCASE("no values return std::nullopt") {
      std::set<int> input = {2, 0, 3, 5};

      std::optional<std::set<std::string>> result =
          try_transform(input, [&](int x) -> std::optional<std::string> {
            return std::to_string(x);
          });

      std::optional<std::set<std::string>> correct =
          std::set<std::string>{"2", "0", "3", "5"};

      CHECK(result == correct);
    }

    SUBCASE("input is empty") {
      std::set<int> input = {};

      std::optional<std::set<std::string>> result = try_transform(
          input, [&](int x) -> std::optional<std::string> { PANIC(); });

      std::optional<std::set<std::string>> correct = std::set<std::string>{};

      CHECK(result == correct);
    }
  }
}
