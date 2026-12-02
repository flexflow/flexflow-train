#include "utils/containers/chain_optional_values.h"
#include "test/utils/doctest/fmt/map.h"
#include "test/utils/doctest/fmt/optional.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("chain_optional_values") {
    SUBCASE("values contains std::nullopt") {
      std::map<int, std::optional<std::string>> input = {
          {1, "odd"},
          {2, std::nullopt},
          {3, "odd"},
      };

      std::optional<std::map<int, std::string>> result =
          chain_optional_values(input);
      std::optional<std::map<int, std::string>> correct = std::nullopt;

      CHECK(result == correct);
    }

    SUBCASE("values are all std::nullopt") {
      std::map<int, std::optional<std::string>> input = {
          {1, std::nullopt},
          {2, std::nullopt},
          {3, std::nullopt},
          {5, std::nullopt},
      };

      std::optional<std::map<int, std::string>> result =
          chain_optional_values(input);
      std::optional<std::map<int, std::string>> correct = std::nullopt;

      CHECK(result == correct);
    }

    SUBCASE("values does not contain std::nullopt") {
      std::map<int, std::optional<std::string>> input = {
          {1, "odd"},
          {2, "even"},
          {3, "odd"},
          {5, "odd"},
      };

      std::optional<std::map<int, std::string>> result =
          chain_optional_values(input);
      std::optional<std::map<int, std::string>> correct =
          std::map<int, std::string>{
              {1, "odd"},
              {2, "even"},
              {3, "odd"},
              {5, "odd"},
          };

      CHECK(result == correct);
    }

    SUBCASE("map is empty") {
      std::map<int, std::optional<std::string>> input = {};

      std::optional<std::map<int, std::string>> result =
          chain_optional_values(input);
      std::optional<std::map<int, std::string>> correct =
          std::map<int, std::string>{};

      CHECK(result == correct);
    }
  }
}
