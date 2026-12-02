#include "utils/binary_relation/binary_relation_invert.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("binary_relation_invert") {
    SUBCASE("relation is one-to-many") {
      BinaryRelation<int, std::string> rel = {
          {1, "one"},
          {1, "ONE"},
          {2, "two"},
      };

      BinaryRelation<std::string, int> result = binary_relation_invert(rel);
      BinaryRelation<std::string, int> correct = {
          {"one", 1},
          {"ONE", 1},
          {"two", 2},
      };

      CHECK(result == correct);
    }

    SUBCASE("relation is many-to-one") {
      BinaryRelation<int, std::string> rel = {
          {1, "one"},
          {10, "one"},
          {2, "two"},
      };

      BinaryRelation<std::string, int> result = binary_relation_invert(rel);
      BinaryRelation<std::string, int> correct = {
          {"one", 1},
          {"one", 10},
          {"two", 2},
      };

      CHECK(result == correct);
    }

    SUBCASE("relation is one-to-one") {
      BinaryRelation<int, std::string> rel = {
          {1, "one"},
          {2, "two"},
      };

      BinaryRelation<std::string, int> result = binary_relation_invert(rel);
      BinaryRelation<std::string, int> correct = {
          {"one", 1},
          {"two", 2},
      };

      CHECK(result == correct);
    }

    SUBCASE("relation is many-to-many") {
      BinaryRelation<int, std::string> rel = {
          {1, "one"},
          {1, "ONE"},
          {10, "one"},
          {10, "ONE"},
          {2, "two"},
      };

      BinaryRelation<std::string, int> result = binary_relation_invert(rel);
      BinaryRelation<std::string, int> correct = {
          {"one", 1},
          {"ONE", 1},
          {"one", 10},
          {"ONE", 10},
          {"two", 2},
      };

      CHECK(result == correct);
    }

    SUBCASE("relation is empty") {
      BinaryRelation<int, std::string> rel = {};

      BinaryRelation<std::string, int> result = binary_relation_invert(rel);
      BinaryRelation<std::string, int> correct = {};

      CHECK(result == correct);
    }
  }
}
