#include "utils/orthotope/dim_coord_relation_is_k_unique_for_exactly_one_dimension.h"
#include "utils/fmt/map.h"
#include "utils/fmt/optional.h"
#include "utils/fmt/pair.h"
#include "utils/json/optional.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

static DimCoord<int> coord_2d(int x1, int x2) {
  return DimCoord<int>{
      std::map<int, nonnegative_int>{
          {1, nonnegative_int{x1}},
          {2, nonnegative_int{x2}},
      },
  };
}

static DimCoord<int> coord_3d(int x1, int x2, int x3) {
  return DimCoord<int>{
      std::map<int, nonnegative_int>{
          {1, nonnegative_int{x1}},
          {2, nonnegative_int{x2}},
          {3, nonnegative_int{x3}},
      },
  };
}

static DimCoord<int> coord_3d_relabelled(int x1, int x2, int x3) {
  return DimCoord<int>{
      std::map<int, nonnegative_int>{
          {4, nonnegative_int{x1}},
          {5, nonnegative_int{x2}},
          {6, nonnegative_int{x3}},
      },
  };
}

static BinaryRelation<DimCoord<int>, DimCoord<int>>
    example_biunique_between_all_dimensions() {
  BinaryRelation<DimCoord<int>, DimCoord<int>> rel = {
      {coord_3d(0, 0, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 1), coord_3d(0, 0, 1)},
      {coord_3d(1, 0, 0), coord_3d(1, 0, 0)},
      {coord_3d(1, 0, 1), coord_3d(1, 0, 1)},
  };

  return rel;
}

static BinaryRelation<DimCoord<int>, DimCoord<int>>
    example_biunique_between_all_dimensions_but_dim_idxs_permuted() {
  BinaryRelation<DimCoord<int>, DimCoord<int>> rel = {
      {coord_3d(0, 0, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 1), coord_3d(0, 1, 0)},
      {coord_3d(1, 0, 0), coord_3d(1, 0, 0)},
      {coord_3d(1, 0, 1), coord_3d(1, 1, 0)},
  };

  return rel;
}

static BinaryRelation<DimCoord<int>, DimCoord<int>>
    example_biunique_between_all_but_one_where_inconsistent_left_k() {
  BinaryRelation<DimCoord<int>, DimCoord<int>> rel = {
      {coord_3d(0, 0, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 1), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 2), coord_3d(0, 0, 1)},
      {coord_3d(0, 0, 3), coord_3d(0, 0, 1)},
      {coord_3d(0, 0, 4), coord_3d(0, 0, 1)},
  };

  return rel;
}

static BinaryRelation<DimCoord<int>, DimCoord<int>>
    example_biunique_between_all_but_one_where_inconsistent_right_k() {
  BinaryRelation<DimCoord<int>, DimCoord<int>> rel = {
      {coord_3d(0, 0, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 0), coord_3d(0, 0, 1)},
      {coord_3d(0, 0, 1), coord_3d(0, 0, 2)},
      {coord_3d(0, 0, 1), coord_3d(0, 0, 3)},
      {coord_3d(0, 0, 1), coord_3d(0, 0, 4)},
  };

  return rel;
}

static BinaryRelation<DimCoord<int>, DimCoord<int>>
    example_biunique_between_all_but_la_to_ra_left_k() {
  BinaryRelation<DimCoord<int>, DimCoord<int>> rel = {
      {coord_3d(0, 0, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 1), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 2), coord_3d(0, 0, 1)},
      {coord_3d(0, 0, 3), coord_3d(0, 0, 1)},
      {coord_3d(0, 1, 0), coord_3d(0, 1, 0)},
      {coord_3d(0, 1, 1), coord_3d(0, 1, 0)},
      {coord_3d(0, 1, 2), coord_3d(0, 1, 1)},
      {coord_3d(0, 1, 3), coord_3d(0, 1, 1)},
  };

  return rel;
}

static BinaryRelation<DimCoord<int>, DimCoord<int>>
    example_biunique_between_all_but_la_to_rb_left_k() {
  BinaryRelation<DimCoord<int>, DimCoord<int>> rel = {
      {coord_3d(0, 0, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 1), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 2), coord_3d(1, 0, 0)},
      {coord_3d(0, 0, 3), coord_3d(1, 0, 0)},
      {coord_3d(0, 1, 0), coord_3d(0, 1, 0)},
      {coord_3d(0, 1, 1), coord_3d(0, 1, 0)},
      {coord_3d(0, 1, 2), coord_3d(1, 1, 0)},
      {coord_3d(0, 1, 3), coord_3d(0, 1, 0)},
  };

  return rel;
}

static BinaryRelation<DimCoord<int>, DimCoord<int>>
    example_biunique_between_all_but_la_to_ra_right_k() {
  return binary_relation_invert(
      example_biunique_between_all_but_la_to_ra_left_k());
}

static BinaryRelation<DimCoord<int>, DimCoord<int>>
    example_biunique_between_all_but_la_to_rb_right_k() {
  return binary_relation_invert(
      example_biunique_between_all_but_la_to_rb_left_k());
}

static BinaryRelation<DimCoord<int>, DimCoord<int>>
    example_biunique_between_all_but_la_to_ra_and_lb_to_rb_where_left_k() {
  BinaryRelation<DimCoord<int>, DimCoord<int>> rel = {
      {coord_3d(0, 0, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 1), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 2), coord_3d(0, 0, 1)},
      {coord_3d(0, 0, 3), coord_3d(0, 0, 1)},
      {coord_3d(0, 0, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 1), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 2), coord_3d(0, 0, 1)},
      {coord_3d(0, 0, 3), coord_3d(0, 0, 1)},
      {coord_3d(0, 1, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 1, 1), coord_3d(0, 0, 0)},
      {coord_3d(0, 1, 2), coord_3d(0, 0, 1)},
      {coord_3d(0, 1, 3), coord_3d(0, 0, 1)},
      {coord_3d(0, 1, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 1, 1), coord_3d(0, 0, 0)},
      {coord_3d(0, 1, 2), coord_3d(0, 0, 1)},
      {coord_3d(0, 1, 3), coord_3d(0, 0, 1)},
      {coord_3d(0, 2, 0), coord_3d(0, 1, 0)},
      {coord_3d(0, 2, 1), coord_3d(0, 1, 0)},
      {coord_3d(0, 2, 2), coord_3d(0, 1, 1)},
      {coord_3d(0, 2, 3), coord_3d(0, 1, 1)},
      {coord_3d(0, 2, 0), coord_3d(0, 1, 0)},
      {coord_3d(0, 2, 1), coord_3d(0, 1, 0)},
      {coord_3d(0, 2, 2), coord_3d(0, 1, 1)},
      {coord_3d(0, 2, 3), coord_3d(0, 1, 1)},
      {coord_3d(0, 3, 0), coord_3d(0, 1, 0)},
      {coord_3d(0, 3, 1), coord_3d(0, 1, 0)},
      {coord_3d(0, 3, 2), coord_3d(0, 1, 1)},
      {coord_3d(0, 3, 3), coord_3d(0, 1, 1)},
      {coord_3d(0, 3, 0), coord_3d(0, 1, 0)},
      {coord_3d(0, 3, 1), coord_3d(0, 1, 0)},
      {coord_3d(0, 3, 2), coord_3d(0, 1, 1)},
      {coord_3d(0, 3, 3), coord_3d(0, 1, 1)},
  };

  return rel;
}

static BinaryRelation<DimCoord<int>, DimCoord<int>>
    example_biunique_between_all_but_la_to_rb_and_lb_to_ra_where_left_k() {
  BinaryRelation<DimCoord<int>, DimCoord<int>> rel = {
      {coord_3d(0, 0, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 1), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 2), coord_3d(0, 1, 0)},
      {coord_3d(0, 0, 3), coord_3d(0, 1, 0)},
      {coord_3d(0, 0, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 1), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 2), coord_3d(0, 1, 0)},
      {coord_3d(0, 0, 3), coord_3d(0, 1, 0)},
      {coord_3d(0, 1, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 1, 1), coord_3d(0, 0, 0)},
      {coord_3d(0, 1, 2), coord_3d(0, 1, 0)},
      {coord_3d(0, 1, 3), coord_3d(0, 1, 0)},
      {coord_3d(0, 1, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 1, 1), coord_3d(0, 0, 0)},
      {coord_3d(0, 1, 2), coord_3d(0, 1, 0)},
      {coord_3d(0, 1, 3), coord_3d(0, 1, 0)},
      {coord_3d(0, 2, 0), coord_3d(0, 0, 1)},
      {coord_3d(0, 2, 1), coord_3d(0, 0, 1)},
      {coord_3d(0, 2, 2), coord_3d(0, 1, 1)},
      {coord_3d(0, 2, 3), coord_3d(0, 1, 1)},
      {coord_3d(0, 2, 0), coord_3d(0, 0, 1)},
      {coord_3d(0, 2, 1), coord_3d(0, 0, 1)},
      {coord_3d(0, 2, 2), coord_3d(0, 1, 1)},
      {coord_3d(0, 2, 3), coord_3d(0, 1, 1)},
      {coord_3d(0, 3, 0), coord_3d(0, 0, 1)},
      {coord_3d(0, 3, 1), coord_3d(0, 0, 1)},
      {coord_3d(0, 3, 2), coord_3d(0, 1, 1)},
      {coord_3d(0, 3, 3), coord_3d(0, 1, 1)},
      {coord_3d(0, 3, 0), coord_3d(0, 0, 1)},
      {coord_3d(0, 3, 1), coord_3d(0, 0, 1)},
      {coord_3d(0, 3, 2), coord_3d(0, 1, 1)},
      {coord_3d(0, 3, 3), coord_3d(0, 1, 1)},
  };

  return rel;
}

static BinaryRelation<DimCoord<int>, DimCoord<int>>
    example_biunique_between_all_but_la_to_ra_and_lb_to_ra_where_left_k() {
  BinaryRelation<DimCoord<int>, DimCoord<int>> rel = {
      {coord_3d(0, 0, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 1), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 2), coord_3d(0, 0, 1)},
      {coord_3d(0, 0, 3), coord_3d(0, 0, 1)},
      {coord_3d(0, 0, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 1), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 2), coord_3d(0, 0, 1)},
      {coord_3d(0, 0, 3), coord_3d(0, 0, 1)},
      {coord_3d(0, 1, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 1, 1), coord_3d(0, 0, 0)},
      {coord_3d(0, 1, 2), coord_3d(0, 0, 1)},
      {coord_3d(0, 1, 3), coord_3d(0, 0, 1)},
      {coord_3d(0, 1, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 1, 1), coord_3d(0, 0, 0)},
      {coord_3d(0, 1, 2), coord_3d(0, 0, 1)},
      {coord_3d(0, 1, 3), coord_3d(0, 0, 1)},
      {coord_3d(0, 2, 0), coord_3d(0, 0, 2)},
      {coord_3d(0, 2, 1), coord_3d(0, 0, 2)},
      {coord_3d(0, 2, 2), coord_3d(0, 0, 3)},
      {coord_3d(0, 2, 3), coord_3d(0, 0, 3)},
      {coord_3d(0, 2, 0), coord_3d(0, 0, 2)},
      {coord_3d(0, 2, 1), coord_3d(0, 0, 2)},
      {coord_3d(0, 2, 2), coord_3d(0, 0, 3)},
      {coord_3d(0, 2, 3), coord_3d(0, 0, 3)},
      {coord_3d(0, 3, 0), coord_3d(0, 0, 2)},
      {coord_3d(0, 3, 1), coord_3d(0, 0, 2)},
      {coord_3d(0, 3, 2), coord_3d(0, 0, 3)},
      {coord_3d(0, 3, 3), coord_3d(0, 0, 3)},
      {coord_3d(0, 3, 0), coord_3d(0, 0, 2)},
      {coord_3d(0, 3, 1), coord_3d(0, 0, 2)},
      {coord_3d(0, 3, 2), coord_3d(0, 0, 3)},
      {coord_3d(0, 3, 3), coord_3d(0, 0, 3)},
  };

  return rel;
}

static BinaryRelation<DimCoord<int>, DimCoord<int>>
    example_biunique_between_all_but_la_to_ra_and_lb_to_rb_where_right_k() {
  return binary_relation_invert(
      example_biunique_between_all_but_la_to_ra_and_lb_to_rb_where_left_k());
}

static BinaryRelation<DimCoord<int>, DimCoord<int>>
    example_biunique_between_all_but_la_to_rb_and_lb_to_ra_where_right_k() {
  return binary_relation_invert(
      example_biunique_between_all_but_la_to_rb_and_lb_to_ra_where_left_k());
}

static BinaryRelation<DimCoord<int>, DimCoord<int>>
    example_biunique_between_all_but_la_to_ra_and_la_to_rb_where_right_k() {
  return binary_relation_invert(
      example_biunique_between_all_but_la_to_ra_and_lb_to_ra_where_left_k());
}

static BinaryRelation<DimCoord<int>, DimCoord<int>>
    example_biunique_between_all_but_la_to_ra_where_left_k_and_lb_to_rb_where_right_k() {
  BinaryRelation<DimCoord<int>, DimCoord<int>> rel = {
      {coord_3d(0, 0, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 1), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 2), coord_3d(0, 0, 1)},
      {coord_3d(0, 0, 3), coord_3d(0, 0, 1)},
      {coord_3d(0, 0, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 1), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 2), coord_3d(0, 0, 1)},
      {coord_3d(0, 0, 3), coord_3d(0, 0, 1)},

      {coord_3d(0, 0, 0), coord_3d(0, 1, 0)},
      {coord_3d(0, 0, 1), coord_3d(0, 1, 0)},
      {coord_3d(0, 0, 2), coord_3d(0, 1, 1)},
      {coord_3d(0, 0, 3), coord_3d(0, 1, 1)},
      {coord_3d(0, 0, 0), coord_3d(0, 1, 0)},
      {coord_3d(0, 0, 1), coord_3d(0, 1, 0)},
      {coord_3d(0, 0, 2), coord_3d(0, 1, 1)},
      {coord_3d(0, 0, 3), coord_3d(0, 1, 1)},

      {coord_3d(0, 1, 0), coord_3d(0, 2, 0)},
      {coord_3d(0, 1, 1), coord_3d(0, 2, 0)},
      {coord_3d(0, 1, 2), coord_3d(0, 2, 1)},
      {coord_3d(0, 1, 3), coord_3d(0, 2, 1)},
      {coord_3d(0, 1, 0), coord_3d(0, 2, 0)},
      {coord_3d(0, 1, 1), coord_3d(0, 2, 0)},
      {coord_3d(0, 1, 2), coord_3d(0, 2, 1)},
      {coord_3d(0, 1, 3), coord_3d(0, 2, 1)},

      {coord_3d(0, 1, 0), coord_3d(0, 3, 0)},
      {coord_3d(0, 1, 1), coord_3d(0, 3, 0)},
      {coord_3d(0, 1, 2), coord_3d(0, 3, 1)},
      {coord_3d(0, 1, 3), coord_3d(0, 3, 1)},
      {coord_3d(0, 1, 0), coord_3d(0, 3, 0)},
      {coord_3d(0, 1, 1), coord_3d(0, 3, 0)},
      {coord_3d(0, 1, 2), coord_3d(0, 3, 1)},
      {coord_3d(0, 1, 3), coord_3d(0, 3, 1)},
  };

  return rel;
}

static BinaryRelation<DimCoord<int>, DimCoord<int>>
    example_biunique_between_all_but_la_to_ra_where_left_k_and_lb_to_rb_where_inconsistent_left_k() {
  BinaryRelation<DimCoord<int>, DimCoord<int>> rel = {
      {coord_3d(0, 0, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 1), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 2), coord_3d(0, 0, 1)},
      {coord_3d(0, 0, 3), coord_3d(0, 0, 1)},
      {coord_3d(0, 0, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 1), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 2), coord_3d(0, 0, 1)},
      {coord_3d(0, 0, 3), coord_3d(0, 0, 1)},
      {coord_3d(0, 1, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 1, 1), coord_3d(0, 0, 0)},
      {coord_3d(0, 1, 2), coord_3d(0, 0, 1)},
      {coord_3d(0, 1, 3), coord_3d(0, 0, 1)},
      {coord_3d(0, 1, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 1, 1), coord_3d(0, 0, 0)},
      {coord_3d(0, 1, 2), coord_3d(0, 0, 1)},
      {coord_3d(0, 1, 3), coord_3d(0, 0, 1)},
      {coord_3d(0, 2, 0), coord_3d(0, 1, 0)},
      {coord_3d(0, 2, 1), coord_3d(0, 1, 0)},
      {coord_3d(0, 2, 2), coord_3d(0, 1, 1)},
      {coord_3d(0, 2, 3), coord_3d(0, 1, 1)},
      {coord_3d(0, 2, 0), coord_3d(0, 1, 0)},
      {coord_3d(0, 2, 1), coord_3d(0, 1, 0)},
      {coord_3d(0, 2, 2), coord_3d(0, 1, 1)},
      {coord_3d(0, 2, 3), coord_3d(0, 1, 1)},
      {coord_3d(0, 3, 0), coord_3d(0, 1, 0)},
      {coord_3d(0, 3, 1), coord_3d(0, 1, 0)},
      {coord_3d(0, 3, 2), coord_3d(0, 1, 1)},
      {coord_3d(0, 3, 3), coord_3d(0, 1, 1)},
      {coord_3d(0, 3, 0), coord_3d(0, 1, 0)},
      {coord_3d(0, 3, 1), coord_3d(0, 1, 0)},
      {coord_3d(0, 3, 2), coord_3d(0, 1, 1)},
      {coord_3d(0, 3, 3), coord_3d(0, 1, 1)},
      {coord_3d(0, 4, 0), coord_3d(0, 1, 0)},
      {coord_3d(0, 4, 1), coord_3d(0, 1, 0)},
      {coord_3d(0, 4, 2), coord_3d(0, 1, 1)},
      {coord_3d(0, 4, 3), coord_3d(0, 1, 1)},
      {coord_3d(0, 4, 0), coord_3d(0, 1, 0)},
      {coord_3d(0, 4, 1), coord_3d(0, 1, 0)},
      {coord_3d(0, 4, 2), coord_3d(0, 1, 1)},
      {coord_3d(0, 4, 3), coord_3d(0, 1, 1)},
  };

  return rel;
}

static BinaryRelation<DimCoord<int>, DimCoord<int>>
    example_biunique_between_all_but_la_to_ra_where_right_k_and_lb_to_rb_where_inconsistent_right_k() {
  BinaryRelation<DimCoord<int>, DimCoord<int>> rel = {
      {coord_3d(0, 0, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 0), coord_3d(0, 0, 1)},
      {coord_3d(0, 0, 1), coord_3d(0, 0, 2)},
      {coord_3d(0, 0, 1), coord_3d(0, 0, 3)},
      {coord_3d(0, 0, 0), coord_3d(0, 0, 0)},
      {coord_3d(0, 0, 0), coord_3d(0, 0, 1)},
      {coord_3d(0, 0, 1), coord_3d(0, 0, 2)},
      {coord_3d(0, 0, 1), coord_3d(0, 0, 3)},
      {coord_3d(0, 0, 0), coord_3d(0, 1, 0)},
      {coord_3d(0, 0, 0), coord_3d(0, 1, 1)},
      {coord_3d(0, 0, 1), coord_3d(0, 1, 2)},
      {coord_3d(0, 0, 1), coord_3d(0, 1, 3)},
      {coord_3d(0, 0, 0), coord_3d(0, 1, 0)},
      {coord_3d(0, 0, 0), coord_3d(0, 1, 1)},
      {coord_3d(0, 0, 1), coord_3d(0, 1, 2)},
      {coord_3d(0, 0, 1), coord_3d(0, 1, 3)},
      {coord_3d(0, 0, 2), coord_3d(0, 2, 0)},
      {coord_3d(0, 0, 2), coord_3d(0, 2, 1)},
      {coord_3d(0, 0, 3), coord_3d(0, 2, 2)},
      {coord_3d(0, 0, 3), coord_3d(0, 2, 3)},
      {coord_3d(0, 0, 2), coord_3d(0, 2, 0)},
      {coord_3d(0, 0, 2), coord_3d(0, 2, 1)},
      {coord_3d(0, 0, 3), coord_3d(0, 2, 2)},
      {coord_3d(0, 0, 3), coord_3d(0, 2, 3)},
      {coord_3d(0, 0, 2), coord_3d(0, 3, 0)},
      {coord_3d(0, 0, 2), coord_3d(0, 3, 1)},
      {coord_3d(0, 0, 3), coord_3d(0, 3, 2)},
      {coord_3d(0, 0, 3), coord_3d(0, 3, 3)},
      {coord_3d(0, 0, 2), coord_3d(0, 3, 0)},
      {coord_3d(0, 0, 2), coord_3d(0, 3, 1)},
      {coord_3d(0, 0, 3), coord_3d(0, 3, 2)},
      {coord_3d(0, 0, 3), coord_3d(0, 3, 3)},
      {coord_3d(0, 0, 2), coord_3d(0, 4, 0)},
      {coord_3d(0, 0, 2), coord_3d(0, 4, 1)},
      {coord_3d(0, 0, 3), coord_3d(0, 4, 2)},
      {coord_3d(0, 0, 3), coord_3d(0, 4, 3)},
      {coord_3d(0, 0, 2), coord_3d(0, 4, 0)},
      {coord_3d(0, 0, 2), coord_3d(0, 4, 1)},
      {coord_3d(0, 0, 3), coord_3d(0, 4, 2)},
      {coord_3d(0, 0, 3), coord_3d(0, 4, 3)},
  };

  return rel;
}

static std::vector<BinaryRelation<DimCoord<int>, DimCoord<int>>>
    all_example_relations() {
  return std::vector<BinaryRelation<DimCoord<int>, DimCoord<int>>>{
      example_biunique_between_all_dimensions(),
      example_biunique_between_all_dimensions_but_dim_idxs_permuted(),
      example_biunique_between_all_but_one_where_inconsistent_left_k(),
      example_biunique_between_all_but_one_where_inconsistent_right_k(),
      example_biunique_between_all_but_la_to_ra_left_k(),
      example_biunique_between_all_but_la_to_rb_left_k(),
      example_biunique_between_all_but_la_to_ra_right_k(),
      example_biunique_between_all_but_la_to_rb_right_k(),
      example_biunique_between_all_but_la_to_ra_and_lb_to_rb_where_left_k(),
      example_biunique_between_all_but_la_to_rb_and_lb_to_ra_where_left_k(),
      example_biunique_between_all_but_la_to_ra_and_lb_to_ra_where_left_k(),
      example_biunique_between_all_but_la_to_ra_and_lb_to_rb_where_right_k(),
      example_biunique_between_all_but_la_to_rb_and_lb_to_ra_where_right_k(),
      example_biunique_between_all_but_la_to_ra_and_la_to_rb_where_right_k(),
      example_biunique_between_all_but_la_to_ra_where_left_k_and_lb_to_rb_where_right_k(),
      example_biunique_between_all_but_la_to_ra_where_left_k_and_lb_to_rb_where_inconsistent_left_k(),
      example_biunique_between_all_but_la_to_ra_where_right_k_and_lb_to_rb_where_inconsistent_right_k(),
  };
}

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("is_right_k_unique_for_exactly_one_dimension") {
    SUBCASE("throws if input and output have different num dims") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel = {
          {coord_3d(0, 0, 0), coord_2d(0, 0)},
          {coord_3d(0, 0, 0), coord_2d(0, 1)},
          {coord_3d(0, 0, 1), coord_2d(0, 2)},
          {coord_3d(0, 0, 1), coord_2d(0, 3)},
          {coord_3d(0, 1, 0), coord_2d(1, 0)},
          {coord_3d(0, 1, 0), coord_2d(1, 1)},
          {coord_3d(0, 1, 1), coord_2d(1, 2)},
          {coord_3d(0, 1, 1), coord_2d(1, 3)},
      };

      CHECK_THROWS(is_right_k_unique_for_exactly_one_dimension(rel));
    }

    SUBCASE("throws if input and output have different dim labels") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel = {
          {coord_3d(0, 0, 0), coord_3d_relabelled(0, 0, 0)},
          {coord_3d(0, 0, 0), coord_3d_relabelled(0, 0, 1)},
          {coord_3d(0, 0, 1), coord_3d_relabelled(0, 0, 2)},
          {coord_3d(0, 0, 1), coord_3d_relabelled(0, 0, 3)},
          {coord_3d(0, 1, 0), coord_3d_relabelled(0, 1, 0)},
          {coord_3d(0, 1, 0), coord_3d_relabelled(0, 1, 1)},
          {coord_3d(0, 1, 1), coord_3d_relabelled(0, 1, 2)},
          {coord_3d(0, 1, 1), coord_3d_relabelled(0, 1, 3)},
      };

      CHECK_THROWS(is_right_k_unique_for_exactly_one_dimension(rel));
    }

    SUBCASE("relation is bi-unique in all dimensions") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_dimensions();

      bool result = is_right_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is bi-unique in all dimensions but dim idxs permuted") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_dimensions_but_dim_idxs_permuted();

      bool result = is_right_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is not left k-unique due to inconsistent k value") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_one_where_inconsistent_left_k();

      bool result = is_right_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is not right k-unique due to inconsistent k value") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_one_where_inconsistent_right_k();

      bool result = is_right_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is left k-unique for nontrivial k in a single dimension "
            "(la -> ra)") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_ra_left_k();

      bool result = is_right_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is left k-unique for nontrivial k in a single dimension "
            "(la -> rb)") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_rb_left_k();

      bool result = is_right_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is right k-unique for nontrivial k in a single dimension "
            "(la -> ra)") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_ra_right_k();

      bool result = is_right_k_unique_for_exactly_one_dimension(rel);
      bool correct = true;

      CHECK(result == correct);
    }

    SUBCASE("relation is right k-unique for nontrivial k in a single dimension "
            "(la -> rb)") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_rb_right_k();

      bool result = is_right_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is left k-unique for nontrivial k for two independent "
            "pairs of dimensions (la -> ra, lb -> rb)") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_ra_and_lb_to_rb_where_left_k();

      bool result = is_right_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is left k-unique for nontrivial k for two independent "
            "pairs of dimensions (la -> rb, lb -> ra)") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_rb_and_lb_to_ra_where_left_k();

      bool result = is_right_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is left k-unique for nontrivial k for two "
            "non-independent pairs of dimensions (la -> ra, lb -> ra)") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_ra_and_lb_to_ra_where_left_k();

      bool result = is_right_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is right k-unique for nontrivial k for two independent "
            "pairs of dimensions (la -> ra, lb -> rb)") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_ra_and_lb_to_rb_where_right_k();

      bool result = is_right_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is right k-unique for nontrivial k for two independent "
            "pairs of dimensions (la -> rb, lb -> ra)") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_rb_and_lb_to_ra_where_right_k();

      bool result = is_right_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is right k-unique for nontrivial k for two "
            "non-independent pairs of dimensions (la -> ra, la -> rb)") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_ra_and_la_to_rb_where_right_k();

      bool result = is_right_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is left k-unique for nontrivial k in one dimension and "
            "right k-unique in another") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_ra_where_left_k_and_lb_to_rb_where_right_k();

      bool result = is_right_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is left k-unique in one dimension and has an "
            "inconsistent k value in another") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_ra_where_left_k_and_lb_to_rb_where_inconsistent_left_k();

      bool result = is_right_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is right k-unique in one dimension and has an "
            "inconsistent k value in another") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_ra_where_right_k_and_lb_to_rb_where_inconsistent_right_k();

      bool result = is_right_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }
  }

  TEST_CASE("is_left_k_unique_for_exactly_one_dimension") {
    SUBCASE("throws if input and output have different num dims") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel = {
          {coord_3d(0, 0, 0), coord_2d(0, 0)},
          {coord_3d(0, 0, 1), coord_2d(0, 0)},
          {coord_3d(0, 0, 2), coord_2d(0, 1)},
          {coord_3d(0, 0, 3), coord_2d(0, 1)},
          {coord_3d(0, 1, 0), coord_2d(1, 0)},
          {coord_3d(0, 1, 1), coord_2d(1, 0)},
          {coord_3d(0, 1, 2), coord_2d(1, 1)},
          {coord_3d(0, 1, 3), coord_2d(1, 1)},
      };

      CHECK_THROWS(is_left_k_unique_for_exactly_one_dimension(rel));
    }

    SUBCASE("throws if input and output have different dim labels") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel = {
          {coord_3d(0, 0, 0), coord_3d_relabelled(0, 0, 0)},
          {coord_3d(0, 0, 1), coord_3d_relabelled(0, 0, 0)},
          {coord_3d(0, 0, 2), coord_3d_relabelled(0, 0, 1)},
          {coord_3d(0, 0, 3), coord_3d_relabelled(0, 0, 1)},
          {coord_3d(0, 1, 0), coord_3d_relabelled(0, 1, 0)},
          {coord_3d(0, 1, 1), coord_3d_relabelled(0, 1, 0)},
          {coord_3d(0, 1, 2), coord_3d_relabelled(0, 1, 1)},
          {coord_3d(0, 1, 3), coord_3d_relabelled(0, 1, 1)},
      };

      CHECK_THROWS(is_left_k_unique_for_exactly_one_dimension(rel));
    }

    SUBCASE("relation is bi-unique in all dimensions") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_dimensions();

      bool result = is_left_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is bi-unique in all dimensions but dim idxs permuted") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_dimensions_but_dim_idxs_permuted();

      bool result = is_left_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is not left k-unique due to inconsistent k value") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_one_where_inconsistent_left_k();

      bool result = is_left_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is not right k-unique due to inconsistent k value") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_one_where_inconsistent_right_k();

      bool result = is_left_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is left k-unique for nontrivial k in a single dimension "
            "(la -> ra)") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_ra_left_k();

      std::cout << "starting" << std::endl;

      bool result = is_left_k_unique_for_exactly_one_dimension(rel);
      bool correct = true;

      CHECK(result == correct);
    }

    SUBCASE("relation is left k-unique for nontrivial k in a single dimension "
            "(la -> rb)") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_rb_left_k();

      bool result = is_left_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is right k-unique for nontrivial k in a single dimension "
            "(la -> ra)") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_ra_right_k();

      bool result = is_left_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is right k-unique for nontrivial k in a single dimension "
            "(la -> rb)") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_rb_right_k();

      bool result = is_left_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is left k-unique for nontrivial k for two independent "
            "pairs of dimensions (la -> ra, lb -> rb)") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_ra_and_lb_to_rb_where_left_k();

      bool result = is_left_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is left k-unique for nontrivial k for two independent "
            "pairs of dimensions (la -> rb, lb -> ra)") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_rb_and_lb_to_ra_where_left_k();

      bool result = is_left_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is left k-unique for nontrivial k for two "
            "non-independent pairs of dimensions (la -> ra, lb -> ra)") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_ra_and_lb_to_ra_where_left_k();

      bool result = is_left_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is right k-unique for nontrivial k for two independent "
            "pairs of dimensions (la -> ra, lb -> rb)") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_ra_and_lb_to_rb_where_right_k();

      bool result = is_left_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is right k-unique for nontrivial k for two independent "
            "pairs of dimensions (la -> rb, lb -> ra)") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_rb_and_lb_to_ra_where_right_k();

      bool result = is_left_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is right k-unique for nontrivial k for two "
            "non-independent pairs of dimensions (la -> ra, la -> rb)") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_ra_and_la_to_rb_where_right_k();

      bool result = is_left_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is left k-unique for nontrivial k in one dimension and "
            "right k-unique in another") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_ra_where_left_k_and_lb_to_rb_where_right_k();

      bool result = is_left_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is left k-unique in one dimension and has an "
            "inconsistent k value in another") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_ra_where_left_k_and_lb_to_rb_where_inconsistent_left_k();

      bool result = is_left_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }

    SUBCASE("relation is right k-unique in one dimension and has an "
            "inconsistent k value in another") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel =
          example_biunique_between_all_but_la_to_ra_where_right_k_and_lb_to_rb_where_inconsistent_right_k();

      bool result = is_left_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }
  }

  TEST_CASE("it is never the case that both "
            "is_left_k_unique_for_exactly_one_dimension and "
            "is_right_k_unique_for_exactly_one_dimension are both true") {
    std::vector<BinaryRelation<DimCoord<int>, DimCoord<int>>> rels =
        all_example_relations();

    for (auto const &rel : rels) {
      CAPTURE(rel);

      bool result = is_left_k_unique_for_exactly_one_dimension(rel) &&
                    is_right_k_unique_for_exactly_one_dimension(rel);
      bool correct = false;

      CHECK(result == correct);
    }
  }

  TEST_CASE("is_k_hemiunique_for_exactly_one_dimension") {
    SUBCASE("throws if input and output have different num dims") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel = {
          {coord_3d(0, 0, 0), coord_2d(0, 0)},
          {coord_3d(0, 0, 1), coord_2d(0, 0)},
          {coord_3d(0, 0, 2), coord_2d(0, 1)},
          {coord_3d(0, 0, 3), coord_2d(0, 1)},
          {coord_3d(0, 1, 0), coord_2d(1, 0)},
          {coord_3d(0, 1, 1), coord_2d(1, 0)},
          {coord_3d(0, 1, 2), coord_2d(1, 1)},
          {coord_3d(0, 1, 3), coord_2d(1, 1)},
      };

      CHECK_THROWS(is_k_hemiunique_for_exactly_one_dimension(rel));
    }

    SUBCASE("throws if input and output have different dim labels") {
      BinaryRelation<DimCoord<int>, DimCoord<int>> rel = {
          {coord_3d(0, 0, 0), coord_3d_relabelled(0, 0, 0)},
          {coord_3d(0, 0, 1), coord_3d_relabelled(0, 0, 0)},
          {coord_3d(0, 0, 2), coord_3d_relabelled(0, 0, 1)},
          {coord_3d(0, 0, 3), coord_3d_relabelled(0, 0, 1)},
          {coord_3d(0, 1, 0), coord_3d_relabelled(0, 1, 0)},
          {coord_3d(0, 1, 1), coord_3d_relabelled(0, 1, 0)},
          {coord_3d(0, 1, 2), coord_3d_relabelled(0, 1, 1)},
          {coord_3d(0, 1, 3), coord_3d_relabelled(0, 1, 1)},
      };

      CHECK_THROWS(is_k_hemiunique_for_exactly_one_dimension(rel));
    }

    SUBCASE("is equivalent to is_left_k or is_right_k") {
      std::vector<BinaryRelation<DimCoord<int>, DimCoord<int>>> rels =
          all_example_relations();

      for (auto const &rel : rels) {
        CAPTURE(rel);

        bool result = is_k_hemiunique_for_exactly_one_dimension(rel);
        bool correct = is_left_k_unique_for_exactly_one_dimension(rel) ||
                       is_right_k_unique_for_exactly_one_dimension(rel);

        CHECK(result == correct);
      }
    }
  }
}
