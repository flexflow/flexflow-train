#ifndef _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_ORTHOTOPE_DIM_COORD_RELATION_IS_K_UNIQUE_FOR_EXACTLY_ONE_DIMENSION_H
#define _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_ORTHOTOPE_DIM_COORD_RELATION_IS_K_UNIQUE_FOR_EXACTLY_ONE_DIMENSION_H

#include "utils/binary_relation/binary_relation.h"
#include "utils/binary_relation/binary_relation_invert.h"
#include "utils/binary_relation/binary_relation_is_left_k_unique.h"
#include "utils/binary_relation/binary_relation_is_right_k_unique.h"
#include "utils/binary_relation/binary_relation_transform_l_and_r.h"
#include "utils/containers/binary_cartesian_product.h"
#include "utils/containers/get_element_counts.h"
#include "utils/containers/map_values.h"
#include "utils/containers/require_all_same.h"
#include "utils/containers/transform.h"
#include "utils/optional.h"
#include "utils/orthotope/dim_coord.dtg.h"
#include "utils/orthotope/dim_coord.h"
#include "utils/positive_int/positive_int.h"

namespace FlexFlow {

/**
 * Note that this function is only defined for binary relations between spaces
 * with identical dimension names. Non-matching dimension names will result in
 * an assertion error.
 */
template <typename T>
bool is_left_k_unique_for_exactly_one_dimension(
    BinaryRelation<DimCoord<T>, DimCoord<T>> const &rel) {

  auto is_left_k_unique_between_dimensions =
      [](BinaryRelation<DimCoord<T>, DimCoord<T>> const &r,
         T const &dim_a,
         T const &dim_b) {
        auto get_dim_a_component =
            [&](DimCoord<T> const &coord) -> nonnegative_int {
          return coord.raw.at(dim_a);
        };

        auto get_dim_b_component =
            [&](DimCoord<T> const &coord) -> nonnegative_int {
          return coord.raw.at(dim_b);
        };

        BinaryRelation<nonnegative_int, nonnegative_int> component_rel =
            binary_relation_transform_l_and_r(
                r, get_dim_a_component, get_dim_b_component);

        return binary_relation_is_left_k_unique(component_rel);
      };

  auto is_right_k_unique_between_dimensions =
      [&is_left_k_unique_between_dimensions](
          BinaryRelation<DimCoord<T>, DimCoord<T>> const &r,
          T const &dim_a,
          T const &dim_b) {
        return is_left_k_unique_between_dimensions(
            binary_relation_invert(r), dim_a, dim_b);
      };

  std::set<T> dim_idxs = [&]() {
    std::set<T> l_dim_idxs = assert_unwrap(
        require_all_same(transform(rel.left_values(), [](DimCoord<T> const &c) {
          return get_coord_dims(c);
        })));
    std::set<T> r_dim_idxs = assert_unwrap(require_all_same(
        transform(rel.right_values(),
                  [](DimCoord<T> const &c) { return get_coord_dims(c); })));

    return require_same(l_dim_idxs, r_dim_idxs);
  }();

  std::map<T, std::optional<positive_int>> left_ks_per_dim_idx = generate_map(
      dim_idxs, [&](T const &dim_idx) -> std::optional<positive_int> {
        return is_left_k_unique_between_dimensions(rel, dim_idx, dim_idx);
      });

  std::map<T, std::optional<positive_int>> right_ks_per_dim_idx = generate_map(
      dim_idxs, [&](T const &dim_idx) -> std::optional<positive_int> {
        return is_right_k_unique_between_dimensions(rel, dim_idx, dim_idx);
      });

  auto is_k_gt_1 = [&](std::optional<positive_int> const &x) -> bool {
    return (x.has_value() && x.value() > 1);
  };

  auto is_k_eq_1 = [&](std::optional<positive_int> const &x) -> bool {
    return (x.has_value() && x.value() == 1);
  };

  auto get_k_properties_pair =
      [&](std::optional<positive_int> const &x) -> std::pair<bool, bool> {
    return std::pair{
        is_k_gt_1(x),
        is_k_eq_1(x),
    };
  };

  std::multiset<std::optional<positive_int>> left_ks =
      values(left_ks_per_dim_idx);

  std::multiset<std::optional<positive_int>> right_ks =
      values(right_ks_per_dim_idx);

  std::map<std::pair<bool, bool>, positive_int> left_k_property_counts =
      get_element_counts(transform(left_ks, get_k_properties_pair));

  std::map<std::pair<bool, bool>, positive_int> right_k_property_counts =
      get_element_counts(transform(right_ks, get_k_properties_pair));

  std::map<std::pair<bool, bool>, positive_int> expected_left_k_counts = {
      {
          {true, false},
          1_p,
      },
      {
          {false, true},
          positive_int{num_elements(dim_idxs).int_from_nonnegative_int() - 1},
      },
  };

  std::map<std::pair<bool, bool>, positive_int> expected_right_k_counts = {
      {
          {false, false},
          1_p,
      },
      {
          {false, true},
          positive_int{num_elements(dim_idxs).int_from_nonnegative_int() - 1},
      },
  };

  return left_k_property_counts == expected_left_k_counts &&
         right_k_property_counts == expected_right_k_counts;
}

/**
 * Note that this function is only defined for binary relations between spaces
 * with identical dimension names. Non-matching dimension names will result in
 * an assertion error.
 */
template <typename T>
bool is_right_k_unique_for_exactly_one_dimension(
    BinaryRelation<DimCoord<T>, DimCoord<T>> const &rel) {
  return is_left_k_unique_for_exactly_one_dimension(
      binary_relation_invert(rel));
}

/**
 * Note that this function is only defined for binary relations between spaces
 * with identical dimension names. Non-matching dimension names will result in
 * an assertion error.
 */
template <typename T>
bool is_k_hemiunique_for_exactly_one_dimension(
    BinaryRelation<DimCoord<T>, DimCoord<T>> const &rel) {
  return is_left_k_unique_for_exactly_one_dimension(rel) ||
         is_right_k_unique_for_exactly_one_dimension(rel);
}

} // namespace FlexFlow

#endif
