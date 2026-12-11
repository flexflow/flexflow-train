#include "op-attrs/parallel_tensor_space_coordinate.h"
#include "op-attrs/ff_ordered/ff_ordered_concat.h"
#include "op-attrs/ff_ordered/ff_ordered_from_map.h"
#include "op-attrs/ff_ordered/ff_ordered_remove_suffix.h"
#include "op-attrs/ff_ordered/ff_ordered_restrict_dims.h"
#include "op-attrs/ff_ordered/ff_ordered_transform.h"
#include "op-attrs/ff_ordered/ff_ordered_without_dims.h"
#include "op-attrs/parallel_tensor_dim_degrees.h"
#include "op-attrs/parallel_tensor_dim_idx_t.h"
#include "utils/containers/contains_key.h"
#include "utils/containers/filtermap_keys.h"
#include "utils/containers/generate_map.h"
#include "utils/containers/transform_ref.h"
#include "utils/containers/zip_values_strict_with.h"
#include "utils/nonnegative_int/num_elements.h"
#include "utils/orthotope/dim_coord.h"
#include "utils/orthotope/dim_domain.dtg.h"
#include "utils/orthotope/orthotope_bounded_coord.h"

namespace FlexFlow {

ParallelTensorSpaceCoordinate
    trivial_parallel_tensor_space_coordinate_for_num_tensor_dims(
        num_tensor_dims_t const &num_tensor_dims) {
  return ParallelTensorSpaceCoordinate{
      /*sum_component=*/0_n,
      /*discard_copy_component=*/0_n,
      /*shard_components=*/
      ff_ordered_of(
          transform(nonnegative_range(
                        num_tensor_dims.nonnegative_int_from_num_tensor_dims()),
                    [](nonnegative_int) -> nonnegative_int { return 0_n; })),
  };
}

num_ptensor_parallel_dims_t
    ptensor_coord_num_dims(ParallelTensorSpaceCoordinate const &c) {
  return num_ptensor_parallel_dims_t{
      2_n + num_elements(c.shard_components),
  };
}

num_ptensor_shard_dims_t
    ptensor_coord_num_shard_dims(ParallelTensorSpaceCoordinate const &c) {
  return num_ptensor_shard_dims_t{
      num_elements(c.shard_components),
  };
}

std::set<parallel_tensor_dim_idx_t> get_dim_idxs_in_ptensor_space_coord(
    ParallelTensorSpaceCoordinate const &coord) {

  std::set<parallel_tensor_dim_idx_t> result =
      dim_idxs_for_num_shard_dims(ptensor_coord_num_shard_dims(coord));
  result.insert(sum_dim_idx());
  result.insert(discard_copy_dim_idx());
  return result;
}

nonnegative_int ptensor_coord_component_for_ptensor_dim_idx(
    ParallelTensorSpaceCoordinate const &coord,
    parallel_tensor_dim_idx_t dim_idx) {
  if (dim_idx == sum_dim_idx()) {
    return coord.sum_component;
  } else if (dim_idx == discard_copy_dim_idx()) {
    return coord.discard_copy_component;
  } else {
    return coord.shard_components.at(dim_idx.require_shard_dim());
  }
}

nonnegative_int &ptensor_coord_component_for_ptensor_dim_idx(
    ParallelTensorSpaceCoordinate &coord, parallel_tensor_dim_idx_t dim_idx) {
  if (dim_idx == sum_dim_idx()) {
    return coord.sum_component;
  } else if (dim_idx == discard_copy_dim_idx()) {
    return coord.discard_copy_component;
  } else {
    return coord.shard_components.at(dim_idx.require_shard_dim());
  }
}

ParallelTensorSpaceCoordinate
    parallel_tensor_space_coordinate_from_bounded_orthotope_components(
        BoundedComponent const &sum_component,
        BoundedComponent const &discard_copy_component,
        OrthotopeBoundedCoord const &shard_components) {
  return ParallelTensorSpaceCoordinate{
      /*sum_component=*/sum_component.get_component(),
      /*discard_copy_component=*/discard_copy_component.get_component(),
      /*shard_components=*/ff_ordered_of(shard_components.get_coord().raw),
  };
}

ParallelTensorDimDegrees smallest_parallel_tensor_dim_degrees_for_coord_set(
    std::set<ParallelTensorSpaceCoordinate> const &coord_set) {
  std::set<DimCoord<parallel_tensor_dim_idx_t>> dim_coord_set =
      transform(coord_set,
                [&](ParallelTensorSpaceCoordinate const &c)
                    -> DimCoord<parallel_tensor_dim_idx_t> {
                  return dim_coord_from_parallel_tensor_space_coord(c);
                });

  DimDomain<parallel_tensor_dim_idx_t> dim_domain =
      smallest_dim_domain_for_coord_set(dim_coord_set);

  return parallel_tensor_dim_degrees_from_dim_domain(dim_domain);
}

std::optional<ParallelTensorDimDegrees>
    strict_parallel_tensor_dim_degrees_for_coord_set(
        std::set<ParallelTensorSpaceCoordinate> const &coord_set) {
  std::set<DimCoord<parallel_tensor_dim_idx_t>> dim_coord_set =
      transform(coord_set,
                [&](ParallelTensorSpaceCoordinate const &c)
                    -> DimCoord<parallel_tensor_dim_idx_t> {
                  return dim_coord_from_parallel_tensor_space_coord(c);
                });

  std::optional<DimDomain<parallel_tensor_dim_idx_t>> dim_domain =
      strict_dim_domain_for_coord_set(dim_coord_set);

  if (dim_domain.has_value()) {
    return parallel_tensor_dim_degrees_from_dim_domain(dim_domain.value());
  } else {
    return std::nullopt;
  }
}

bool parallel_tensor_coord_set_is_orthotopic(
    std::set<ParallelTensorSpaceCoordinate> const &coord_set) {
  return strict_parallel_tensor_dim_degrees_for_coord_set(coord_set)
      .has_value();
}

OrthotopeBoundedCoord orthotope_bounded_coord_for_ptensor_dims(
    ParallelTensorDimDegrees const &degrees,
    ParallelTensorSpaceCoordinate const &coord,
    std::set<parallel_tensor_dim_idx_t> const &desired_dims) {
  return make_orthotope_bounded_coord_from_components(transform(
      sorted_by(desired_dims, get_parallel_tensor_dim_ordering().lt),
      [&](parallel_tensor_dim_idx_t dim_idx) -> BoundedComponent {
        return bounded_component_for_ptensor_dim(degrees, coord, dim_idx);
      }));
}

BoundedComponent bounded_component_for_ptensor_dim(
    ParallelTensorDimDegrees const &degrees,
    ParallelTensorSpaceCoordinate const &coord,
    parallel_tensor_dim_idx_t const &desired_dim) {
  ASSERT(parallel_tensor_space_contains_coord(degrees, coord));

  return BoundedComponent{
      /*component=*/ptensor_coord_component_for_ptensor_dim_idx(coord,
                                                                desired_dim),
      /*bound=*/get_degree_for_parallel_tensor_dim_idx(degrees, desired_dim),
  };
}

std::map<parallel_tensor_dim_idx_t, nonnegative_int>
    map_from_parallel_tensor_space_coord(
        ParallelTensorSpaceCoordinate const &coord) {
  return generate_map(
      get_dim_idxs_in_ptensor_space_coord(coord),
      [&](parallel_tensor_dim_idx_t dim_idx) -> nonnegative_int {
        return ptensor_coord_component_for_ptensor_dim_idx(coord, dim_idx);
      });
}

ParallelTensorSpaceCoordinate parallel_tensor_space_coord_from_map(
    std::map<parallel_tensor_dim_idx_t, nonnegative_int> const &m) {
  ASSERT(contains_key(m, sum_dim_idx()));
  ASSERT(contains_key(m, discard_copy_dim_idx()));

  std::map<ff_dim_t, nonnegative_int> shard_map =
      filtermap_keys(m, [](parallel_tensor_dim_idx_t const &d) {
        return d.try_require_shard_dim();
      });

  return ParallelTensorSpaceCoordinate{
      /*sum_idx=*/m.at(parallel_tensor_dim_idx_t{ReplicaType::SUM}),
      /*discard_copy_idx=*/
      m.at(parallel_tensor_dim_idx_t{ReplicaType::DISCARD_COPY}),
      /*shard_idxs=*/ff_ordered_from_map(shard_map),
  };
}

ParallelTensorSpaceCoordinate parallel_tensor_space_coord_from_dim_coord(
    DimCoord<parallel_tensor_dim_idx_t> const &dim_coord) {
  return parallel_tensor_space_coord_from_map(dim_coord.raw);
}

DimCoord<parallel_tensor_dim_idx_t> dim_coord_from_parallel_tensor_space_coord(
    ParallelTensorSpaceCoordinate const &coord) {

  return DimCoord<parallel_tensor_dim_idx_t>{
      generate_map(get_dim_idxs_in_ptensor_space_coord(coord),
                   [&](parallel_tensor_dim_idx_t idx) {
                     return ptensor_coord_component_for_ptensor_dim_idx(coord,
                                                                        idx);
                   }),
  };
}

ParallelTensorSpaceCoordinate parallel_tensor_space_coordinate_restrict_dims(
    ParallelTensorSpaceCoordinate const &coord,
    std::set<ff_dim_t> const &dim_set) {
  return ParallelTensorSpaceCoordinate{
      /*sum_component=*/coord.sum_component,
      /*discard_copy_component=*/coord.discard_copy_component,
      /*shard_components=*/
      ff_ordered_restrict_dims(coord.shard_components, dim_set),
  };
}

ParallelTensorSpaceCoordinate parallel_tensor_space_coordinate_without_dims(
    ParallelTensorSpaceCoordinate const &coord,
    std::set<ff_dim_t> const &dim_set) {
  return ParallelTensorSpaceCoordinate{
      /*sum_component=*/coord.sum_component,
      /*discard_copy_component=*/coord.discard_copy_component,
      /*shard_components=*/
      ff_ordered_without_dims(coord.shard_components, dim_set),
  };
}

ParallelTensorSpaceCoordinate
    parallel_tensor_space_coordinate_remove_trailing_dims(
        ParallelTensorSpaceCoordinate const &coord,
        FFOrdered<nonnegative_int> const &trailing_dims) {
  return ParallelTensorSpaceCoordinate{
      /*sum_component=*/coord.sum_component,
      /*discard_copy_component=*/coord.discard_copy_component,
      /*shard_components=*/
      ff_ordered_remove_suffix(coord.shard_components, trailing_dims),
  };
}

ParallelTensorSpaceCoordinate
    parallel_tensor_space_coordinate_append_trailing_dims(
        ParallelTensorSpaceCoordinate const &coord,
        FFOrdered<nonnegative_int> const &trailing_dims) {
  return ParallelTensorSpaceCoordinate{
      /*sum_component=*/coord.sum_component,
      /*discard_copy_component=*/coord.discard_copy_component,
      /*shard_components=*/
      ff_ordered_concat(coord.shard_components, trailing_dims),
  };
}

template <typename T>
static ParallelTensorSpaceCoordinate
    add_coord_to_delta(ParallelTensorSpaceCoordinate const &lhs,
                       ParallelTensorSpaceDelta<T> const &rhs) {
  return parallel_tensor_space_coord_from_map(zip_values_strict_with(
      map_from_parallel_tensor_space_coord(lhs),
      rhs.as_map(),
      [](nonnegative_int lhs_component, T rhs_component) -> nonnegative_int {
        return nonnegative_int{lhs_component + rhs_component};
      }));
}

ParallelTensorSpaceCoordinate
    operator+(ParallelTensorSpaceCoordinate const &lhs,
              ParallelTensorSpaceDelta<int> const &rhs) {
  return add_coord_to_delta(lhs, rhs);
}

ParallelTensorSpaceCoordinate
    operator+(ParallelTensorSpaceCoordinate const &lhs,
              ParallelTensorSpaceDelta<nonnegative_int> const &rhs) {
  return add_coord_to_delta(lhs, rhs);
}

ParallelTensorSpaceCoordinate
    operator+(ParallelTensorSpaceCoordinate const &lhs,
              ParallelTensorSpaceDelta<positive_int> const &rhs) {
  return add_coord_to_delta(lhs, rhs);
}

ParallelTensorSpaceCoordinate
    operator+(ParallelTensorSpaceCoordinate const &lhs,
              ParallelTensorSpaceDelta<int_ge_two> const &rhs) {
  return add_coord_to_delta(lhs, rhs);
}

template <typename T>
ParallelTensorSpaceCoordinate
    add_delta_to_coord(ParallelTensorSpaceDelta<T> const &lhs,
                       ParallelTensorSpaceCoordinate const &rhs) {
  return parallel_tensor_space_coord_from_map(zip_values_strict_with(
      lhs.as_map(),
      map_from_parallel_tensor_space_coord(rhs),
      [](T lhs_component, nonnegative_int rhs_component) -> nonnegative_int {
        return nonnegative_int{lhs_component + rhs_component};
      }));
}

ParallelTensorSpaceCoordinate
    operator+(ParallelTensorSpaceDelta<int> const &lhs,
              ParallelTensorSpaceCoordinate const &rhs) {
  return add_delta_to_coord(lhs, rhs);
}

ParallelTensorSpaceCoordinate
    operator+(ParallelTensorSpaceDelta<nonnegative_int> const &lhs,
              ParallelTensorSpaceCoordinate const &rhs) {
  return add_delta_to_coord(lhs, rhs);
}

ParallelTensorSpaceCoordinate
    operator+(ParallelTensorSpaceDelta<positive_int> const &lhs,
              ParallelTensorSpaceCoordinate const &rhs) {
  return add_delta_to_coord(lhs, rhs);
}

ParallelTensorSpaceCoordinate
    operator+(ParallelTensorSpaceDelta<int_ge_two> const &lhs,
              ParallelTensorSpaceCoordinate const &rhs) {
  return add_delta_to_coord(lhs, rhs);
}

template <typename T>
static ParallelTensorSpaceCoordinate &
    coordinate_plus_equals_delta(ParallelTensorSpaceCoordinate &lhs,
                                 ParallelTensorSpaceDelta<T> const &rhs) {
  std::set<parallel_tensor_dim_idx_t> dim_idxs = require_same(
      get_dim_idxs_in_ptensor_space_coord(lhs), rhs.get_dim_idx_set());

  for (parallel_tensor_dim_idx_t dim_idx : dim_idxs) {
    T rhs_component = rhs.at(dim_idx);

    transform_ref(ptensor_coord_component_for_ptensor_dim_idx(lhs, dim_idx),
                  [&](nonnegative_int lhs_component) -> nonnegative_int {
                    return nonnegative_int{lhs_component + rhs_component};
                  });
  }

  return lhs;
}

ParallelTensorSpaceCoordinate &
    operator+=(ParallelTensorSpaceCoordinate &lhs,
               ParallelTensorSpaceDelta<int> const &rhs) {
  return coordinate_plus_equals_delta(lhs, rhs);
}

ParallelTensorSpaceCoordinate &
    operator+=(ParallelTensorSpaceCoordinate &lhs,
               ParallelTensorSpaceDelta<nonnegative_int> const &rhs) {
  return coordinate_plus_equals_delta(lhs, rhs);
}

ParallelTensorSpaceCoordinate &
    operator+=(ParallelTensorSpaceCoordinate &lhs,
               ParallelTensorSpaceDelta<positive_int> const &rhs) {
  return coordinate_plus_equals_delta(lhs, rhs);
}

ParallelTensorSpaceCoordinate &
    operator+=(ParallelTensorSpaceCoordinate &lhs,
               ParallelTensorSpaceDelta<int_ge_two> const &rhs) {
  return coordinate_plus_equals_delta(lhs, rhs);
}

template <typename T>
static ParallelTensorSpaceCoordinate
    coord_minus_delta(ParallelTensorSpaceCoordinate const &lhs,
                      ParallelTensorSpaceDelta<T> const &rhs) {
  return parallel_tensor_space_coord_from_map(zip_values_strict_with(
      map_from_parallel_tensor_space_coord(lhs),
      rhs.as_map(),
      [](nonnegative_int lhs_component, T rhs_component) -> nonnegative_int {
        return nonnegative_int{lhs_component - rhs_component};
      }));
}

ParallelTensorSpaceCoordinate
    operator-(ParallelTensorSpaceCoordinate const &lhs,
              ParallelTensorSpaceDelta<int> const &rhs) {
  return coord_minus_delta(lhs, rhs);
}

ParallelTensorSpaceCoordinate
    operator-(ParallelTensorSpaceCoordinate const &lhs,
              ParallelTensorSpaceDelta<nonnegative_int> const &rhs) {
  return coord_minus_delta(lhs, rhs);
}

ParallelTensorSpaceCoordinate
    operator-(ParallelTensorSpaceCoordinate const &lhs,
              ParallelTensorSpaceDelta<positive_int> const &rhs) {
  return coord_minus_delta(lhs, rhs);
}

ParallelTensorSpaceCoordinate
    operator-(ParallelTensorSpaceCoordinate const &lhs,
              ParallelTensorSpaceDelta<int_ge_two> const &rhs) {
  return coord_minus_delta(lhs, rhs);
}

ParallelTensorSpaceDelta<int>
    operator-(ParallelTensorSpaceCoordinate const &lhs,
              ParallelTensorSpaceCoordinate const &rhs) {
  return ParallelTensorSpaceDelta<int>::from_map(zip_values_strict_with(
      map_from_parallel_tensor_space_coord(lhs),
      map_from_parallel_tensor_space_coord(rhs),
      [](nonnegative_int lhs_component, nonnegative_int rhs_component) -> int {
        return lhs_component - rhs_component;
      }));
}

template <typename T>
static ParallelTensorSpaceCoordinate &
    coord_minuseq_delta(ParallelTensorSpaceCoordinate &lhs,
                        ParallelTensorSpaceDelta<T> const &rhs) {
  std::set<parallel_tensor_dim_idx_t> dim_idxs = require_same(
      get_dim_idxs_in_ptensor_space_coord(lhs), rhs.get_dim_idx_set());

  for (parallel_tensor_dim_idx_t dim_idx : dim_idxs) {
    T rhs_component = rhs.at(dim_idx);

    transform_ref(ptensor_coord_component_for_ptensor_dim_idx(lhs, dim_idx),
                  [&](nonnegative_int lhs_component) -> nonnegative_int {
                    return nonnegative_int{lhs_component - rhs_component};
                  });
  }

  return lhs;
}

ParallelTensorSpaceCoordinate &
    operator-=(ParallelTensorSpaceCoordinate &lhs,
               ParallelTensorSpaceDelta<int> const &rhs) {
  return coord_minuseq_delta(lhs, rhs);
}

ParallelTensorSpaceCoordinate &
    operator-=(ParallelTensorSpaceCoordinate &lhs,
               ParallelTensorSpaceDelta<nonnegative_int> const &rhs) {
  return coord_minuseq_delta(lhs, rhs);
}

ParallelTensorSpaceCoordinate &
    operator-=(ParallelTensorSpaceCoordinate &lhs,
               ParallelTensorSpaceDelta<positive_int> const &rhs) {
  return coord_minuseq_delta(lhs, rhs);
}

ParallelTensorSpaceCoordinate &
    operator-=(ParallelTensorSpaceCoordinate &lhs,
               ParallelTensorSpaceDelta<int_ge_two> const &rhs) {
  return coord_minuseq_delta(lhs, rhs);
}

template <typename R>
static ParallelTensorSpaceCoordinate
    generic_multiply_on_right(ParallelTensorSpaceCoordinate const &lhs, R rhs) {
  static_assert(std::is_same_v<decltype(std::declval<nonnegative_int>() * rhs),
                               nonnegative_int>);

  auto multiply = [&](nonnegative_int input) -> nonnegative_int {
    return input * rhs;
  };

  return ParallelTensorSpaceCoordinate{
      /*sum_component=*/multiply(lhs.sum_component),
      /*discard_copy_component=*/multiply(lhs.sum_component),
      /*shard_components=*/ff_ordered_transform(lhs.shard_components, multiply),
  };
}

ParallelTensorSpaceCoordinate
    operator*(ParallelTensorSpaceCoordinate const &lhs, nonnegative_int rhs) {
  return generic_multiply_on_right<nonnegative_int>(lhs, rhs);
}

ParallelTensorSpaceCoordinate
    operator*(ParallelTensorSpaceCoordinate const &lhs, positive_int rhs) {
  return generic_multiply_on_right<positive_int>(lhs, rhs);
}

ParallelTensorSpaceCoordinate
    operator*(ParallelTensorSpaceCoordinate const &lhs, int_ge_two rhs) {
  return generic_multiply_on_right<int_ge_two>(lhs, rhs);
}

template <typename L>
static ParallelTensorSpaceCoordinate
    generic_multiply_on_left(L lhs, ParallelTensorSpaceCoordinate const &rhs) {
  static_assert(std::is_same_v<decltype(lhs * std::declval<nonnegative_int>()),
                               nonnegative_int>);

  auto multiply = [&](nonnegative_int input) -> nonnegative_int {
    return lhs * input;
  };

  return ParallelTensorSpaceCoordinate{
      /*sum_component=*/multiply(rhs.sum_component),
      /*discard_copy_component=*/multiply(rhs.sum_component),
      /*shard_components=*/ff_ordered_transform(rhs.shard_components, multiply),
  };
}

ParallelTensorSpaceCoordinate
    operator*(nonnegative_int lhs, ParallelTensorSpaceCoordinate const &rhs) {
  return generic_multiply_on_left<nonnegative_int>(lhs, rhs);
}

ParallelTensorSpaceCoordinate
    operator*(positive_int lhs, ParallelTensorSpaceCoordinate const &rhs) {
  return generic_multiply_on_left<positive_int>(lhs, rhs);
}

ParallelTensorSpaceCoordinate
    operator*(int_ge_two lhs, ParallelTensorSpaceCoordinate const &rhs) {
  return generic_multiply_on_left<int_ge_two>(lhs, rhs);
}

template <typename R>
static ParallelTensorSpaceCoordinate &
    generic_inplace_multiply(ParallelTensorSpaceCoordinate &lhs, R rhs) {
  static_assert(std::is_same_v<decltype(std::declval<nonnegative_int>() * rhs),
                               nonnegative_int>);

  auto multiply = [&](nonnegative_int &input) -> void { input *= rhs; };

  multiply(lhs.sum_component);
  multiply(lhs.discard_copy_component);
  for (ff_dim_t dim_idx : ff_ordered_get_idxs(lhs.shard_components)) {
    multiply(lhs.shard_components.at(dim_idx));
  }

  return lhs;
}

ParallelTensorSpaceCoordinate &operator*=(ParallelTensorSpaceCoordinate &lhs,
                                          nonnegative_int rhs) {
  return generic_inplace_multiply<nonnegative_int>(lhs, rhs);
}

ParallelTensorSpaceCoordinate &operator*=(ParallelTensorSpaceCoordinate &lhs,
                                          positive_int rhs) {
  return generic_inplace_multiply<positive_int>(lhs, rhs);
}

ParallelTensorSpaceCoordinate &operator*=(ParallelTensorSpaceCoordinate &lhs,
                                          int_ge_two rhs) {
  return generic_inplace_multiply<int_ge_two>(lhs, rhs);
}

} // namespace FlexFlow
