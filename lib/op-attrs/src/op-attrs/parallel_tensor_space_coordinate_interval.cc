#include "op-attrs/parallel_tensor_space_coordinate_interval.h"
#include "op-attrs/parallel_tensor_dim_degrees.h"
#include "op-attrs/parallel_tensor_space_coordinate.h"
#include "utils/containers/all_are_true.h"
#include "utils/containers/chain_optional_values.h"
#include "utils/containers/generate_map.h"
#include "utils/containers/map_values.h"
#include "utils/containers/require_all_same1.h"
#include "utils/containers/require_same.h"
#include "utils/containers/zip_values_strict_with.h"
#include "utils/nonempty_set/transform_nonempty_set.h"
#include "utils/optional.h"
#include <libassert/assert.hpp>

namespace FlexFlow {

ParallelTensorSpaceCoordinateInterval::ParallelTensorSpaceCoordinateInterval(
    ParallelTensorSpaceCoordinate const &lower,
    ParallelTensorSpaceCoordinate const &upper)
    : inclusive_lower_bound(lower), inclusive_upper_bound(upper) {
  std::set<parallel_tensor_dim_idx_t> dim_idxs =
      require_same(get_dim_idxs_in_ptensor_space_coord(lower),
                   get_dim_idxs_in_ptensor_space_coord(upper));

  for (parallel_tensor_dim_idx_t const &d : dim_idxs) {
    nonnegative_int lower_component =
        ptensor_coord_component_for_ptensor_dim_idx(lower, d);
    nonnegative_int upper_component =
        ptensor_coord_component_for_ptensor_dim_idx(upper, d);

    ASSERT(lower_component <= upper_component);
  }
}

ParallelTensorSpaceCoordinate const &
    ParallelTensorSpaceCoordinateInterval::get_inclusive_lower_bound() const {
  return this->inclusive_lower_bound;
}

ParallelTensorSpaceCoordinate const &
    ParallelTensorSpaceCoordinateInterval::get_inclusive_upper_bound() const {
  return this->inclusive_upper_bound;
}

std::set<parallel_tensor_dim_idx_t>
    ParallelTensorSpaceCoordinateInterval::get_dim_idxs() const {
  return require_same(
      get_dim_idxs_in_ptensor_space_coord(this->inclusive_lower_bound),
      get_dim_idxs_in_ptensor_space_coord(this->inclusive_upper_bound));
}

InclusiveInterval<nonnegative_int>
    ParallelTensorSpaceCoordinateInterval::get_interval_for_dim_idx(
        parallel_tensor_dim_idx_t const &dim_idx) const {
  return InclusiveInterval<nonnegative_int>::from_lower_to_upper(
      /*lower_bound=*/ptensor_coord_component_for_ptensor_dim_idx(
          this->inclusive_lower_bound, dim_idx),
      /*upper_bound=*/ptensor_coord_component_for_ptensor_dim_idx(
          this->inclusive_upper_bound, dim_idx));
}

bool ParallelTensorSpaceCoordinateInterval::contains(
    ParallelTensorSpaceCoordinate const &coord) const {
  return all_are_true(
      transform(this->get_dim_idxs(), [&](parallel_tensor_dim_idx_t d) -> bool {
        nonnegative_int c =
            ptensor_coord_component_for_ptensor_dim_idx(coord, d);
        return this->get_interval_for_dim_idx(d).contains(c);
      }));
}

ParallelTensorDimDegrees
    ParallelTensorSpaceCoordinateInterval::get_shape() const {
  return parallel_tensor_dim_degrees_from_degree_map(zip_values_strict_with(
      map_from_parallel_tensor_space_coord(this->inclusive_lower_bound),
      map_from_parallel_tensor_space_coord(this->inclusive_upper_bound),
      [&](nonnegative_int lower, nonnegative_int upper) -> positive_int {
        return positive_int{upper - lower + 1};
      }));
}

ParallelTensorSpaceCoordinateInterval
    parallel_tensor_space_coordinate_interval_move_lower_bound_to(
        ParallelTensorSpaceCoordinateInterval const &interval,
        ParallelTensorSpaceCoordinate const &new_lower_bound) {
  ParallelTensorSpaceDelta delta =
      new_lower_bound - interval.get_inclusive_lower_bound();

  ParallelTensorSpaceCoordinate new_upper_bound =
      interval.get_inclusive_upper_bound() + delta;

  return ParallelTensorSpaceCoordinateInterval{
      new_lower_bound,
      new_upper_bound,
  };
}

ParallelTensorSpaceCoordinateInterval
    operator*(ParallelTensorSpaceCoordinateInterval const &lhs,
              nonnegative_int rhs) {
  return ParallelTensorSpaceCoordinateInterval{
      lhs.get_inclusive_lower_bound() * rhs,
      lhs.get_inclusive_upper_bound() * rhs,
  };
}

ParallelTensorSpaceCoordinateInterval
    operator*(ParallelTensorSpaceCoordinateInterval const &lhs,
              positive_int rhs) {
  return ParallelTensorSpaceCoordinateInterval{
      lhs.get_inclusive_lower_bound() * rhs,
      lhs.get_inclusive_upper_bound() * rhs,
  };
}

ParallelTensorSpaceCoordinateInterval
    operator*(ParallelTensorSpaceCoordinateInterval const &lhs,
              int_ge_two rhs) {
  return ParallelTensorSpaceCoordinateInterval{
      lhs.get_inclusive_lower_bound() * rhs,
      lhs.get_inclusive_upper_bound() * rhs,
  };
}

ParallelTensorSpaceCoordinateInterval
    operator*(nonnegative_int lhs,
              ParallelTensorSpaceCoordinateInterval const &rhs) {
  return ParallelTensorSpaceCoordinateInterval{
      lhs * rhs.get_inclusive_lower_bound(),
      lhs * rhs.get_inclusive_upper_bound(),
  };
}

ParallelTensorSpaceCoordinateInterval
    operator*(positive_int lhs,
              ParallelTensorSpaceCoordinateInterval const &rhs) {
  return ParallelTensorSpaceCoordinateInterval{
      lhs * rhs.get_inclusive_lower_bound(),
      lhs * rhs.get_inclusive_upper_bound(),
  };
}

ParallelTensorSpaceCoordinateInterval
    operator*(int_ge_two lhs,
              ParallelTensorSpaceCoordinateInterval const &rhs) {
  return ParallelTensorSpaceCoordinateInterval{
      lhs * rhs.get_inclusive_lower_bound(),
      lhs * rhs.get_inclusive_upper_bound(),
  };
}

ParallelTensorSpaceCoordinateInterval
    parallel_tensor_space_coordinate_interval_from_from_dim_degrees(
        ParallelTensorDimDegrees const &dim_degrees) {
  ParallelTensorSpaceCoordinate lower_bound =
      trivial_parallel_tensor_space_coordinate_for_num_tensor_dims(
          get_ptensor_dim_degrees_num_tensor_dims(dim_degrees));

  ParallelTensorSpaceCoordinate upper_bound =
      parallel_tensor_space_coord_from_map(
          map_values(get_parallel_tensor_degree_map(dim_degrees),
                     [&](positive_int d) -> nonnegative_int {
                       return nonnegative_int{d - 1};
                     }));

  return ParallelTensorSpaceCoordinateInterval{
      lower_bound,
      upper_bound,
  };
}

std::optional<ParallelTensorSpaceCoordinateInterval>
    parallel_tensor_space_coordinate_interval_equivalent_to_coord_set(
        std::set<ParallelTensorSpaceCoordinate> const &coord_set) {
  if (coord_set.empty()) {
    return std::nullopt;
  }

  return parallel_tensor_space_coordinate_interval_equivalent_to_nonempty_coord_set(
      nonempty_set<ParallelTensorSpaceCoordinate>{coord_set});
}

std::optional<ParallelTensorSpaceCoordinateInterval>
    parallel_tensor_space_coordinate_interval_equivalent_to_nonempty_coord_set(
        nonempty_set<ParallelTensorSpaceCoordinate> const &coord_set) {
  std::set<parallel_tensor_dim_idx_t> dim_idxs = require_all_same1(
      transform_nonempty_set(coord_set, get_dim_idxs_in_ptensor_space_coord));

  std::optional<
      std::map<parallel_tensor_dim_idx_t, InclusiveInterval<nonnegative_int>>>
      maybe_intervals = chain_optional_values(generate_map(
          dim_idxs,
          [&](parallel_tensor_dim_idx_t d)
              -> std::optional<InclusiveInterval<nonnegative_int>> {
            nonempty_set<nonnegative_int> component_set =
                transform_nonempty_set(
                    coord_set,
                    [&](ParallelTensorSpaceCoordinate const &p)
                        -> nonnegative_int {
                      return ptensor_coord_component_for_ptensor_dim_idx(p, d);
                    });

            return inclusive_interval_equivalent_to_nonempty_set(component_set);
          }));

  if (!maybe_intervals.has_value()) {
    return std::nullopt;
  }

  std::map<parallel_tensor_dim_idx_t, InclusiveInterval<nonnegative_int>>
      intervals = assert_unwrap(maybe_intervals);

  std::map<parallel_tensor_dim_idx_t, nonnegative_int> lower_bound =
      map_values(intervals,
                 [&](InclusiveInterval<nonnegative_int> const &interval)
                     -> nonnegative_int { return interval.get_lower_bound(); });

  std::map<parallel_tensor_dim_idx_t, nonnegative_int> upper_bound =
      map_values(intervals,
                 [&](InclusiveInterval<nonnegative_int> const &interval)
                     -> nonnegative_int { return interval.get_upper_bound(); });

  return ParallelTensorSpaceCoordinateInterval{
      /*inclusive_lower_bound=*/parallel_tensor_space_coord_from_map(
          lower_bound),
      /*inclusive_upper_bound=*/
      parallel_tensor_space_coord_from_map(upper_bound),
  };
}

} // namespace FlexFlow
