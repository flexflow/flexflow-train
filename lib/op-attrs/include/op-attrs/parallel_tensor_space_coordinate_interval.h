#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_PARALLEL_TENSOR_SPACE_COORDINATE_INTERVAL_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_PARALLEL_TENSOR_SPACE_COORDINATE_INTERVAL_H

#include "op-attrs/parallel_tensor_dim_degrees.dtg.h"
#include "op-attrs/parallel_tensor_dim_idx_t.dtg.h"
#include "op-attrs/parallel_tensor_space_coordinate.dtg.h"
#include "utils/inclusive_interval.h"
#include "utils/int_ge_two/int_ge_two.h"
#include "utils/nonnegative_int/nonnegative_int.h"
#include "utils/positive_int/positive_int.h"

namespace FlexFlow {

struct ParallelTensorSpaceCoordinateInterval {
public:
  ParallelTensorSpaceCoordinateInterval() = delete;
  explicit ParallelTensorSpaceCoordinateInterval(
      ParallelTensorSpaceCoordinate const &inclusive_lower_bound,
      ParallelTensorSpaceCoordinate const &inclusive_upper_bound);

  [[nodiscard]] ParallelTensorSpaceCoordinate const &
      get_inclusive_lower_bound() const;
  [[nodiscard]] ParallelTensorSpaceCoordinate const &
      get_inclusive_upper_bound() const;

  [[nodiscard]] std::set<parallel_tensor_dim_idx_t> get_dim_idxs() const;

  InclusiveInterval<nonnegative_int>
      get_interval_for_dim_idx(parallel_tensor_dim_idx_t const &) const;

  [[nodiscard]] bool contains(ParallelTensorSpaceCoordinate const &) const;

  [[nodiscard]] ParallelTensorDimDegrees get_shape() const;

private:
  ParallelTensorSpaceCoordinate inclusive_lower_bound;
  ParallelTensorSpaceCoordinate inclusive_upper_bound;
};

ParallelTensorSpaceCoordinateInterval
    parallel_tensor_space_coordinate_interval_move_lower_bound_to(
        ParallelTensorSpaceCoordinateInterval const &interval,
        ParallelTensorSpaceCoordinate const &new_lower_bound);

ParallelTensorSpaceCoordinateInterval
    operator*(ParallelTensorSpaceCoordinateInterval const &, nonnegative_int);
ParallelTensorSpaceCoordinateInterval
    operator*(ParallelTensorSpaceCoordinateInterval const &, positive_int);
ParallelTensorSpaceCoordinateInterval
    operator*(ParallelTensorSpaceCoordinateInterval const &, int_ge_two);

ParallelTensorSpaceCoordinateInterval
    operator*(nonnegative_int, ParallelTensorSpaceCoordinateInterval const &);
ParallelTensorSpaceCoordinateInterval
    operator*(positive_int, ParallelTensorSpaceCoordinateInterval const &);
ParallelTensorSpaceCoordinateInterval
    operator*(int_ge_two, ParallelTensorSpaceCoordinateInterval const &);

ParallelTensorSpaceCoordinateInterval
    parallel_tensor_space_coordinate_interval_from_from_dim_degrees(
        ParallelTensorDimDegrees const &);

std::optional<ParallelTensorSpaceCoordinateInterval>
    parallel_tensor_space_coordinate_interval_equivalent_to_coord_set(
        std::set<ParallelTensorSpaceCoordinate> const &);

std::optional<ParallelTensorSpaceCoordinateInterval>
    parallel_tensor_space_coordinate_interval_equivalent_to_nonempty_coord_set(
        nonempty_set<ParallelTensorSpaceCoordinate> const &);

} // namespace FlexFlow

#endif
