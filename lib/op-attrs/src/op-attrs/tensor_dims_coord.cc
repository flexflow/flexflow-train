#include "op-attrs/tensor_dims_coord.h"
#include "op-attrs/ff_ordered/ff_ordered_cons.h"
#include "op-attrs/ff_ordered/ff_ordered_get_idxs.h"
#include "op-attrs/ff_ordered/ff_ordered_head.h"
#include "op-attrs/ff_ordered/ff_ordered_initial.h"
#include "op-attrs/ff_ordered/ff_ordered_last.h"
#include "op-attrs/ff_ordered/ff_ordered_of.h"
#include "op-attrs/ff_ordered/ff_ordered_slice.h"
#include "op-attrs/ff_ordered/ff_ordered_snoc.h"
#include "op-attrs/ff_ordered/ff_ordered_tail.h"
#include "utils/containers/transform.h"

namespace FlexFlow {

nonnegative_int
    tensor_dims_coord_get_num_dims(TensorDimsCoord const &tensor_dims_coord) {
  return nonnegative_int{tensor_dims_coord.ff_ordered.size()};
}

nonnegative_int tensor_dims_coord_at_rel_idx(TensorDimsCoord const &coord,
                                             relative_ff_dim_t idx) {
  return coord.ff_ordered.at(idx);
}

nonnegative_int &tensor_dims_coord_at_rel_idx(TensorDimsCoord &coord,
                                              relative_ff_dim_t idx) {
  return coord.ff_ordered.at(idx);
}

nonnegative_int tensor_dims_coord_at_idx(TensorDimsCoord const &coord,
                                         ff_dim_t idx) {
  return coord.ff_ordered.at(idx);
}

nonnegative_int &tensor_dims_coord_at_idx(TensorDimsCoord &coord,
                                          ff_dim_t idx) {
  return coord.ff_ordered.at(idx);
}

TensorDimsCoord tensor_dims_coord_drop_dims(
    TensorDimsCoord const &coord,
    std::function<bool(ff_dim_t)> const &should_drop_dim) {
  std::vector<nonnegative_int> result;
  for (ff_dim_t idx : ff_ordered_get_idxs(coord.ff_ordered)) {
    if (!should_drop_dim(idx)) {
      result.push_back(coord.ff_ordered.at(idx));
    }
  }

  return TensorDimsCoord{ff_ordered_of(result)};
}

TensorDimsCoord
    tensor_dims_coord_slice(TensorDimsCoord const &coord,
                            relative_ff_dim_t const &start,
                            std::optional<relative_ff_dim_t> const &stop) {
  return TensorDimsCoord{
      ff_ordered_slice(coord.ff_ordered, start, stop),
  };
}

std::optional<nonnegative_int>
    tensor_dims_coord_head(TensorDimsCoord const &c) {
  return ff_ordered_head(c.ff_ordered);
}

std::optional<TensorDimsCoord>
    tensor_dims_coord_tail(TensorDimsCoord const &c) {
  return transform(ff_ordered_tail(c.ff_ordered),
                   [&](FFOrdered<nonnegative_int> const &x) -> TensorDimsCoord {
                     return TensorDimsCoord{x};
                   });
}

std::optional<TensorDimsCoord>
    tensor_dims_coord_initial(TensorDimsCoord const &c) {
  return transform(ff_ordered_initial(c.ff_ordered),
                   [&](FFOrdered<nonnegative_int> const &x) -> TensorDimsCoord {
                     return TensorDimsCoord{x};
                   });
}

std::optional<nonnegative_int>
    tensor_dims_coord_last(TensorDimsCoord const &c) {
  return ff_ordered_last(c.ff_ordered);
}

TensorDimsCoord tensor_dims_coord_cons(nonnegative_int new_head,
                                       TensorDimsCoord const &new_tail) {
  return TensorDimsCoord{
      ff_ordered_cons(new_head, new_tail.ff_ordered),
  };
}

TensorDimsCoord tensor_dims_coord_snoc(TensorDimsCoord const &new_initial,
                                       nonnegative_int new_last) {
  return TensorDimsCoord{
      ff_ordered_snoc(new_initial.ff_ordered, new_last),
  };
}

} // namespace FlexFlow
