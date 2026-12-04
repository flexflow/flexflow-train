#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_FF_ORDERED_FF_ORDERED_TAIL_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_FF_ORDERED_FF_ORDERED_TAIL_H

#include "op-attrs/ff_ordered/ff_ordered_slice.h"
#include <optional>

namespace FlexFlow {

template <typename T>
std::optional<FFOrdered<T>> ff_ordered_tail(FFOrdered<T> const &xs) {
  if (xs.empty()) {
    return std::nullopt;
  } else {
    return ff_ordered_slice(
        xs, ff_dim_t{1_n}, std::optional<ff_dim_t>{std::nullopt});
  }
}

} // namespace FlexFlow

#endif
