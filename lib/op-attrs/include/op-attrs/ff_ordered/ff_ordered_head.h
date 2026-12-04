#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_FF_ORDERED_FF_ORDERED_HEAD_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_FF_ORDERED_FF_ORDERED_HEAD_H

#include "op-attrs/ff_ordered/ff_ordered.h"
#include <optional>

namespace FlexFlow {

template <typename T>
std::optional<T> ff_ordered_head(FFOrdered<T> const &xs) {
  if (xs.empty()) {
    return std::nullopt;
  } else {
    return xs.at(ff_dim_t{0_n});
  }
}

} // namespace FlexFlow

#endif
