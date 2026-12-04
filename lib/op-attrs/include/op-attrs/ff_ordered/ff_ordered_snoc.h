#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_FF_ORDERED_FF_ORDERED_SNOC_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_FF_ORDERED_FF_ORDERED_SNOC_H

#include "op-attrs/ff_ordered/ff_ordered_concat.h"

namespace FlexFlow {

template <typename T>
FFOrdered<T> ff_ordered_snoc(FFOrdered<T> const &new_initial,
                             T const &new_last) {
  return ff_ordered_concat(new_initial, FFOrdered<T>{new_last});
}

} // namespace FlexFlow

#endif
