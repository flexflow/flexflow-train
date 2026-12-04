#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_FF_ORDERED_FF_ORDERED_CONS_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_FF_ORDERED_FF_ORDERED_CONS_H

#include "op-attrs/ff_ordered/ff_ordered_concat.h"

namespace FlexFlow {

template <typename T>
FFOrdered<T> ff_ordered_cons(T const &new_head, FFOrdered<T> const &new_tail) {
  return ff_ordered_concat(FFOrdered<T>{new_head}, new_tail);
}

} // namespace FlexFlow

#endif
