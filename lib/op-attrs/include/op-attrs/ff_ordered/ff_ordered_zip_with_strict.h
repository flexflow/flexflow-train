#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_FF_ORDERED_FF_ORDERED_ZIP_WITH_STRICT_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_FF_ORDERED_FF_ORDERED_ZIP_WITH_STRICT_H

#include "op-attrs/ff_ordered/ff_ordered.h"
#include "op-attrs/ff_ordered/ff_ordered_of.h"
#include "utils/containers/vector_of.h"
#include "utils/containers/zip_with_strict.h"

namespace FlexFlow {

template <typename T1,
          typename T2,
          typename F,
          typename Result = std::invoke_result_t<F, T1, T2>>
FFOrdered<Result> ff_ordered_zip_with_strict(FFOrdered<T1> const &lhs,
                                             FFOrdered<T2> const &rhs,
                                             F &&f) {
  return ff_ordered_of(zip_with_strict(vector_of(lhs), vector_of(rhs), f));
}

} // namespace FlexFlow

#endif
