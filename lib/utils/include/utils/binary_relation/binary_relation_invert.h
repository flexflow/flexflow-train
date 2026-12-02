#ifndef _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_BINARY_RELATION_BINARY_RELATION_INVERT_H
#define _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_BINARY_RELATION_BINARY_RELATION_INVERT_H

#include "utils/binary_relation/binary_relation.h"

namespace FlexFlow {

template <typename L, typename R>
BinaryRelation<R, L> binary_relation_invert(BinaryRelation<L, R> const &rel) {
  return BinaryRelation<R, L>{
      transform(rel.unwrap_as_set(),
                [&](std::pair<L, R> const &p) -> std::pair<R, L> {
                  return {p.second, p.first};
                }),
  };
}

} // namespace FlexFlow

#endif
