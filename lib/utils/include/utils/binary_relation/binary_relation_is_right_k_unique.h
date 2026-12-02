#ifndef _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_BINARY_RELATION_BINARY_RELATION_IS_RIGHT_K_UNIQUE_H
#define _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_BINARY_RELATION_BINARY_RELATION_IS_RIGHT_K_UNIQUE_H

#include "utils/binary_relation/binary_relation.h"
#include "utils/binary_relation/binary_relation_invert.h"
#include "utils/binary_relation/binary_relation_is_left_k_unique.h"

namespace FlexFlow {

template <typename L, typename R>
std::optional<positive_int>
    binary_relation_is_right_k_unique(BinaryRelation<L, R> const &rel) {
  return binary_relation_is_left_k_unique(binary_relation_invert(rel));
}

} // namespace FlexFlow

#endif
