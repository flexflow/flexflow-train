#ifndef _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_BINARY_RELATION_BINARY_RELATION_IS_LEFT_K_UNIQUE_H
#define _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_BINARY_RELATION_BINARY_RELATION_IS_LEFT_K_UNIQUE_H

#include "utils/binary_relation/binary_relation.h"
#include "utils/containers/are_all_same.h"
#include "utils/containers/generate_map.h"
#include "utils/containers/require_all_same.h"
#include "utils/containers/require_all_same1.h"
#include "utils/containers/values.h"
#include "utils/nonnegative_int/num_elements.h"
#include "utils/positive_int/positive_int.h"

namespace FlexFlow {

template <typename L, typename R>
std::optional<positive_int>
    binary_relation_is_left_k_unique(BinaryRelation<L, R> const &rel) {
  ASSERT(!rel.empty());

  std::map<R, positive_int> preimage_sizes =
      generate_map(rel.right_values(), [&](R const &r) -> positive_int {
        return positive_int{num_elements(rel.at_r(r))};
      });

  std::map<L, positive_int> image_sizes =
      generate_map(rel.left_values(), [&](L const &l) -> positive_int {
        return positive_int{num_elements(rel.at_l(l))};
      });

  if (!are_all_same(values(image_sizes))) {
    return std::nullopt;
  }

  if (!are_all_same(values(preimage_sizes))) {
    return std::nullopt;
  }

  positive_int preimage_size = require_all_same1(values(preimage_sizes));

  positive_int image_size = require_all_same1(values(image_sizes));

  if (image_size != 1) {
    return std::nullopt;
  }

  return preimage_size;
}

} // namespace FlexFlow

#endif
