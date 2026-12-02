#ifndef _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_CONTAINERS_CHAIN_OPTIONAL_VALUES_H
#define _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_CONTAINERS_CHAIN_OPTIONAL_VALUES_H

#include "utils/containers/map_values.h"
#include <map>
#include <optional>

namespace FlexFlow {

template <typename K, typename V>
std::optional<std::map<K, V>>
    chain_optional_values(std::map<K, std::optional<V>> const &m) {
  for (auto const &[k, v] : m) {
    if (!v.has_value()) {
      return std::nullopt;
    }
  }

  return map_values(m,
                    [&](std::optional<V> const &v) -> V { return v.value(); });
}

} // namespace FlexFlow

#endif
