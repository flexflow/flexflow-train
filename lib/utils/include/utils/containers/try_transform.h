#ifndef _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_CONTAINERS_TRY_TRANSFORM_H
#define _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_CONTAINERS_TRY_TRANSFORM_H

#include "utils/containers/remove_cvref_t.h"
#include "utils/containers/unwrap_optional.h"
#include <optional>
#include <set>

namespace FlexFlow {

template <typename In,
          typename F,
          typename Out =
              remove_cvref_t<unwrap_optional_t<std::invoke_result_t<F, In>>>>
std::optional<std::set<Out>> try_transform(std::set<In> const &s, F &&f) {
  std::set<Out> result;
  for (In const &e : s) {
    std::optional<Out> o = f(e);
    if (o.has_value()) {
      result.emplace_hint(result.cend(), o.value());
    } else {
      return std::nullopt;
    }
  }
  return result;
}

} // namespace FlexFlow

#endif
