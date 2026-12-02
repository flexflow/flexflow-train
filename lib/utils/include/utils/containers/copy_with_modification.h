#ifndef _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_CONTAINERS_COPY_WITH_MODIFICATION_H
#define _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_CONTAINERS_COPY_WITH_MODIFICATION_H

namespace FlexFlow {

template <typename T, typename F>
T copy_with_modification(T const &input, F &&f) {
  T result = input;
  f(result);
  return result;
}

} // namespace FlexFlow

#endif
