#ifndef _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_CONTAINERS_COPY_AND_TRANSFORM_H
#define _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_CONTAINERS_COPY_AND_TRANSFORM_H

namespace FlexFlow {

template <typename T, typename F>
T copy_and_transform(T const &input, F &&f) {
  T result = input;
  return f(result);
}

} // namespace FlexFlow

#endif
