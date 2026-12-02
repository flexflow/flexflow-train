#ifndef _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_CONTAINERS_COPY_WITH_REF_TRANSFORMED_H
#define _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_CONTAINERS_COPY_WITH_REF_TRANSFORMED_H

namespace FlexFlow {

template <typename T, typename GetRef, typename F>
T copy_with_ref_transformed(T const &input, GetRef &&get_ref, F &&f) {
  T result = input;
  auto &ref = get_ref(result);
  ref = f(ref);
  return result;
}

} // namespace FlexFlow

#endif
