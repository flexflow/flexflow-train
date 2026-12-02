#include "utils/containers/copy_and_transform.h"
#include "utils/archetypes/value_type.h"

namespace FlexFlow {

using T = value_type<0>;

template T copy_and_transform(T const &, std::function<T(T)> &&);

} // namespace FlexFlow
