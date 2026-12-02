#include "utils/containers/copy_with_modification.h"
#include "utils/archetypes/value_type.h"

namespace FlexFlow {

using T = value_type<0>;

template T copy_with_modification(T const &, std::function<void(T &)> &&);

} // namespace FlexFlow
