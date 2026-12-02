#include "utils/containers/try_transform.h"
#include "utils/archetypes/ordered_value_type.h"

namespace FlexFlow {

using O_In = ordered_value_type<0>;
using O_Out = ordered_value_type<1>;

template std::optional<std::set<O_Out>>
    try_transform(std::set<O_In> const &,
                  std::function<std::optional<O_Out>(O_In const &)> &&);

} // namespace FlexFlow
