#include "utils/containers/chain_optional_values.h"
#include "utils/archetypes/ordered_value_type.h"
#include "utils/archetypes/value_type.h"

namespace FlexFlow {

using K = ordered_value_type<0>;
using V = value_type<1>;

template std::optional<std::map<K, V>>
    chain_optional_values(std::map<K, std::optional<V>> const &);

} // namespace FlexFlow
