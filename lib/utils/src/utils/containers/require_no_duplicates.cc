#include "utils/containers/require_no_duplicates.h"
#include "utils/archetypes/ordered_value_type.h"

namespace FlexFlow {

using T = ordered_value_type<0>;

template std::set<T> require_no_duplicates(std::vector<T> const &);

} // namespace FlexFlow
