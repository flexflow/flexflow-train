#include "op-attrs/ff_ordered/ff_ordered_head.h"
#include "utils/archetypes/value_type.h"

namespace FlexFlow {

using T = value_type<0>;

template std::optional<T> ff_ordered_head(FFOrdered<T> const &);

} // namespace FlexFlow
