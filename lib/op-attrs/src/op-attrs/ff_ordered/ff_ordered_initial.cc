#include "op-attrs/ff_ordered/ff_ordered_initial.h"
#include "utils/archetypes/value_type.h"

namespace FlexFlow {

using T = value_type<0>;

template std::optional<FFOrdered<T>> ff_ordered_initial(FFOrdered<T> const &);

} // namespace FlexFlow
