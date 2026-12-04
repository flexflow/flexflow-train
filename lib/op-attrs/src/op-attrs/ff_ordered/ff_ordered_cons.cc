#include "op-attrs/ff_ordered/ff_ordered_cons.h"
#include "utils/archetypes/value_type.h"

namespace FlexFlow {

using T = value_type<0>;

template FFOrdered<T> ff_ordered_cons(T const &, FFOrdered<T> const &);

} // namespace FlexFlow
