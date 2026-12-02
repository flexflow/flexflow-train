#include "utils/binary_relation/binary_relation_invert.h"
#include "utils/archetypes/ordered_value_type.h"

namespace FlexFlow {

using L = ordered_value_type<0>;
using R = ordered_value_type<1>;

template BinaryRelation<R, L>
    binary_relation_invert(BinaryRelation<L, R> const &);

} // namespace FlexFlow
