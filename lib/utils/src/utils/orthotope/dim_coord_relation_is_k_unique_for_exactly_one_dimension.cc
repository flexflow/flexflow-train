#include "utils/orthotope/dim_coord_relation_is_k_unique_for_exactly_one_dimension.h"
#include "utils/archetypes/ordered_value_type.h"

namespace FlexFlow {

using T = ordered_value_type<0>;

template bool is_left_k_unique_for_exactly_one_dimension(
    BinaryRelation<DimCoord<T>, DimCoord<T>> const &);
template bool is_right_k_unique_for_exactly_one_dimension(
    BinaryRelation<DimCoord<T>, DimCoord<T>> const &);
template bool is_k_hemiunique_for_exactly_one_dimension(
    BinaryRelation<DimCoord<T>, DimCoord<T>> const &);

} // namespace FlexFlow
