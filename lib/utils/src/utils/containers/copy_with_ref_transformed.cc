#include "utils/containers/copy_with_ref_transformed.h"
#include "utils/archetypes/value_type.h"

namespace FlexFlow {

using T = value_type<0>;
using R = value_type<1>;

template T copy_with_ref_transformed(T const &,
                                     std::function<R &(T &)> &&,
                                     std::function<R(R)> &&);

} // namespace FlexFlow
