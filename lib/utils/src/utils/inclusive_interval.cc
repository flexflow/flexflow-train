#include "utils/inclusive_interval.h"
#include "utils/int_ge_two/int_ge_two.h"
#include "utils/nonnegative_int/nonnegative_int.h"
#include "utils/positive_int/positive_int.h"

namespace FlexFlow {

template struct InclusiveInterval<int>;
template struct InclusiveInterval<nonnegative_int>;
template struct InclusiveInterval<positive_int>;
template struct InclusiveInterval<int_ge_two>;

template InclusiveInterval<positive_int>
    operator+(InclusiveInterval<positive_int> const &, nonnegative_int);
template InclusiveInterval<positive_int>
    operator+(nonnegative_int, InclusiveInterval<positive_int> const &);
template InclusiveInterval<nonnegative_int>
    operator*(InclusiveInterval<positive_int> const &, nonnegative_int);
template InclusiveInterval<nonnegative_int>
    operator*(nonnegative_int, InclusiveInterval<positive_int> const &);

template InclusiveInterval<positive_int>
    smallest_inclusive_interval_containing_nonempty_set(
        nonempty_set<positive_int> const &);

template std::optional<InclusiveInterval<positive_int>>
    inclusive_interval_equivalent_to_nonempty_set(
        nonempty_set<positive_int> const &);

} // namespace FlexFlow
