#ifndef _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_NONNEGATIVE_INT_NONNEGATIVE_RANGE_H
#define _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_NONNEGATIVE_INT_NONNEGATIVE_RANGE_H

#include "utils/int_ge_two/int_ge_two.h"
#include "utils/nonnegative_int/nonnegative_int.h"
#include "utils/positive_int/positive_int.h"

namespace FlexFlow {

std::vector<nonnegative_int> nonnegative_range(nonnegative_int end);
std::vector<nonnegative_int> nonnegative_range(positive_int end);
std::vector<nonnegative_int> nonnegative_range(int_ge_two end);
std::vector<nonnegative_int>
    nonnegative_range(nonnegative_int start, nonnegative_int end, int step = 1);

} // namespace FlexFlow

#endif
