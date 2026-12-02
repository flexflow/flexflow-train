#include "op-attrs/parallel_tensor_space_delta.h"
#include "utils/int_ge_two/int_ge_two.h"
#include "utils/nonnegative_int/nonnegative_int.h"
#include "utils/positive_int/positive_int.h"

namespace FlexFlow {

template struct ParallelTensorSpaceDelta<int>;
template struct ParallelTensorSpaceDelta<nonnegative_int>;
template struct ParallelTensorSpaceDelta<positive_int>;
template struct ParallelTensorSpaceDelta<int_ge_two>;

} // namespace FlexFlow
