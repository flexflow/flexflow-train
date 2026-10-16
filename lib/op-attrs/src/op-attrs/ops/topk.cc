#include "op-attrs/ops/topk.h"
#include "utils/not_implemented.h"

namespace FlexFlow {

TensorShape topk_get_output_shape(TopKAttrs const &, TensorShape const &) {
  NOT_IMPLEMENTED();
}

ParallelTensorDimDegrees
    topk_get_output_parallel_dim_degrees(TopKAttrs const &,
                                         ParallelTensorDimDegrees const &) {
  NOT_IMPLEMENTED();
}

StandardOperatorTaskGroup
    topk_get_task_group(TopKAttrs const &, ParallelTensorDimDegrees const &) {
  NOT_IMPLEMENTED();
}

} // namespace FlexFlow
