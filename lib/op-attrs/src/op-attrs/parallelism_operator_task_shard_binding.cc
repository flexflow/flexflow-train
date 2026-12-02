#include "op-attrs/parallelism_operator_task_shard_binding.h"
#include <libassert/assert.hpp>

namespace FlexFlow {

ParallelTensorSpaceCoordinate parallelism_operator_task_shard_binding_get_slot(
    ParallelismOperatorTaskShardBinding const &b, TensorSlotName slot) {
  switch (slot) {
    case TensorSlotName::INPUT:
      return b.input_coord;
    case TensorSlotName::OUTPUT:
      return b.output_coord;
    default:
      PANIC(fmt::format(
          "ParallelismOperatorTaskShardBinding does not contain slot {}",
          slot));
  }
}

ParallelismOperatorShardBinding
    parallelism_operator_shard_binding_from_task_shard_binding(
        ParallelismOperatorTaskShardBinding const &b) {
  return ParallelismOperatorShardBinding{
      /*input_coord=*/b.input_coord,
      /*output_coord=*/b.output_coord,
  };
}

} // namespace FlexFlow
