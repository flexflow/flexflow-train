#include "op-attrs/parallelism_operator_shard_binding.h"
#include <libassert/assert.hpp>

namespace FlexFlow {

ParallelTensorSpaceCoordinate parallelism_operator_shard_binding_get_slot_name(
    ParallelismOperatorShardBinding const &binding, TensorSlotName slot_name) {
  switch (slot_name) {
    case TensorSlotName::INPUT:
      return binding.input_coord;
    case TensorSlotName::OUTPUT:
      return binding.output_coord;
    default:
      PANIC(fmt::format(
          "Invalid TensorSlotName for ParallelismOperatorShardBinding: {}",
          slot_name));
  }
}

GenericOperatorShardBinding
    generic_operator_shard_binding_from_parallelism_operator_shard_binding(
        ParallelismOperatorShardBinding const &b) {
  return GenericOperatorShardBinding{
      /*tensor_coords=*/{
          {
              TensorSlotName::INPUT,
              b.input_coord,
          },
          {
              TensorSlotName::OUTPUT,
              b.output_coord,
          },
      },
  };
}

} // namespace FlexFlow
