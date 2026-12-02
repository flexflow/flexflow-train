#include "op-attrs/generic_operator_shard_binding.h"
#include "op-attrs/get_operator_space_to_parallel_tensor_space_mappings.h"
#include "op-attrs/operator_space_to_parallel_tensor_space_mapping.h"
#include "utils/containers/at_idx.h"
#include <libassert/assert.hpp>

namespace FlexFlow {

GenericOperatorShardBinding
    generic_operator_mapped_shard_binding_from_task_shard_binding(
        GenericOperatorTaskShardBinding const &abstracted) {
  return GenericOperatorShardBinding{
      /*tensor_coords=*/abstracted.tensor_coords,
  };
}

ParallelTensorSpaceCoordinate
    generic_operator_shard_binding_ptensor_space_coord_for_slot_name(
        GenericOperatorShardBinding const &op_task_signature,
        TensorSlotName const &slot_name) {
  return op_task_signature.tensor_coords.at(slot_name);
}

} // namespace FlexFlow
