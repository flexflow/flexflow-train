#include "op-attrs/generic_operator_task_group.h"
#include "op-attrs/generic_operator_shard_binding.h"
#include "op-attrs/parallelism_operator_shard_binding.h"
#include "op-attrs/parallelism_operator_task_group.h"
#include "op-attrs/parallelism_operator_task_shard_binding.h"
#include "op-attrs/standard_operator_task_group.h"
#include "utils/overload.h"

namespace FlexFlow {

GenericOperatorShardBinding
    generic_op_task_group_get_binding_for_task_space_coord(
        GenericOperatorTaskGroup const &task_group,
        TaskSpaceCoordinate const &task_coord) {
  return task_group.visit<GenericOperatorShardBinding>(overload{
      [&](StandardOperatorTaskGroup const &standard_op_task_group)
          -> GenericOperatorShardBinding {
        return standard_op_task_group_get_binding_for_task_space_coord(
            standard_op_task_group, task_coord);
      },
      [&](ParallelismOperatorTaskGroup const &parallelism_op_task_group)
          -> GenericOperatorShardBinding {
        ParallelismOperatorShardBinding parallelism_shard_binding =
            parallelism_op_task_group_get_binding_for_task_space_coord(
                parallelism_op_task_group, task_coord);

        return GenericOperatorShardBinding{
            /*tensor_coords=*/{
                {
                    TensorSlotName::INPUT,
                    parallelism_shard_binding.input_coord,
                },
                {
                    TensorSlotName::OUTPUT,
                    parallelism_shard_binding.output_coord,
                },
            },
        };
      }});
}

[[nodiscard]] GenericOperatorShardSignatureInstance
    generic_operator_shard_signature_instance_for_generic_operator_task_group(
        GenericOperatorTaskGroup const &task_group) {
  return task_group.visit<GenericOperatorShardSignatureInstance>(overload{
      [&](StandardOperatorTaskGroup const &standard_op_task_group)
          -> GenericOperatorShardSignatureInstance {
        return GenericOperatorShardSignatureInstance::from_binding_set(transform(
            standard_op_task_group.get_shard_bindings(),
            [&](GenericOperatorTaskShardBinding const &b)
                -> GenericOperatorShardBinding {
              return generic_operator_mapped_shard_binding_from_task_shard_binding(
                  b);
            }));
      },
      [&](ParallelismOperatorTaskGroup const &parallelism_op_task_group)
          -> GenericOperatorShardSignatureInstance {
        return GenericOperatorShardSignatureInstance::from_binding_set(transform(
            parallelism_op_task_group.get_shard_bindings(),
            [&](ParallelismOperatorTaskShardBinding const &b)
                -> GenericOperatorShardBinding {
              return generic_operator_shard_binding_from_parallelism_operator_shard_binding(
                  parallelism_operator_shard_binding_from_task_shard_binding(
                      b));
            }));
      },
  });
}

OperatorTaskSpace task_space_for_generic_operator_task_group(
    GenericOperatorTaskGroup const &task_group) {
  return task_group.visit<OperatorTaskSpace>(overload{
      [&](StandardOperatorTaskGroup const &standard_op_task_group)
          -> OperatorTaskSpace {
        return task_space_for_standard_operator_task_group(
            standard_op_task_group);
      },
      [&](ParallelismOperatorTaskGroup const &parallelism_op_task_group)
          -> OperatorTaskSpace {
        return task_space_for_parallelism_operator_task_group(
            parallelism_op_task_group);
      },
  });
}

OperatorSpaceToParallelTensorSpaceMapping
    generic_operator_task_group_get_operator_to_ptensor_mapping(
        GenericOperatorTaskGroup const &task_group, TensorSlotName slot_name) {
  return task_group.visit<OperatorSpaceToParallelTensorSpaceMapping>(overload{
      [&](StandardOperatorTaskGroup const &standard_op_task_group)
          -> OperatorSpaceToParallelTensorSpaceMapping {
        return standard_operator_task_group_get_operator_to_ptensor_mapping(
            standard_op_task_group, slot_name);
      },
      [&](ParallelismOperatorTaskGroup const &parallelism_op_task_group)
          -> OperatorSpaceToParallelTensorSpaceMapping {
        return parallelism_operator_task_group_get_operator_to_ptensor_mapping(
            parallelism_op_task_group, slot_name);
      },
  });
}

} // namespace FlexFlow
