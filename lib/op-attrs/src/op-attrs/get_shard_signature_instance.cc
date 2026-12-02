#include "op-attrs/get_shard_signature_instance.h"
#include "op-attrs/generic_operator_task_group.h"
#include "op-attrs/get_operator_task_group.h"
#include "op-attrs/standard_operator_task_group.h"

namespace FlexFlow {

GenericOperatorShardSignatureInstance
    get_generic_operator_shard_signature_instance(
        PCGOperatorAttrs const &op_attrs,
        std::map<TensorSlotName, ParallelTensorDimDegrees> const
            &input_dim_degrees) {
  return generic_operator_shard_signature_instance_for_generic_operator_task_group(
      get_generic_operator_task_group(op_attrs, input_dim_degrees));
}

StandardOperatorShardSignatureInstance
    get_standard_operator_shard_signature_instance(
        ComputationGraphOpAttrs const &attrs,
        std::map<TensorSlotName, ParallelTensorDimDegrees> const
            &input_dim_degrees) {
  return get_standard_operator_task_group(attrs, input_dim_degrees)
      .get_shard_signature_instance();
}

ParallelismOperatorShardSignatureInstance
    get_parallelism_operator_shard_signature_instance(
        ParallelOpAttrs const &attrs,
        ParallelTensorDimDegrees const &input_degrees) {
  return get_parallelism_operator_task_group(attrs, input_degrees)
      .get_shard_signature_instance();
}

ExpansiveParallelismOperatorShardSignatureInstance
    get_expansive_parallelism_operator_shard_signature_instance(
        ExpansiveParallelOpAttrs const &attrs,
        ParallelTensorDimDegrees const &input_degrees) {
  return get_expansive_parallelism_operator_task_group(attrs, input_degrees)
      .get_shard_signature_instance();
}

ContractiveParallelismOperatorShardSignatureInstance
    get_contractive_parallelism_operator_shard_signature_instance(
        ContractiveParallelOpAttrs const &attrs,
        ParallelTensorDimDegrees const &input_degrees) {
  return get_contractive_parallelism_operator_task_group(attrs, input_degrees)
      .get_shard_signature_instance();
}

} // namespace FlexFlow
