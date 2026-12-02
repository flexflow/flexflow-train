#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_GET_SHARD_SIGNATURE_INSTANCE_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_GET_SHARD_SIGNATURE_INSTANCE_H

#include "op-attrs/computation_graph_op_attrs.dtg.h"
#include "op-attrs/contractive_parallel_op_attrs.dtg.h"
#include "op-attrs/contractive_parallelism_operator_shard_signature_instance.h"
#include "op-attrs/expansive_parallel_op_attrs.dtg.h"
#include "op-attrs/expansive_parallelism_operator_shard_signature_instance.h"
#include "op-attrs/generic_operator_shard_signature_instance.h"
#include "op-attrs/parallel_op_attrs.dtg.h"
#include "op-attrs/parallelism_operator_shard_signature_instance.h"
#include "op-attrs/pcg_operator_attrs.dtg.h"
#include "op-attrs/standard_operator_shard_signature_instance.h"

namespace FlexFlow {

GenericOperatorShardSignatureInstance
    get_generic_operator_shard_signature_instance(
        PCGOperatorAttrs const &,
        std::map<TensorSlotName, ParallelTensorDimDegrees> const
            &input_dim_degrees);

StandardOperatorShardSignatureInstance
    get_standard_operator_shard_signature_instance(
        ComputationGraphOpAttrs const &,
        std::map<TensorSlotName, ParallelTensorDimDegrees> const
            &input_dim_degrees);

ParallelismOperatorShardSignatureInstance
    get_parallelism_operator_shard_signature_instance(
        ParallelOpAttrs const &, ParallelTensorDimDegrees const &);

ExpansiveParallelismOperatorShardSignatureInstance
    get_expansive_parallelism_operator_shard_signature_instance(
        ExpansiveParallelOpAttrs const &,
        ParallelTensorDimDegrees const &input_dim_degrees);

ContractiveParallelismOperatorShardSignatureInstance
    get_contractive_parallelism_operator_shard_signature_instance(
        ContractiveParallelOpAttrs const &,
        ParallelTensorDimDegrees const &input_dim_degrees);

} // namespace FlexFlow

#endif
