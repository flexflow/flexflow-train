#include "op-attrs/pcg_operator_attrs.h"
#include "op-attrs/get_op_type.h"
#include "op-attrs/ops/broadcast.h"
#include "op-attrs/ops/cast.h"
#include "op-attrs/ops/combine.h"
#include "op-attrs/ops/embedding.h"
#include "op-attrs/ops/linear.h"
#include "op-attrs/ops/reduction.h"
#include "op-attrs/ops/repartition.h"
#include "op-attrs/ops/replicate.h"
#include "op-attrs/ops/weight.h"
#include "utils/overload.h"

namespace FlexFlow {

bool is_parallel_op(PCGOperatorAttrs const &attrs) {
  return (attrs.has<CombineAttrs>() || attrs.has<ReductionAttrs>() ||
          attrs.has<RepartitionAttrs>() || attrs.has<ReplicateAttrs>());
}

OperatorType pcg_op_attrs_get_op_type(PCGOperatorAttrs const &attrs) {
  return attrs.visit<OperatorType>(
      [](auto const &x) { return get_op_type(x); });
}

nlohmann::json pcg_op_attrs_as_dot_json(PCGOperatorAttrs const &attrs) {
  nlohmann::json result = attrs;

  return result;
}

PCGOperatorAttrs pcg_op_attrs_from_compgraph_op_attrs(
    ComputationGraphOpAttrs const &cg_attrs) {
  return cg_attrs.visit<PCGOperatorAttrs>(overload{
      [](auto const &attrs) { return PCGOperatorAttrs{attrs}; },
  });
}

std::variant<ComputationGraphOpAttrs, ParallelOpAttrs>
    pcg_operator_attrs_as_standard_or_parallel(PCGOperatorAttrs const &attrs) {
  return attrs.visit<std::variant<ComputationGraphOpAttrs, ParallelOpAttrs>>(
      overload{[&](RepartitionAttrs const &repartition_attrs)
                   -> std::variant<ComputationGraphOpAttrs, ParallelOpAttrs> {
                 return ParallelOpAttrs{repartition_attrs};
               },
               [&](CombineAttrs const &combine_attrs)
                   -> std::variant<ComputationGraphOpAttrs, ParallelOpAttrs> {
                 return ParallelOpAttrs{combine_attrs};
               },
               [&](ReplicateAttrs const &replicate_attrs)
                   -> std::variant<ComputationGraphOpAttrs, ParallelOpAttrs> {
                 return ParallelOpAttrs{replicate_attrs};
               },
               [&](ReductionAttrs const &reduction_attrs)
                   -> std::variant<ComputationGraphOpAttrs, ParallelOpAttrs> {
                 return ParallelOpAttrs{reduction_attrs};
               },
               [&](auto const &standard_op_attrs)
                   -> std::variant<ComputationGraphOpAttrs, ParallelOpAttrs> {
                 return ComputationGraphOpAttrs{standard_op_attrs};
               }});
}

} // namespace FlexFlow
