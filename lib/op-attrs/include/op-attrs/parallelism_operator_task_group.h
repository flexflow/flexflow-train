#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_PARALLELISM_OPERATOR_TASK_GROUP_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_PARALLELISM_OPERATOR_TASK_GROUP_H

#include "op-attrs/contractive_parallelism_operator_task_group.h"
#include "op-attrs/expansive_parallelism_operator_task_group.h"
#include "op-attrs/generic_operator_shard_signature_instance.h"
#include "op-attrs/operator_task_space.dtg.h"
#include "op-attrs/parallel_tensor_dim_degrees.dtg.h"
#include "op-attrs/parallelism_operator_shard_signature_instance.h"
#include "op-attrs/parallelism_operator_task_shard_binding.dtg.h"
#include "op-attrs/task_space_coordinate.dtg.h"
#include "op-attrs/tensor_slot_name.dtg.h"
#include <nlohmann/json.hpp>

namespace FlexFlow {

struct ParallelismOperatorTaskGroup {
  ParallelismOperatorTaskGroup() = delete;

  static ParallelismOperatorTaskGroup from_binding_set(
      std::set<ParallelismOperatorTaskShardBinding> const &binding_set);

  [[nodiscard]] bool operator==(ParallelismOperatorTaskGroup const &) const;
  [[nodiscard]] bool operator!=(ParallelismOperatorTaskGroup const &) const;

  [[nodiscard]] bool operator<(ParallelismOperatorTaskGroup const &) const;
  [[nodiscard]] bool operator>(ParallelismOperatorTaskGroup const &) const;
  [[nodiscard]] bool operator<=(ParallelismOperatorTaskGroup const &) const;
  [[nodiscard]] bool operator>=(ParallelismOperatorTaskGroup const &) const;

  [[nodiscard]] std::set<ParallelismOperatorTaskShardBinding> const &
      get_shard_bindings() const;

  [[nodiscard]] ParallelismOperatorShardSignatureInstance
      get_shard_signature_instance() const;

private:
  std::set<ParallelismOperatorTaskShardBinding> bindings;

private:
  explicit ParallelismOperatorTaskGroup(
      std::set<ParallelismOperatorTaskShardBinding> const &shard_bindings);

  [[nodiscard]] std::tuple<decltype(bindings) const &> tie() const;

  friend struct ::std::hash<ParallelismOperatorTaskGroup>;
};

ParallelismOperatorTaskGroup parallelism_operator_task_group_from_expansive(
    ExpansiveParallelismOperatorTaskGroup const &);

ParallelismOperatorTaskGroup parallelism_operator_task_group_from_contractive(
    ContractiveParallelismOperatorTaskGroup const &);

std::optional<ExpansiveParallelismOperatorTaskGroup>
    parallelism_operator_task_group_try_require_expansive(
        ParallelismOperatorTaskGroup const &);

std::optional<ContractiveParallelismOperatorTaskGroup>
    parallelism_operator_task_group_try_require_contractive(
        ParallelismOperatorTaskGroup const &);

std::variant<ExpansiveParallelismOperatorTaskGroup,
             ContractiveParallelismOperatorTaskGroup>
    parallelism_operator_task_group_as_expansive_or_contractive(
        ParallelismOperatorTaskGroup const &);

OperatorTaskSpace task_space_for_parallelism_operator_task_group(
    ParallelismOperatorTaskGroup const &);

ParallelTensorDimDegrees
    parallel_tensor_space_for_parallelism_operator_task_group_and_slot(
        ParallelismOperatorTaskGroup const &, TensorSlotName slot_name);

ParallelismOperatorShardBinding
    parallelism_op_task_group_get_binding_for_task_space_coord(
        ParallelismOperatorTaskGroup const &, TaskSpaceCoordinate const &);

OperatorSpaceToParallelTensorSpaceMapping
    parallelism_operator_task_group_get_operator_to_ptensor_mapping(
        ParallelismOperatorTaskGroup const &, TensorSlotName);

nlohmann::json format_as(ParallelismOperatorTaskGroup const &);
std::ostream &operator<<(std::ostream &, ParallelismOperatorTaskGroup const &);

} // namespace FlexFlow

namespace std {

template <>
struct hash<::FlexFlow::ParallelismOperatorTaskGroup> {
  size_t operator()(::FlexFlow::ParallelismOperatorTaskGroup const &) const;
};

} // namespace std

namespace nlohmann {

template <>
struct adl_serializer<::FlexFlow::ParallelismOperatorTaskGroup> {
  static ::FlexFlow::ParallelismOperatorTaskGroup from_json(json const &j);
  static void to_json(json &j,
                      ::FlexFlow::ParallelismOperatorTaskGroup const &t);
};

} // namespace nlohmann

#endif
