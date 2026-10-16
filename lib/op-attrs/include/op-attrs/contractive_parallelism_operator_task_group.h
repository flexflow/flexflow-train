#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_CONTRACTIVE_PARALLELISM_OPERATOR_TASK_GROUP_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_CONTRACTIVE_PARALLELISM_OPERATOR_TASK_GROUP_H

#include "op-attrs/contractive_parallelism_operator_shard_signature_instance.h"
#include "op-attrs/contractive_parallelism_operator_task_shard_binding.dtg.h"
#include "op-attrs/operator_space_to_parallel_tensor_space_mapping.dtg.h"
#include "op-attrs/operator_task_space.dtg.h"
#include <fmt/format.h>
#include <nlohmann/json.hpp>

namespace FlexFlow {

struct ContractiveParallelismOperatorTaskGroup {
public:
  ContractiveParallelismOperatorTaskGroup() = delete;

  static ContractiveParallelismOperatorTaskGroup from_binding_set(
      std::set<ContractiveParallelismOperatorTaskShardBinding> const &);

  static std::optional<ContractiveParallelismOperatorTaskGroup>
      try_from_binding_set(
          std::set<ContractiveParallelismOperatorTaskShardBinding> const &);

  [[nodiscard]] bool
      operator==(ContractiveParallelismOperatorTaskGroup const &) const;
  [[nodiscard]] bool
      operator!=(ContractiveParallelismOperatorTaskGroup const &) const;

  [[nodiscard]] bool
      operator<(ContractiveParallelismOperatorTaskGroup const &) const;
  [[nodiscard]] bool
      operator>(ContractiveParallelismOperatorTaskGroup const &) const;
  [[nodiscard]] bool
      operator<=(ContractiveParallelismOperatorTaskGroup const &) const;
  [[nodiscard]] bool
      operator>=(ContractiveParallelismOperatorTaskGroup const &) const;

  [[nodiscard]] std::set<ContractiveParallelismOperatorTaskShardBinding> const &
      get_binding_set() const;

  ContractiveParallelismOperatorShardSignatureInstance
      get_shard_signature_instance() const;

  [[nodiscard]] ParallelTensorDimDegrees input_dim_degrees() const;
  [[nodiscard]] ParallelTensorDimDegrees output_dim_degrees() const;

private:
  std::set<ContractiveParallelismOperatorTaskShardBinding> bindings;

private:
  explicit ContractiveParallelismOperatorTaskGroup(
      std::set<ContractiveParallelismOperatorTaskShardBinding> const &bindings);

  [[nodiscard]] std::tuple<decltype(bindings) const &> tie() const;

  friend struct ::std::hash<ContractiveParallelismOperatorTaskGroup>;
};

OperatorTaskSpace task_space_for_contractive_parallelism_operator_task_group(
    ContractiveParallelismOperatorTaskGroup const &);

OperatorSpaceToParallelTensorSpaceMapping
    contractive_parallelism_operator_task_group_get_operator_to_ptensor_mapping(
        ContractiveParallelismOperatorTaskGroup const &, TensorSlotName);

OperatorSpaceToParallelTensorSpaceMapping
    contractive_parallelism_operator_task_group_get_operator_to_input_ptensor_mapping(
        ContractiveParallelismOperatorTaskGroup const &);

OperatorSpaceToParallelTensorSpaceMapping
    contractive_parallelism_operator_task_group_get_operator_to_output_ptensor_mapping(
        ContractiveParallelismOperatorTaskGroup const &);

nlohmann::json format_as(ContractiveParallelismOperatorTaskGroup const &);
std::ostream &operator<<(std::ostream &,
                         ContractiveParallelismOperatorTaskGroup const &);

} // namespace FlexFlow

namespace std {

template <>
struct hash<::FlexFlow::ContractiveParallelismOperatorTaskGroup> {
  size_t operator()(
      ::FlexFlow::ContractiveParallelismOperatorTaskGroup const &) const;
};

} // namespace std

namespace nlohmann {

template <>
struct adl_serializer<::FlexFlow::ContractiveParallelismOperatorTaskGroup> {
  static ::FlexFlow::ContractiveParallelismOperatorTaskGroup
      from_json(json const &j);
  static void
      to_json(json &j,
              ::FlexFlow::ContractiveParallelismOperatorTaskGroup const &t);
};

} // namespace nlohmann

#endif
