#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_EXPANSIVE_PARALLELISM_OPERATOR_TASK_GROUP_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_EXPANSIVE_PARALLELISM_OPERATOR_TASK_GROUP_H

#include "op-attrs/expansive_parallelism_operator_shard_signature_instance.h"
#include "op-attrs/expansive_parallelism_operator_task_shard_binding.dtg.h"
#include "op-attrs/operator_space_to_parallel_tensor_space_mapping.dtg.h"
#include "op-attrs/operator_task_space.dtg.h"
#include "op-attrs/parallel_tensor_dim_degrees.dtg.h"
#include <fmt/format.h>
#include <nlohmann/json.hpp>

namespace FlexFlow {

struct ExpansiveParallelismOperatorTaskGroup {
public:
  ExpansiveParallelismOperatorTaskGroup() = delete;

  static ExpansiveParallelismOperatorTaskGroup from_binding_set(
      std::set<ExpansiveParallelismOperatorTaskShardBinding> const &);

  static std::optional<ExpansiveParallelismOperatorTaskGroup>
      try_from_binding_set(
          std::set<ExpansiveParallelismOperatorTaskShardBinding> const &);

  [[nodiscard]] bool
      operator==(ExpansiveParallelismOperatorTaskGroup const &) const;
  [[nodiscard]] bool
      operator!=(ExpansiveParallelismOperatorTaskGroup const &) const;

  [[nodiscard]] bool
      operator<(ExpansiveParallelismOperatorTaskGroup const &) const;
  [[nodiscard]] bool
      operator>(ExpansiveParallelismOperatorTaskGroup const &) const;
  [[nodiscard]] bool
      operator<=(ExpansiveParallelismOperatorTaskGroup const &) const;
  [[nodiscard]] bool
      operator>=(ExpansiveParallelismOperatorTaskGroup const &) const;

  [[nodiscard]] std::set<ExpansiveParallelismOperatorTaskShardBinding> const &
      get_binding_set() const;

  [[nodiscard]] ExpansiveParallelismOperatorShardSignatureInstance
      get_shard_signature_instance() const;

  [[nodiscard]] ParallelTensorDimDegrees input_dim_degrees() const;
  [[nodiscard]] ParallelTensorDimDegrees output_dim_degrees() const;

private:
  std::set<ExpansiveParallelismOperatorTaskShardBinding> bindings;

private:
  explicit ExpansiveParallelismOperatorTaskGroup(
      std::set<ExpansiveParallelismOperatorTaskShardBinding> const &bindings);

  ExpansiveParallelismOperatorShardSignatureInstance
      check_can_form_shard_signature_instance() const;

  [[nodiscard]] std::tuple<decltype(bindings) const &> tie() const;

  friend struct ::std::hash<ExpansiveParallelismOperatorTaskGroup>;
};

OperatorTaskSpace task_space_for_expansive_parallelism_operator_task_group(
    ExpansiveParallelismOperatorTaskGroup const &);

OperatorSpaceToParallelTensorSpaceMapping
    expansive_parallelism_operator_task_group_get_operator_to_ptensor_mapping(
        ExpansiveParallelismOperatorTaskGroup const &, TensorSlotName);

OperatorSpaceToParallelTensorSpaceMapping
    expansive_parallelism_operator_task_group_get_operator_to_input_ptensor_mapping(
        ExpansiveParallelismOperatorTaskGroup const &);

OperatorSpaceToParallelTensorSpaceMapping
    expansive_parallelism_operator_task_group_get_operator_to_output_ptensor_mapping(
        ExpansiveParallelismOperatorTaskGroup const &);

nlohmann::json format_as(ExpansiveParallelismOperatorTaskGroup const &);
std::ostream &operator<<(std::ostream &,
                         ExpansiveParallelismOperatorTaskGroup const &);

} // namespace FlexFlow

namespace std {

template <>
struct hash<::FlexFlow::ExpansiveParallelismOperatorTaskGroup> {
  size_t operator()(
      ::FlexFlow::ExpansiveParallelismOperatorTaskGroup const &) const;
};

} // namespace std

namespace nlohmann {

template <>
struct adl_serializer<::FlexFlow::ExpansiveParallelismOperatorTaskGroup> {
  static ::FlexFlow::ExpansiveParallelismOperatorTaskGroup
      from_json(json const &j);
  static void
      to_json(json &j,
              ::FlexFlow::ExpansiveParallelismOperatorTaskGroup const &t);
};

} // namespace nlohmann

#endif
