#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_STANDARD_OPERATOR_SHARD_SIGNATURE_INSTANCE_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_STANDARD_OPERATOR_SHARD_SIGNATURE_INSTANCE_H

#include "op-attrs/generic_operator_shard_binding.dtg.h"
#include "op-attrs/generic_operator_task_shard_binding.dtg.h"
#include "op-attrs/parallel_tensor_dim_degrees.dtg.h"
#include "op-attrs/task_space_coordinate.dtg.h"
#include "op-attrs/tensor_slot_name.dtg.h"
#include "utils/bidict/bidict.h"
#include <nlohmann/json.hpp>

namespace FlexFlow {

struct StandardOperatorShardSignatureInstance {
  StandardOperatorShardSignatureInstance() = delete;

  static StandardOperatorShardSignatureInstance from_binding_set(
      std::set<GenericOperatorShardBinding> const &shard_bindings);

  static std::optional<StandardOperatorShardSignatureInstance>
      try_from_binding_set(
          std::set<GenericOperatorShardBinding> const &shard_bindings);

  [[nodiscard]] bool
      operator==(StandardOperatorShardSignatureInstance const &) const;
  [[nodiscard]] bool
      operator!=(StandardOperatorShardSignatureInstance const &) const;

  [[nodiscard]] bool
      operator<(StandardOperatorShardSignatureInstance const &) const;
  [[nodiscard]] bool
      operator>(StandardOperatorShardSignatureInstance const &) const;
  [[nodiscard]] bool
      operator<=(StandardOperatorShardSignatureInstance const &) const;
  [[nodiscard]] bool
      operator>=(StandardOperatorShardSignatureInstance const &) const;

  [[nodiscard]] std::set<GenericOperatorShardBinding> const &
      get_shard_bindings() const;

private:
  std::set<GenericOperatorShardBinding> bindings;

private:
  explicit StandardOperatorShardSignatureInstance(
      std::set<GenericOperatorShardBinding> const &shard_bindings);

  [[nodiscard]] std::tuple<decltype(bindings) const &> tie() const;

  friend struct ::std::hash<StandardOperatorShardSignatureInstance>;
};

std::set<TensorSlotName>
    standard_operator_shard_signature_instance_get_slot_name_set(
        StandardOperatorShardSignatureInstance const &);

ParallelTensorDimDegrees
    parallel_tensor_space_for_standard_operator_shard_signature_instance_and_slot(
        StandardOperatorShardSignatureInstance const &,
        TensorSlotName slot_name);

nlohmann::json format_as(StandardOperatorShardSignatureInstance const &);
std::ostream &operator<<(std::ostream &,
                         StandardOperatorShardSignatureInstance const &);

} // namespace FlexFlow

namespace std {

template <>
struct hash<::FlexFlow::StandardOperatorShardSignatureInstance> {
  size_t operator()(
      ::FlexFlow::StandardOperatorShardSignatureInstance const &) const;
};

} // namespace std

namespace nlohmann {

template <>
struct adl_serializer<::FlexFlow::StandardOperatorShardSignatureInstance> {
  static ::FlexFlow::StandardOperatorShardSignatureInstance
      from_json(json const &j);
  static void
      to_json(json &j,
              ::FlexFlow::StandardOperatorShardSignatureInstance const &t);
};

} // namespace nlohmann

#endif
