#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_GENERIC_OPERATOR_SHARD_SIGNATURE_INSTANCE_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_GENERIC_OPERATOR_SHARD_SIGNATURE_INSTANCE_H

#include "op-attrs/generic_operator_shard_binding.dtg.h"
#include "op-attrs/generic_operator_task_shard_binding.dtg.h"
#include "op-attrs/parallel_tensor_dim_degrees.dtg.h"
#include "op-attrs/task_space_coordinate.dtg.h"
#include "op-attrs/tensor_slot_name.dtg.h"
#include "utils/bidict/bidict.h"
#include <nlohmann/json.hpp>

namespace FlexFlow {

struct GenericOperatorShardSignatureInstance {
  GenericOperatorShardSignatureInstance() = delete;

  static GenericOperatorShardSignatureInstance from_binding_set(
      std::set<GenericOperatorShardBinding> const &shard_bindings);

  [[nodiscard]] bool
      operator==(GenericOperatorShardSignatureInstance const &) const;
  [[nodiscard]] bool
      operator!=(GenericOperatorShardSignatureInstance const &) const;

  [[nodiscard]] bool
      operator<(GenericOperatorShardSignatureInstance const &) const;
  [[nodiscard]] bool
      operator>(GenericOperatorShardSignatureInstance const &) const;
  [[nodiscard]] bool
      operator<=(GenericOperatorShardSignatureInstance const &) const;
  [[nodiscard]] bool
      operator>=(GenericOperatorShardSignatureInstance const &) const;

  [[nodiscard]] std::set<GenericOperatorShardBinding> const &
      get_shard_bindings() const;

private:
  std::set<GenericOperatorShardBinding> bindings;

private:
  explicit GenericOperatorShardSignatureInstance(
      std::set<GenericOperatorShardBinding> const &shard_bindings);

  [[nodiscard]] std::tuple<decltype(bindings) const &> tie() const;

  friend struct ::std::hash<GenericOperatorShardSignatureInstance>;
};

std::set<TensorSlotName>
    generic_operator_shard_signature_instance_get_slot_name_set(
        GenericOperatorShardSignatureInstance const &);

ParallelTensorDimDegrees
    generic_operator_shard_signature_instance_parallel_tensor_space_for_slot(
        GenericOperatorShardSignatureInstance const &,
        TensorSlotName slot_name);

nlohmann::json format_as(GenericOperatorShardSignatureInstance const &);
std::ostream &operator<<(std::ostream &,
                         GenericOperatorShardSignatureInstance const &);

} // namespace FlexFlow

namespace std {

template <>
struct hash<::FlexFlow::GenericOperatorShardSignatureInstance> {
  size_t operator()(
      ::FlexFlow::GenericOperatorShardSignatureInstance const &) const;
};

} // namespace std

namespace nlohmann {

template <>
struct adl_serializer<::FlexFlow::GenericOperatorShardSignatureInstance> {
  static ::FlexFlow::GenericOperatorShardSignatureInstance
      from_json(json const &j);
  static void
      to_json(json &j,
              ::FlexFlow::GenericOperatorShardSignatureInstance const &t);
};

} // namespace nlohmann

#endif
