#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_PARALLELISM_OPERATOR_SHARD_SIGNATURE_INSTANCE_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_PARALLELISM_OPERATOR_SHARD_SIGNATURE_INSTANCE_H

#include "op-attrs/parallel_tensor_dim_degrees.dtg.h"
#include "op-attrs/parallelism_operator_shard_binding.dtg.h"
#include "op-attrs/task_space_coordinate.dtg.h"
#include "op-attrs/tensor_slot_name.dtg.h"
#include "utils/bidict/bidict.h"
#include "utils/fmt/json.h"
#include <nlohmann/json.hpp>

namespace FlexFlow {

struct ParallelismOperatorShardSignatureInstance {
  ParallelismOperatorShardSignatureInstance() = delete;

  static ParallelismOperatorShardSignatureInstance from_binding_set(
      std::set<ParallelismOperatorShardBinding> const &shard_bindings);

  static std::optional<ParallelismOperatorShardSignatureInstance>
      try_from_binding_set(
          std::set<ParallelismOperatorShardBinding> const &shard_bindings);

  [[nodiscard]] bool
      operator==(ParallelismOperatorShardSignatureInstance const &) const;
  [[nodiscard]] bool
      operator!=(ParallelismOperatorShardSignatureInstance const &) const;

  [[nodiscard]] bool
      operator<(ParallelismOperatorShardSignatureInstance const &) const;
  [[nodiscard]] bool
      operator>(ParallelismOperatorShardSignatureInstance const &) const;
  [[nodiscard]] bool
      operator<=(ParallelismOperatorShardSignatureInstance const &) const;
  [[nodiscard]] bool
      operator>=(ParallelismOperatorShardSignatureInstance const &) const;

  [[nodiscard]] std::set<ParallelismOperatorShardBinding> const &
      get_shard_bindings() const;

  [[nodiscard]] ParallelTensorDimDegrees input_dim_degrees() const;
  [[nodiscard]] ParallelTensorDimDegrees output_dim_degrees() const;

private:
  std::set<ParallelismOperatorShardBinding> bindings;

private:
  explicit ParallelismOperatorShardSignatureInstance(
      std::set<ParallelismOperatorShardBinding> const &shard_bindings);

  [[nodiscard]] std::tuple<decltype(bindings) const &> tie() const;

  friend struct ::std::hash<ParallelismOperatorShardSignatureInstance>;
};

ParallelTensorDimDegrees
    parallel_tensor_space_for_parallelism_operator_shard_signature_instance_and_slot(
        ParallelismOperatorShardSignatureInstance const &,
        TensorSlotName slot_name);

nlohmann::json format_as(ParallelismOperatorShardSignatureInstance const &);
std::ostream &operator<<(std::ostream &,
                         ParallelismOperatorShardSignatureInstance const &);

} // namespace FlexFlow

namespace std {

template <>
struct hash<::FlexFlow::ParallelismOperatorShardSignatureInstance> {
  size_t operator()(
      ::FlexFlow::ParallelismOperatorShardSignatureInstance const &) const;
};

} // namespace std

namespace nlohmann {

template <>
struct adl_serializer<::FlexFlow::ParallelismOperatorShardSignatureInstance> {
  static ::FlexFlow::ParallelismOperatorShardSignatureInstance
      from_json(json const &j);
  static void
      to_json(json &j,
              ::FlexFlow::ParallelismOperatorShardSignatureInstance const &t);
};

} // namespace nlohmann

#endif
