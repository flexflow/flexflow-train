#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_CONTRACTIVE_PARALLELISM_OPERATOR_SHARD_SIGNATURE_INSTANCE_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_CONTRACTIVE_PARALLELISM_OPERATOR_SHARD_SIGNATURE_INSTANCE_H

#include "op-attrs/parallel_tensor_dim_degrees.dtg.h"
#include "op-attrs/parallelism_operator_shard_binding.dtg.h"
#include "op-attrs/parallelism_operator_shard_signature_instance.h"
#include "op-attrs/task_space_coordinate.dtg.h"
#include "op-attrs/tensor_slot_name.dtg.h"
#include "utils/bidict/bidict.h"
#include "utils/many_to_one/many_to_one.h"
#include <nlohmann/json.hpp>

namespace FlexFlow {

struct ContractiveParallelismOperatorShardSignatureInstance {
  ContractiveParallelismOperatorShardSignatureInstance() = delete;

  static ContractiveParallelismOperatorShardSignatureInstance from_binding_set(
      std::set<ParallelismOperatorShardBinding> const &shard_bindings);

  static std::optional<ContractiveParallelismOperatorShardSignatureInstance>
      try_from_binding_set(
          std::set<ParallelismOperatorShardBinding> const &shard_bindings);

  [[nodiscard]] bool operator==(
      ContractiveParallelismOperatorShardSignatureInstance const &) const;
  [[nodiscard]] bool operator!=(
      ContractiveParallelismOperatorShardSignatureInstance const &) const;

  [[nodiscard]] bool operator<(
      ContractiveParallelismOperatorShardSignatureInstance const &) const;
  [[nodiscard]] bool operator>(
      ContractiveParallelismOperatorShardSignatureInstance const &) const;
  [[nodiscard]] bool operator<=(
      ContractiveParallelismOperatorShardSignatureInstance const &) const;
  [[nodiscard]] bool operator>=(
      ContractiveParallelismOperatorShardSignatureInstance const &) const;

  [[nodiscard]] std::set<ParallelismOperatorShardBinding> const &
      get_shard_bindings() const;

  [[nodiscard]] ManyToOne<ParallelTensorSpaceCoordinate,
                          ParallelTensorSpaceCoordinate>
      get_coord_relation() const;

  [[nodiscard]] ParallelismOperatorShardSignatureInstance
      as_parallelism_operator_shard_signature_instance() const;

  [[nodiscard]] ParallelTensorDimDegrees input_dim_degrees() const;
  [[nodiscard]] ParallelTensorDimDegrees output_dim_degrees() const;

  [[nodiscard]] ParallelTensorDimDegrees
      input_dim_degrees_for_single_output_piece() const;

private:
  std::set<ParallelismOperatorShardBinding> bindings;

private:
  explicit ContractiveParallelismOperatorShardSignatureInstance(
      std::set<ParallelismOperatorShardBinding> const &shard_bindings);

  [[nodiscard]] std::tuple<decltype(bindings) const &> tie() const;

  friend struct ::std::hash<
      ContractiveParallelismOperatorShardSignatureInstance>;
};

nlohmann::json
    format_as(ContractiveParallelismOperatorShardSignatureInstance const &);
std::ostream &
    operator<<(std::ostream &,
               ContractiveParallelismOperatorShardSignatureInstance const &);

} // namespace FlexFlow

namespace std {

template <>
struct hash<::FlexFlow::ContractiveParallelismOperatorShardSignatureInstance> {
  size_t operator()(
      ::FlexFlow::ContractiveParallelismOperatorShardSignatureInstance const &)
      const;
};

} // namespace std

namespace nlohmann {

template <>
struct adl_serializer<
    ::FlexFlow::ContractiveParallelismOperatorShardSignatureInstance> {
  static ::FlexFlow::ContractiveParallelismOperatorShardSignatureInstance
      from_json(json const &j);
  static void to_json(
      json &j,
      ::FlexFlow::ContractiveParallelismOperatorShardSignatureInstance const
          &t);
};

} // namespace nlohmann

#endif
