#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_EXPANSIVE_PARALLELISM_OPERATOR_SHARD_SIGNATURE_INSTANCE_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_EXPANSIVE_PARALLELISM_OPERATOR_SHARD_SIGNATURE_INSTANCE_H

#include "op-attrs/parallel_tensor_dim_degrees.dtg.h"
#include "op-attrs/parallelism_operator_shard_binding.dtg.h"
#include "op-attrs/parallelism_operator_shard_signature_instance.h"
#include "utils/one_to_many/one_to_many.h"
#include <nlohmann/json.hpp>
#include <set>

namespace FlexFlow {

struct ExpansiveParallelismOperatorShardSignatureInstance {
  ExpansiveParallelismOperatorShardSignatureInstance() = delete;

  static ExpansiveParallelismOperatorShardSignatureInstance from_binding_set(
      std::set<ParallelismOperatorShardBinding> const &binding_set);

  static std::optional<ExpansiveParallelismOperatorShardSignatureInstance>
      try_from_binding_set(
          std::set<ParallelismOperatorShardBinding> const &binding_set);

  [[nodiscard]] bool operator==(
      ExpansiveParallelismOperatorShardSignatureInstance const &) const;
  [[nodiscard]] bool operator!=(
      ExpansiveParallelismOperatorShardSignatureInstance const &) const;

  [[nodiscard]] bool operator<(
      ExpansiveParallelismOperatorShardSignatureInstance const &) const;
  [[nodiscard]] bool operator>(
      ExpansiveParallelismOperatorShardSignatureInstance const &) const;
  [[nodiscard]] bool operator<=(
      ExpansiveParallelismOperatorShardSignatureInstance const &) const;
  [[nodiscard]] bool operator>=(
      ExpansiveParallelismOperatorShardSignatureInstance const &) const;

  [[nodiscard]] std::set<ParallelismOperatorShardBinding> const &
      get_shard_bindings() const;

  [[nodiscard]] OneToMany<ParallelTensorSpaceCoordinate,
                          ParallelTensorSpaceCoordinate>
      get_coord_relation() const;

  [[nodiscard]] ParallelismOperatorShardSignatureInstance
      as_parallelism_operator_shard_signature_instance() const;

  [[nodiscard]] ParallelTensorDimDegrees input_dim_degrees() const;
  [[nodiscard]] ParallelTensorDimDegrees output_dim_degrees() const;

  [[nodiscard]] ParallelTensorDimDegrees
      output_dim_degrees_for_single_input_piece() const;

private:
  std::set<ParallelismOperatorShardBinding> bindings;

private:
  explicit ExpansiveParallelismOperatorShardSignatureInstance(
      std::set<ParallelismOperatorShardBinding> const &shard_bindings);

  [[nodiscard]] std::tuple<decltype(bindings) const &> tie() const;

  friend struct ::std::hash<ExpansiveParallelismOperatorShardSignatureInstance>;
};

nlohmann::json
    format_as(ExpansiveParallelismOperatorShardSignatureInstance const &);
std::ostream &
    operator<<(std::ostream &,
               ExpansiveParallelismOperatorShardSignatureInstance const &);

} // namespace FlexFlow

namespace std {

template <>
struct hash<::FlexFlow::ExpansiveParallelismOperatorShardSignatureInstance> {
  size_t operator()(
      ::FlexFlow::ExpansiveParallelismOperatorShardSignatureInstance const &)
      const;
};

} // namespace std

namespace nlohmann {

template <>
struct adl_serializer<
    ::FlexFlow::ExpansiveParallelismOperatorShardSignatureInstance> {
  static ::FlexFlow::ExpansiveParallelismOperatorShardSignatureInstance
      from_json(json const &j);
  static void to_json(
      json &j,
      ::FlexFlow::ExpansiveParallelismOperatorShardSignatureInstance const &t);
};

} // namespace nlohmann

#endif
