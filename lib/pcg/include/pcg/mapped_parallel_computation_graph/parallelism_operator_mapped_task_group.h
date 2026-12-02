#ifndef _FLEXFLOW_LIB_PCG_INCLUDE_PCG_MAPPED_PARALLEL_COMPUTATION_GRAPH_PARALLELISM_OPERATOR_MAPPED_TASK_GROUP_H
#define _FLEXFLOW_LIB_PCG_INCLUDE_PCG_MAPPED_PARALLEL_COMPUTATION_GRAPH_PARALLELISM_OPERATOR_MAPPED_TASK_GROUP_H

#include "op-attrs/parallelism_operator_shard_binding.dtg.h"
#include "op-attrs/parallelism_operator_shard_signature_instance.h"
#include "op-attrs/tensor_slot_name.dtg.h"
#include "pcg/machine_space_coordinate.dtg.h"
#include "utils/bidict/bidict.h"
#include "utils/binary_relation/binary_relation.h"
#include <nlohmann/json.hpp>

namespace FlexFlow {

struct ParallelismOperatorMappedTaskGroup {
  ParallelismOperatorMappedTaskGroup() = delete;

  static ParallelismOperatorMappedTaskGroup
      from_shard_signature_instance_and_output_mapping(
          ParallelismOperatorShardSignatureInstance const
              &generic_operator_shard_signature_instance,
          bidict<ParallelTensorSpaceCoordinate, MachineSpaceCoordinate> const
              &output_mapping);

  static ParallelismOperatorMappedTaskGroup
      from_output_mapping_to_binding_relation(
          BinaryRelation<MachineSpaceCoordinate,
                         ParallelismOperatorShardBinding> const &);

  [[nodiscard]] bool
      operator==(ParallelismOperatorMappedTaskGroup const &) const;
  [[nodiscard]] bool
      operator!=(ParallelismOperatorMappedTaskGroup const &) const;

  [[nodiscard]] bool
      operator<(ParallelismOperatorMappedTaskGroup const &) const;
  [[nodiscard]] bool
      operator>(ParallelismOperatorMappedTaskGroup const &) const;
  [[nodiscard]] bool
      operator<=(ParallelismOperatorMappedTaskGroup const &) const;
  [[nodiscard]] bool
      operator>=(ParallelismOperatorMappedTaskGroup const &) const;

  [[nodiscard]] ParallelismOperatorShardSignatureInstance const &
      get_shard_signature_instance() const;
  [[nodiscard]] bidict<ParallelTensorSpaceCoordinate,
                       MachineSpaceCoordinate> const &
      get_output_mapping() const;

  [[nodiscard]] bidict<MachineSpaceCoordinate, ParallelismOperatorShardBinding>
      get_shard_bindings() const;

private:
  ParallelismOperatorShardSignatureInstance
      generic_operator_shard_signature_instance;
  bidict<ParallelTensorSpaceCoordinate, MachineSpaceCoordinate> output_mapping;

private:
  explicit ParallelismOperatorMappedTaskGroup(
      ParallelismOperatorShardSignatureInstance const
          &generic_operator_shard_signature_instance,
      bidict<ParallelTensorSpaceCoordinate, MachineSpaceCoordinate> const
          &output_mapping);

  [[nodiscard]] std::tuple<decltype(generic_operator_shard_signature_instance)
                               const &,
                           decltype(output_mapping) const &>
      tie() const;

  friend struct ::std::hash<ParallelismOperatorMappedTaskGroup>;
};

nlohmann::json
    format_as(::FlexFlow::ParallelismOperatorMappedTaskGroup const &);
std::ostream &
    operator<<(std::ostream &,
               ::FlexFlow::ParallelismOperatorMappedTaskGroup const &);

} // namespace FlexFlow

namespace std {

template <>
struct hash<::FlexFlow::ParallelismOperatorMappedTaskGroup> {
  size_t
      operator()(::FlexFlow::ParallelismOperatorMappedTaskGroup const &) const;
};

} // namespace std

namespace nlohmann {

template <>
struct adl_serializer<::FlexFlow::ParallelismOperatorMappedTaskGroup> {
  static ::FlexFlow::ParallelismOperatorMappedTaskGroup
      from_json(json const &j);
  static void to_json(json &j,
                      ::FlexFlow::ParallelismOperatorMappedTaskGroup const &t);
};

} // namespace nlohmann

#endif
