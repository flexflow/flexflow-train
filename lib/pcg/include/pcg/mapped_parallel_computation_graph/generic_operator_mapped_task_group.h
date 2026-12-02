#ifndef _FLEXFLOW_LIB_PCG_INCLUDE_PCG_MAPPED_PARALLEL_COMPUTATION_GRAPH_GENERIC_OPERATOR_MAPPED_TASK_GROUP_H
#define _FLEXFLOW_LIB_PCG_INCLUDE_PCG_MAPPED_PARALLEL_COMPUTATION_GRAPH_GENERIC_OPERATOR_MAPPED_TASK_GROUP_H

#include "op-attrs/generic_operator_shard_binding.dtg.h"
#include "op-attrs/tensor_slot_name.dtg.h"
#include "pcg/machine_space_coordinate.dtg.h"
#include "pcg/mapped_parallel_computation_graph/generic_operator_mapped_shard_binding.dtg.h"
#include "pcg/mapped_parallel_computation_graph/parallelism_operator_mapped_task_group.h"
#include "pcg/mapped_parallel_computation_graph/standard_operator_mapped_task_group.h"
#include "utils/bidict/bidict.h"
#include <nlohmann/json.hpp>

namespace FlexFlow {

struct GenericOperatorMappedTaskGroup {
  GenericOperatorMappedTaskGroup() = delete;

  explicit GenericOperatorMappedTaskGroup(
      bidict<MachineSpaceCoordinate, GenericOperatorShardBinding> const
          &shard_bindings);

  [[nodiscard]] bool operator==(GenericOperatorMappedTaskGroup const &) const;
  [[nodiscard]] bool operator!=(GenericOperatorMappedTaskGroup const &) const;

  [[nodiscard]] bool operator<(GenericOperatorMappedTaskGroup const &) const;
  [[nodiscard]] bool operator>(GenericOperatorMappedTaskGroup const &) const;
  [[nodiscard]] bool operator<=(GenericOperatorMappedTaskGroup const &) const;
  [[nodiscard]] bool operator>=(GenericOperatorMappedTaskGroup const &) const;

  [[nodiscard]] bidict<MachineSpaceCoordinate,
                       GenericOperatorShardBinding> const &
      get_shard_bindings() const;

private:
  bidict<MachineSpaceCoordinate, GenericOperatorShardBinding> shard_bindings;

private:
  [[nodiscard]] std::tuple<decltype(shard_bindings) const &> tie() const;

  friend struct ::std::hash<GenericOperatorMappedTaskGroup>;
};

bidict<ParallelTensorSpaceCoordinate, MachineSpaceCoordinate>
    get_tensor_bindings_for_slot_name(GenericOperatorMappedTaskGroup const &,
                                      TensorSlotName const &);

std::set<GenericOperatorMappedShardBinding>
    get_generic_operator_mapped_shard_bindings_for_task_group(
        GenericOperatorMappedTaskGroup const &);

std::set<TensorSlotName> get_slot_names_for_generic_operator_mapped_task_group(
    GenericOperatorMappedTaskGroup const &);

nlohmann::json generic_operator_mapped_task_group_as_dot_json(
    GenericOperatorMappedTaskGroup const &);

nlohmann::json format_as(::FlexFlow::GenericOperatorMappedTaskGroup const &);
std::ostream &operator<<(std::ostream &,
                         ::FlexFlow::GenericOperatorMappedTaskGroup const &);

GenericOperatorMappedTaskGroup
    generic_operator_mapped_task_group_from_standard_op_group(
        StandardOperatorMappedTaskGroup const &);

GenericOperatorMappedTaskGroup
    generic_operator_mapped_task_group_from_parallelism_op_group(
        ParallelismOperatorMappedTaskGroup const &);

} // namespace FlexFlow

namespace std {

template <>
struct hash<::FlexFlow::GenericOperatorMappedTaskGroup> {
  size_t operator()(::FlexFlow::GenericOperatorMappedTaskGroup const &) const;
};

} // namespace std

namespace nlohmann {

template <>
struct adl_serializer<::FlexFlow::GenericOperatorMappedTaskGroup> {
  static ::FlexFlow::GenericOperatorMappedTaskGroup from_json(json const &j);
  static void to_json(json &j,
                      ::FlexFlow::GenericOperatorMappedTaskGroup const &t);
};

} // namespace nlohmann

#endif
