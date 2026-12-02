#ifndef _FLEXFLOW_LIB_PCG_INCLUDE_PCG_MAPPED_PARALLEL_COMPUTATION_GRAPH_STANDARD_OPERATOR_MAPPED_TASK_GROUP_H
#define _FLEXFLOW_LIB_PCG_INCLUDE_PCG_MAPPED_PARALLEL_COMPUTATION_GRAPH_STANDARD_OPERATOR_MAPPED_TASK_GROUP_H

#include "op-attrs/generic_operator_shard_binding.dtg.h"
#include "op-attrs/tensor_slot_name.dtg.h"
#include "pcg/machine_space_coordinate.dtg.h"
#include "utils/bidict/bidict.h"
#include <nlohmann/json.hpp>

namespace FlexFlow {

struct StandardOperatorMappedTaskGroup {
  StandardOperatorMappedTaskGroup() = delete;

  explicit StandardOperatorMappedTaskGroup(
      bidict<MachineSpaceCoordinate, GenericOperatorShardBinding> const
          &shard_bindings);

  [[nodiscard]] bool operator==(StandardOperatorMappedTaskGroup const &) const;
  [[nodiscard]] bool operator!=(StandardOperatorMappedTaskGroup const &) const;

  [[nodiscard]] bool operator<(StandardOperatorMappedTaskGroup const &) const;
  [[nodiscard]] bool operator>(StandardOperatorMappedTaskGroup const &) const;
  [[nodiscard]] bool operator<=(StandardOperatorMappedTaskGroup const &) const;
  [[nodiscard]] bool operator>=(StandardOperatorMappedTaskGroup const &) const;

  [[nodiscard]] bidict<MachineSpaceCoordinate,
                       GenericOperatorShardBinding> const &
      get_shard_bindings() const;

private:
  bidict<MachineSpaceCoordinate, GenericOperatorShardBinding> shard_bindings;

private:
  [[nodiscard]] std::tuple<decltype(shard_bindings) const &> tie() const;

  friend struct ::std::hash<StandardOperatorMappedTaskGroup>;
};

nlohmann::json format_as(::FlexFlow::StandardOperatorMappedTaskGroup const &);
std::ostream &operator<<(std::ostream &,
                         ::FlexFlow::StandardOperatorMappedTaskGroup const &);

} // namespace FlexFlow

namespace std {

template <>
struct hash<::FlexFlow::StandardOperatorMappedTaskGroup> {
  size_t operator()(::FlexFlow::StandardOperatorMappedTaskGroup const &) const;
};

} // namespace std

namespace nlohmann {

template <>
struct adl_serializer<::FlexFlow::StandardOperatorMappedTaskGroup> {
  static ::FlexFlow::StandardOperatorMappedTaskGroup from_json(json const &j);
  static void to_json(json &j,
                      ::FlexFlow::StandardOperatorMappedTaskGroup const &t);
};

} // namespace nlohmann

#endif
