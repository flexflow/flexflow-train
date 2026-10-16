#include "op-attrs/contractive_parallelism_operator_task_group.h"
#include "op-attrs/contractive_parallelism_operator_task_shard_binding.h"
#include "op-attrs/operator_task_space.h"
#include "op-attrs/parallel_tensor_dim_degrees.h"
#include "op-attrs/parallel_tensor_space_coordinate.h"
#include "op-attrs/task_space_coordinate.h"
#include "utils/bidict/algorithms/bidict_from_map.h"
#include "utils/containers/flatmap.h"
#include "utils/containers/generate_map2.h"
#include "utils/containers/require_no_duplicates.h"
#include "utils/containers/set_of.h"
#include "utils/containers/transform.h"
#include "utils/containers/vector_of.h"
#include "utils/one_to_many/one_to_many_from_l_to_r_mapping.h"
#include "utils/orthotope/minimal_dim_domain.h"

namespace FlexFlow {

ContractiveParallelismOperatorTaskGroup
    ContractiveParallelismOperatorTaskGroup::from_binding_set(
        std::set<ContractiveParallelismOperatorTaskShardBinding> const
            &binding_set) {
  return ContractiveParallelismOperatorTaskGroup{binding_set};
}

static std::optional<ContractiveParallelismOperatorShardSignatureInstance>
    try_get_shard_signature_instance_for_binding_set(
        std::set<ContractiveParallelismOperatorTaskShardBinding> const
            &binding_set) {

  std::set<ParallelismOperatorTaskShardBinding> individual = flatmap(
      binding_set, task_shard_binding_set_for_contractive_shard_binding);

  return ContractiveParallelismOperatorShardSignatureInstance::
      try_from_binding_set(
          transform(individual,
                    [&](ParallelismOperatorTaskShardBinding const &b)
                        -> ParallelismOperatorShardBinding {
                      return ParallelismOperatorShardBinding{
                          /*input_coord=*/b.input_coord,
                          /*output_coord=*/b.output_coord,
                      };
                    }));
}

std::optional<ContractiveParallelismOperatorTaskGroup>
    ContractiveParallelismOperatorTaskGroup::try_from_binding_set(
        std::set<ContractiveParallelismOperatorTaskShardBinding> const
            &binding_set) {
  std::optional<ContractiveParallelismOperatorShardSignatureInstance>
      shard_signature_instance =
          try_get_shard_signature_instance_for_binding_set(binding_set);

  if (!shard_signature_instance.has_value()) {
    return std::nullopt;
  }

  std::set<TaskSpaceCoordinate> task_coords =
      transform(binding_set,
                [&](ContractiveParallelismOperatorTaskShardBinding const &b)
                    -> TaskSpaceCoordinate { return b.task_coord; });

  if (!task_space_coord_set_is_orthotopic(task_coords)) {
    return std::nullopt;
  }

  return ContractiveParallelismOperatorTaskGroup::from_binding_set(binding_set);
}

bool ContractiveParallelismOperatorTaskGroup::operator==(
    ContractiveParallelismOperatorTaskGroup const &other) const {
  return this->tie() == other.tie();
}

bool ContractiveParallelismOperatorTaskGroup::operator!=(
    ContractiveParallelismOperatorTaskGroup const &other) const {
  return this->tie() != other.tie();
}

bool ContractiveParallelismOperatorTaskGroup::operator<(
    ContractiveParallelismOperatorTaskGroup const &other) const {
  return this->tie() < other.tie();
}

bool ContractiveParallelismOperatorTaskGroup::operator>(
    ContractiveParallelismOperatorTaskGroup const &other) const {
  return this->tie() > other.tie();
}

bool ContractiveParallelismOperatorTaskGroup::operator<=(
    ContractiveParallelismOperatorTaskGroup const &other) const {
  return this->tie() <= other.tie();
}

bool ContractiveParallelismOperatorTaskGroup::operator>=(
    ContractiveParallelismOperatorTaskGroup const &other) const {
  return this->tie() >= other.tie();
}

std::set<ContractiveParallelismOperatorTaskShardBinding> const &
    ContractiveParallelismOperatorTaskGroup::get_binding_set() const {
  return this->bindings;
}

ContractiveParallelismOperatorShardSignatureInstance
    ContractiveParallelismOperatorTaskGroup::get_shard_signature_instance()
        const {
  std::set<ParallelismOperatorTaskShardBinding> individual = flatmap(
      this->bindings, task_shard_binding_set_for_contractive_shard_binding);

  return ContractiveParallelismOperatorShardSignatureInstance::from_binding_set(
      transform(individual,
                [&](ParallelismOperatorTaskShardBinding const &b)
                    -> ParallelismOperatorShardBinding {
                  return ParallelismOperatorShardBinding{
                      /*input_coord=*/b.input_coord,
                      /*output_coord=*/b.output_coord,
                  };
                }));
}

ParallelTensorDimDegrees
    ContractiveParallelismOperatorTaskGroup::input_dim_degrees() const {
  return this->get_shard_signature_instance().input_dim_degrees();
}

ParallelTensorDimDegrees
    ContractiveParallelismOperatorTaskGroup::output_dim_degrees() const {
  return this->get_shard_signature_instance().output_dim_degrees();
}

ContractiveParallelismOperatorTaskGroup::
    ContractiveParallelismOperatorTaskGroup(
        std::set<ContractiveParallelismOperatorTaskShardBinding> const
            &binding_set)
    : bindings(binding_set) {
  this->get_shard_signature_instance();

  std::set<TaskSpaceCoordinate> task_coords =
      transform(binding_set,
                [&](ContractiveParallelismOperatorTaskShardBinding const &b)
                    -> TaskSpaceCoordinate { return b.task_coord; });

  ASSERT(task_space_coord_set_is_orthotopic(task_coords));
}

std::tuple<std::set<ContractiveParallelismOperatorTaskShardBinding> const &>
    ContractiveParallelismOperatorTaskGroup::tie() const {
  return std::tie(this->bindings);
}

OperatorTaskSpace task_space_for_contractive_parallelism_operator_task_group(
    ContractiveParallelismOperatorTaskGroup const &g) {
  std::set<TaskSpaceCoordinate> task_space_coords =
      transform(g.get_binding_set(),
                [&](ContractiveParallelismOperatorTaskShardBinding const &b)
                    -> TaskSpaceCoordinate { return b.task_coord; });

  return assert_unwrap(
      strict_operator_task_space_for_coord_set(task_space_coords));
}

OperatorSpaceToParallelTensorSpaceMapping
    contractive_parallelism_operator_task_group_get_operator_to_ptensor_mapping(
        ContractiveParallelismOperatorTaskGroup const &g,
        TensorSlotName slot_name) {
  switch (slot_name) {
    case TensorSlotName::INPUT:
      return contractive_parallelism_operator_task_group_get_operator_to_input_ptensor_mapping(
          g);
    case TensorSlotName::OUTPUT:
      return contractive_parallelism_operator_task_group_get_operator_to_output_ptensor_mapping(
          g);
    default:
      PANIC(fmt::format("Invalid slot name {}", slot_name));
  }
}

OperatorSpaceToParallelTensorSpaceMapping
    contractive_parallelism_operator_task_group_get_operator_to_input_ptensor_mapping(
        ContractiveParallelismOperatorTaskGroup const &g) {
  return OperatorSpaceToParallelTensorSpaceMapping{
      DimDomainHemiuniqueMapping<operator_task_space_dim_idx_t,
                                 parallel_tensor_dim_idx_t>{
          /*coord_mapping=*/
          HemiuniqueBinaryRelation<DimCoord<operator_task_space_dim_idx_t>,
                                   DimCoord<parallel_tensor_dim_idx_t>>{
              one_to_many_from_l_to_r_mapping(generate_map2(
                  g.get_binding_set(),
                  [&](ContractiveParallelismOperatorTaskShardBinding const &b)
                      -> DimCoord<operator_task_space_dim_idx_t> {
                    return dim_coord_from_task_space_coordinate(b.task_coord);
                  },
                  [&](ContractiveParallelismOperatorTaskShardBinding const &b)
                      -> std::set<DimCoord<parallel_tensor_dim_idx_t>> {
                    return set_of(
                        transform(b.input_coords,
                                  dim_coord_from_parallel_tensor_space_coord));
                  })),
          },
          /*l_domain=*/
          lift_minimal_dim_domain(minimal_dim_domain_from_operator_task_space(
              task_space_for_contractive_parallelism_operator_task_group(g))),
          /*r_domain=*/
          dim_domain_from_parallel_tensor_dim_degrees(g.input_dim_degrees()),
      },
  };
}

OperatorSpaceToParallelTensorSpaceMapping
    contractive_parallelism_operator_task_group_get_operator_to_output_ptensor_mapping(
        ContractiveParallelismOperatorTaskGroup const &g) {
  return OperatorSpaceToParallelTensorSpaceMapping{
      DimDomainHemiuniqueMapping<operator_task_space_dim_idx_t,
                                 parallel_tensor_dim_idx_t>{
          /*coord_mapping=*/
          HemiuniqueBinaryRelation<DimCoord<operator_task_space_dim_idx_t>,
                                   DimCoord<parallel_tensor_dim_idx_t>>{
              bidict_from_map(generate_map2(
                  g.get_binding_set(),
                  [&](ContractiveParallelismOperatorTaskShardBinding const &b)
                      -> DimCoord<operator_task_space_dim_idx_t> {
                    return dim_coord_from_task_space_coordinate(b.task_coord);
                  },
                  [&](ContractiveParallelismOperatorTaskShardBinding const &b)
                      -> DimCoord<parallel_tensor_dim_idx_t> {
                    return dim_coord_from_parallel_tensor_space_coord(
                        b.output_coord);
                  })),
          },
          /*l_domain=*/
          lift_minimal_dim_domain(minimal_dim_domain_from_operator_task_space(
              task_space_for_contractive_parallelism_operator_task_group(g))),
          /*r_domain=*/
          dim_domain_from_parallel_tensor_dim_degrees(g.output_dim_degrees()),
      },
  };
}

nlohmann::json format_as(ContractiveParallelismOperatorTaskGroup const &g) {
  nlohmann::json j = g;
  return j;
}

std::ostream &operator<<(std::ostream &s,
                         ContractiveParallelismOperatorTaskGroup const &g) {
  return (s << fmt::to_string(g));
}

} // namespace FlexFlow

namespace std {

size_t hash<::FlexFlow::ContractiveParallelismOperatorTaskGroup>::operator()(
    ::FlexFlow::ContractiveParallelismOperatorTaskGroup const &g) const {
  return get_std_hash(g.tie());
}

} // namespace std

namespace nlohmann {

::FlexFlow::ContractiveParallelismOperatorTaskGroup
    adl_serializer<::FlexFlow::ContractiveParallelismOperatorTaskGroup>::
        from_json(json const &j) {
  return ::FlexFlow::ContractiveParallelismOperatorTaskGroup::from_binding_set(
      j.at("bindings")
          .template get<std::set<
              ::FlexFlow::ContractiveParallelismOperatorTaskShardBinding>>());
}

void adl_serializer<::FlexFlow::ContractiveParallelismOperatorTaskGroup>::
    to_json(json &j,
            ::FlexFlow::ContractiveParallelismOperatorTaskGroup const &t) {
  j["__type"] = "ContractiveParallelismOperatorTaskGroup";
  j["bindings"] = t.get_binding_set();
}

} // namespace nlohmann
