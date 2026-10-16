#include "op-attrs/expansive_parallelism_operator_task_group.h"
#include "op-attrs/expansive_parallelism_operator_task_shard_binding.h"
#include "op-attrs/operator_task_space.h"
#include "op-attrs/parallel_tensor_dim_degrees.h"
#include "op-attrs/parallel_tensor_space_coordinate.h"
#include "op-attrs/task_space_coordinate.h"
#include "utils/bidict/algorithms/bidict_from_map.h"
#include "utils/bidict/algorithms/merge_disjoint_bidicts.h"
#include "utils/containers/contains_duplicates.h"
#include "utils/containers/flatmap.h"
#include "utils/containers/generate_map2.h"
#include "utils/containers/require_no_duplicates.h"
#include "utils/containers/set_of.h"
#include "utils/containers/transform.h"
#include "utils/containers/transform_pairs.h"
#include "utils/one_to_many/one_to_many_from_l_to_r_mapping.h"
#include "utils/orthotope/minimal_dim_domain.h"

namespace FlexFlow {

ExpansiveParallelismOperatorTaskGroup
    ExpansiveParallelismOperatorTaskGroup::from_binding_set(
        std::set<ExpansiveParallelismOperatorTaskShardBinding> const
            &binding_set) {
  return ExpansiveParallelismOperatorTaskGroup{binding_set};
}

std::optional<ExpansiveParallelismOperatorTaskGroup>
    ExpansiveParallelismOperatorTaskGroup::try_from_binding_set(
        std::set<ExpansiveParallelismOperatorTaskShardBinding> const
            &binding_set) {

  std::set<ParallelismOperatorTaskShardBinding> individual =
      flatmap(binding_set, task_shard_binding_set_for_expansive_shard_binding);

  std::optional<ExpansiveParallelismOperatorShardSignatureInstance>
      shard_signature_instance =
          ExpansiveParallelismOperatorShardSignatureInstance::
              try_from_binding_set(
                  transform(individual,
                            [&](ParallelismOperatorTaskShardBinding const &b)
                                -> ParallelismOperatorShardBinding {
                              return ParallelismOperatorShardBinding{
                                  /*input_coord=*/b.input_coord,
                                  /*output_coord=*/b.output_coord,
                              };
                            }));

  if (!shard_signature_instance.has_value()) {
    return std::nullopt;
  }

  std::vector<TaskSpaceCoordinate> all_task_coords = flatmap(
      vector_of(binding_set),
      [&](ExpansiveParallelismOperatorTaskShardBinding const &b)
          -> std::vector<TaskSpaceCoordinate> { return b.task_coords; });

  if (contains_duplicates(all_task_coords)) {
    return std::nullopt;
  }

  std::set<TaskSpaceCoordinate> all_task_coords_set =
      require_no_duplicates(all_task_coords);

  if (!task_space_coord_set_is_orthotopic(all_task_coords_set)) {
    return std::nullopt;
  }

  return ExpansiveParallelismOperatorTaskGroup::from_binding_set(binding_set);
}

bool ExpansiveParallelismOperatorTaskGroup::operator==(
    ExpansiveParallelismOperatorTaskGroup const &other) const {
  return this->tie() == other.tie();
}

bool ExpansiveParallelismOperatorTaskGroup::operator!=(
    ExpansiveParallelismOperatorTaskGroup const &other) const {
  return this->tie() != other.tie();
}

bool ExpansiveParallelismOperatorTaskGroup::operator<(
    ExpansiveParallelismOperatorTaskGroup const &other) const {
  return this->tie() < other.tie();
}

bool ExpansiveParallelismOperatorTaskGroup::operator>(
    ExpansiveParallelismOperatorTaskGroup const &other) const {
  return this->tie() > other.tie();
}

bool ExpansiveParallelismOperatorTaskGroup::operator<=(
    ExpansiveParallelismOperatorTaskGroup const &other) const {
  return this->tie() <= other.tie();
}

bool ExpansiveParallelismOperatorTaskGroup::operator>=(
    ExpansiveParallelismOperatorTaskGroup const &other) const {
  return this->tie() >= other.tie();
}

std::set<ExpansiveParallelismOperatorTaskShardBinding> const &
    ExpansiveParallelismOperatorTaskGroup::get_binding_set() const {
  return this->bindings;
}

ExpansiveParallelismOperatorShardSignatureInstance
    ExpansiveParallelismOperatorTaskGroup::get_shard_signature_instance()
        const {
  return this->check_can_form_shard_signature_instance();
}

ExpansiveParallelismOperatorShardSignatureInstance
    ExpansiveParallelismOperatorTaskGroup::
        check_can_form_shard_signature_instance() const {
  std::set<ParallelismOperatorTaskShardBinding> individual = flatmap(
      this->bindings, task_shard_binding_set_for_expansive_shard_binding);

  return ExpansiveParallelismOperatorShardSignatureInstance::from_binding_set(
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
    ExpansiveParallelismOperatorTaskGroup::input_dim_degrees() const {
  return this->get_shard_signature_instance().input_dim_degrees();
}

ParallelTensorDimDegrees
    ExpansiveParallelismOperatorTaskGroup::output_dim_degrees() const {
  return this->get_shard_signature_instance().output_dim_degrees();
}

ExpansiveParallelismOperatorTaskGroup::ExpansiveParallelismOperatorTaskGroup(
    std::set<ExpansiveParallelismOperatorTaskShardBinding> const &bindings)
    : bindings(bindings) {
  this->check_can_form_shard_signature_instance();

  std::vector<TaskSpaceCoordinate> all_task_coords = flatmap(
      vector_of(bindings),
      [&](ExpansiveParallelismOperatorTaskShardBinding const &b)
          -> std::vector<TaskSpaceCoordinate> { return b.task_coords; });

  std::set<TaskSpaceCoordinate> all_task_coords_set =
      require_no_duplicates(all_task_coords);

  ASSERT(task_space_coord_set_is_orthotopic(all_task_coords_set));
}

std::tuple<std::set<ExpansiveParallelismOperatorTaskShardBinding> const &>
    ExpansiveParallelismOperatorTaskGroup::tie() const {
  return std::tie(this->bindings);
}

OperatorTaskSpace task_space_for_expansive_parallelism_operator_task_group(
    ExpansiveParallelismOperatorTaskGroup const &g) {
  std::set<TaskSpaceCoordinate> task_space_coords =
      flatmap(g.get_binding_set(),
              [&](ExpansiveParallelismOperatorTaskShardBinding const &b)
                  -> std::set<TaskSpaceCoordinate> {
                return require_no_duplicates(b.task_coords);
              });

  return assert_unwrap(
      strict_operator_task_space_for_coord_set(task_space_coords));
}

OperatorSpaceToParallelTensorSpaceMapping
    expansive_parallelism_operator_task_group_get_operator_to_ptensor_mapping(
        ExpansiveParallelismOperatorTaskGroup const &g,
        TensorSlotName slot_name) {
  switch (slot_name) {
    case TensorSlotName::INPUT:
      return expansive_parallelism_operator_task_group_get_operator_to_input_ptensor_mapping(
          g);
    case TensorSlotName::OUTPUT:
      return expansive_parallelism_operator_task_group_get_operator_to_output_ptensor_mapping(
          g);
    default:
      PANIC(fmt::format("Invalid slot name {}", slot_name));
  }
}

OperatorSpaceToParallelTensorSpaceMapping
    expansive_parallelism_operator_task_group_get_operator_to_input_ptensor_mapping(
        ExpansiveParallelismOperatorTaskGroup const &g) {
  return OperatorSpaceToParallelTensorSpaceMapping{
      DimDomainHemiuniqueMapping<operator_task_space_dim_idx_t,
                                 parallel_tensor_dim_idx_t>{
          /*coord_mapping=*/
          HemiuniqueBinaryRelation<DimCoord<operator_task_space_dim_idx_t>,
                                   DimCoord<parallel_tensor_dim_idx_t>>{
              invert_one_to_many(one_to_many_from_l_to_r_mapping(generate_map2(
                  g.get_binding_set(),
                  [&](ExpansiveParallelismOperatorTaskShardBinding const &b)
                      -> DimCoord<parallel_tensor_dim_idx_t> {
                    return dim_coord_from_parallel_tensor_space_coord(
                        b.input_coord);
                  },
                  [&](ExpansiveParallelismOperatorTaskShardBinding const &b)
                      -> std::set<DimCoord<operator_task_space_dim_idx_t>> {
                    return transform(require_no_duplicates(b.task_coords),
                                     dim_coord_from_task_space_coordinate);
                  }))),
          },
          /*l_domain=*/
          lift_minimal_dim_domain(minimal_dim_domain_from_operator_task_space(
              task_space_for_expansive_parallelism_operator_task_group(g))),
          /*r_domain=*/
          dim_domain_from_parallel_tensor_dim_degrees(g.input_dim_degrees()),
      },
  };
}

OperatorSpaceToParallelTensorSpaceMapping
    expansive_parallelism_operator_task_group_get_operator_to_output_ptensor_mapping(
        ExpansiveParallelismOperatorTaskGroup const &g) {
  return OperatorSpaceToParallelTensorSpaceMapping{
      DimDomainHemiuniqueMapping<operator_task_space_dim_idx_t,
                                 parallel_tensor_dim_idx_t>{
          /*coord_mapping=*/
          HemiuniqueBinaryRelation<DimCoord<operator_task_space_dim_idx_t>,
                                   DimCoord<parallel_tensor_dim_idx_t>>{
              merge_disjoint_bidicts(transform(
                  g.get_binding_set(),
                  [&](ExpansiveParallelismOperatorTaskShardBinding const &b)
                      -> bidict<DimCoord<operator_task_space_dim_idx_t>,
                                DimCoord<parallel_tensor_dim_idx_t>> {
                    return bidict_from_keys_and_values(
                        transform(b.task_coords,
                                  dim_coord_from_task_space_coordinate),
                        transform(b.output_coords,
                                  dim_coord_from_parallel_tensor_space_coord));
                  })),
          },
          /*l_domain=*/
          lift_minimal_dim_domain(minimal_dim_domain_from_operator_task_space(
              task_space_for_expansive_parallelism_operator_task_group(g))),
          /*r_domain=*/
          dim_domain_from_parallel_tensor_dim_degrees(g.output_dim_degrees()),
      },
  };
}

nlohmann::json format_as(ExpansiveParallelismOperatorTaskGroup const &g) {
  nlohmann::json j = g;
  return j;
}

std::ostream &operator<<(std::ostream &s,
                         ExpansiveParallelismOperatorTaskGroup const &g) {
  return (s << fmt::to_string(g));
}

} // namespace FlexFlow

namespace std {

size_t hash<::FlexFlow::ExpansiveParallelismOperatorTaskGroup>::operator()(
    ::FlexFlow::ExpansiveParallelismOperatorTaskGroup const &g) const {
  return get_std_hash(g.tie());
}

} // namespace std

namespace nlohmann {

::FlexFlow::ExpansiveParallelismOperatorTaskGroup
    adl_serializer<::FlexFlow::ExpansiveParallelismOperatorTaskGroup>::
        from_json(json const &j) {
  return ::FlexFlow::ExpansiveParallelismOperatorTaskGroup::from_binding_set(
      j.at("bindings")
          .template get<std::set<
              ::FlexFlow::ExpansiveParallelismOperatorTaskShardBinding>>());
}

void adl_serializer<::FlexFlow::ExpansiveParallelismOperatorTaskGroup>::to_json(
    json &j, ::FlexFlow::ExpansiveParallelismOperatorTaskGroup const &t) {
  j["__type"] = "ExpansiveParallelismOperatorTaskGroup";
  j["bindings"] = t.get_binding_set();
}

} // namespace nlohmann
