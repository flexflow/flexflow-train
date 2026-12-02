#include "op-attrs/expansive_parallelism_operator_task_group.h"
#include "op-attrs/expansive_parallelism_operator_task_shard_binding.h"
#include "op-attrs/task_space_coordinate.h"
#include "utils/containers/flatmap.h"
#include "utils/containers/require_no_duplicates.h"
#include "utils/containers/transform_pairs.h"

namespace FlexFlow {

ExpansiveParallelismOperatorTaskGroup
    ExpansiveParallelismOperatorTaskGroup::from_binding_set(
        std::set<ExpansiveParallelismOperatorTaskShardBinding> const
            &binding_set) {
  return ExpansiveParallelismOperatorTaskGroup{binding_set};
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

ParallelismOperatorTaskGroup
    ExpansiveParallelismOperatorTaskGroup::as_parallelism_operator_task_group()
        const {
  return ParallelismOperatorTaskGroup::from_binding_set(flatmap(
      this->bindings, task_shard_binding_set_for_expansive_shard_binding));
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
