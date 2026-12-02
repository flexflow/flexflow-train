#include "op-attrs/contractive_parallelism_operator_task_group.h"
#include "op-attrs/contractive_parallelism_operator_task_shard_binding.h"
#include "op-attrs/task_space_coordinate.h"
#include "utils/containers/flatmap.h"
#include "utils/containers/require_no_duplicates.h"
#include "utils/containers/transform.h"
#include "utils/containers/vector_of.h"

namespace FlexFlow {

ContractiveParallelismOperatorTaskGroup
    ContractiveParallelismOperatorTaskGroup::from_binding_set(
        std::set<ContractiveParallelismOperatorTaskShardBinding> const
            &binding_set) {
  return ContractiveParallelismOperatorTaskGroup{binding_set};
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

ParallelismOperatorTaskGroup ContractiveParallelismOperatorTaskGroup::
    as_parallelism_operator_task_group() const {
  return ParallelismOperatorTaskGroup::from_binding_set(flatmap(
      this->bindings, task_shard_binding_set_for_contractive_shard_binding));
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
