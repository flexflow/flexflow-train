#include "pcg/mapped_parallel_computation_graph/parallelism_operator_mapped_task_group.h"
#include "op-attrs/generic_operator_shard_binding.dtg.h"
#include "op-attrs/parallel_tensor_space_coordinate.h"
#include "op-attrs/parallelism_operator_shard_binding.dtg.h"
#include "op-attrs/parallelism_operator_shard_binding.h"
#include "pcg/mapped_parallel_computation_graph/generic_operator_mapped_shard_binding.dtg.h"
#include "pcg/mapped_parallel_computation_graph/generic_operator_mapped_shard_binding.h"
#include "utils/bidict/algorithms/bidict_transform_values.h"
#include "utils/bidict/algorithms/unstructured_relation_from_bidict.h"
#include "utils/bidict/generate_bidict.h"
#include "utils/binary_relation/binary_relation_invert.h"
#include "utils/binary_relation/binary_relation_transform_left.h"
#include "utils/binary_relation/require_binary_relation_is_biunique.h"
#include "utils/containers/keys.h"
#include "utils/containers/require_all_same.h"
#include "utils/containers/transform_pairs.h"
#include "utils/containers/vector_of.h"
#include "utils/hash-utils.h"
#include "utils/hash/tuple.h"
#include "utils/optional.h"

namespace FlexFlow {

ParallelismOperatorMappedTaskGroup ParallelismOperatorMappedTaskGroup::
    from_shard_signature_instance_and_output_mapping(
        ParallelismOperatorShardSignatureInstance const
            &generic_operator_shard_signature_instance,
        bidict<ParallelTensorSpaceCoordinate, MachineSpaceCoordinate> const
            &output_mapping) {
  return ParallelismOperatorMappedTaskGroup{
      generic_operator_shard_signature_instance, output_mapping};
}

ParallelismOperatorMappedTaskGroup
    ParallelismOperatorMappedTaskGroup::from_output_mapping_to_binding_relation(
        BinaryRelation<MachineSpaceCoordinate,
                       ParallelismOperatorShardBinding> const &bd) {
  ParallelismOperatorShardSignatureInstance
      generic_operator_shard_signature_instance =
          ParallelismOperatorShardSignatureInstance::from_binding_set(
              bd.right_values());

  bidict<ParallelTensorSpaceCoordinate, MachineSpaceCoordinate> output_mapping =
      require_binary_relation_is_biunique(binary_relation_transform_left(
          binary_relation_invert(bd),
          [&](ParallelismOperatorShardBinding const &b)
              -> ParallelTensorSpaceCoordinate { return b.output_coord; }));

  return ParallelismOperatorMappedTaskGroup::
      from_shard_signature_instance_and_output_mapping(
          generic_operator_shard_signature_instance, output_mapping);
}

ParallelismOperatorMappedTaskGroup::ParallelismOperatorMappedTaskGroup(
    ParallelismOperatorShardSignatureInstance const
        &generic_operator_shard_signature_instance,
    bidict<ParallelTensorSpaceCoordinate, MachineSpaceCoordinate> const
        &output_mapping)
    : generic_operator_shard_signature_instance(
          generic_operator_shard_signature_instance),
      output_mapping(output_mapping) {
  ParallelTensorDimDegrees output_degrees_from_mapping =
      assert_unwrap(strict_parallel_tensor_dim_degrees_for_coord_set(
          output_mapping.left_values()));

  ParallelTensorDimDegrees output_degrees_for_shard_signature_instance =
      generic_operator_shard_signature_instance.output_dim_degrees();

  ASSERT(output_degrees_from_mapping ==
         output_degrees_for_shard_signature_instance);
}

bool ParallelismOperatorMappedTaskGroup::operator==(
    ParallelismOperatorMappedTaskGroup const &other) const {
  return this->tie() == other.tie();
}

bool ParallelismOperatorMappedTaskGroup::operator!=(
    ParallelismOperatorMappedTaskGroup const &other) const {
  return this->tie() != other.tie();
}

bool ParallelismOperatorMappedTaskGroup::operator<(
    ParallelismOperatorMappedTaskGroup const &other) const {
  return this->tie() < other.tie();
}

bool ParallelismOperatorMappedTaskGroup::operator>(
    ParallelismOperatorMappedTaskGroup const &other) const {
  return this->tie() > other.tie();
}

bool ParallelismOperatorMappedTaskGroup::operator<=(
    ParallelismOperatorMappedTaskGroup const &other) const {
  return this->tie() <= other.tie();
}

bool ParallelismOperatorMappedTaskGroup::operator>=(
    ParallelismOperatorMappedTaskGroup const &other) const {
  return this->tie() >= other.tie();
}

ParallelismOperatorShardSignatureInstance const &
    ParallelismOperatorMappedTaskGroup::get_shard_signature_instance() const {
  return this->generic_operator_shard_signature_instance;
}

bidict<ParallelTensorSpaceCoordinate, MachineSpaceCoordinate> const &
    ParallelismOperatorMappedTaskGroup::get_output_mapping() const {
  return this->output_mapping;
}

std::tuple<
    ParallelismOperatorShardSignatureInstance const &,
    bidict<ParallelTensorSpaceCoordinate, MachineSpaceCoordinate> const &>
    ParallelismOperatorMappedTaskGroup::tie() const {
  return std::tie(this->generic_operator_shard_signature_instance,
                  this->output_mapping);
}

bidict<MachineSpaceCoordinate, ParallelismOperatorShardBinding>
    ParallelismOperatorMappedTaskGroup::get_shard_bindings() const {
  return generate_bidict(this->generic_operator_shard_signature_instance
                             .get_shard_bindings(),
                         [&](ParallelismOperatorShardBinding const &b)
                             -> MachineSpaceCoordinate {
                           return this->output_mapping.at_l(b.output_coord);
                         })
      .reversed();
}

nlohmann::json
    format_as(::FlexFlow::ParallelismOperatorMappedTaskGroup const &m) {
  return m;
}

std::ostream &
    operator<<(std::ostream &s,
               ::FlexFlow::ParallelismOperatorMappedTaskGroup const &x) {
  return (s << fmt::to_string(x));
}

} // namespace FlexFlow

namespace std {

size_t hash<::FlexFlow::ParallelismOperatorMappedTaskGroup>::operator()(
    ::FlexFlow::ParallelismOperatorMappedTaskGroup const &x) const {
  return ::FlexFlow::get_std_hash(x.tie());
}

} // namespace std

namespace nlohmann {

::FlexFlow::ParallelismOperatorMappedTaskGroup
    adl_serializer<::FlexFlow::ParallelismOperatorMappedTaskGroup>::from_json(
        json const &j) {
  return ::FlexFlow::ParallelismOperatorMappedTaskGroup::
      from_shard_signature_instance_and_output_mapping(
          j.at("generic_operator_shard_signature_instance")
              .template get<
                  ::FlexFlow::ParallelismOperatorShardSignatureInstance>(),
          j.at("output_mapping")
              .template get<
                  ::FlexFlow::bidict<::FlexFlow::ParallelTensorSpaceCoordinate,
                                     ::FlexFlow::MachineSpaceCoordinate>>());
}

void adl_serializer<::FlexFlow::ParallelismOperatorMappedTaskGroup>::to_json(
    json &j, ::FlexFlow::ParallelismOperatorMappedTaskGroup const &t) {
  j["__type"] = "ParallelismOperatorMappedTaskGroup";
  j["generic_operator_shard_signature_instance"] =
      t.get_shard_signature_instance();
  j["output_mapping"] = t.get_output_mapping();
}

} // namespace nlohmann
