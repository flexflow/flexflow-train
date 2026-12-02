#include "op-attrs/generic_operator_shard_signature_instance.h"
#include "op-attrs/parallel_tensor_dim_degrees.h"
#include "op-attrs/parallel_tensor_space_coordinate.h"
#include "op-attrs/parallelism_operator_shard_signature_instance.h"
#include "op-attrs/standard_operator_shard_signature_instance.h"
#include "op-attrs/standard_operator_task_group.h"
#include "utils/bidict/algorithms/bidict_from_unstructured_relation.h"
#include "utils/binary_relation/binary_relation_is_biunique.h"
#include "utils/containers/get_one_of.h"
#include "utils/containers/require_all_same1.h"
#include "utils/containers/require_two_keys.h"
#include "utils/containers/transform.h"
#include "utils/containers/try_transform.h"
#include "utils/containers/vector_of.h"
#include "utils/hash/set.h"
#include "utils/hash/tuple.h"
#include "utils/optional.h"

namespace FlexFlow {

GenericOperatorShardSignatureInstance
    GenericOperatorShardSignatureInstance::from_binding_set(
        std::set<GenericOperatorShardBinding> const &shard_bindings) {
  return GenericOperatorShardSignatureInstance{shard_bindings};
}

GenericOperatorShardSignatureInstance::GenericOperatorShardSignatureInstance(
    std::set<GenericOperatorShardBinding> const &shard_bindings)
    : bindings(shard_bindings) {

  std::optional<StandardOperatorShardSignatureInstance>
      maybe_standard_operator_shard_signature_instance =
          StandardOperatorShardSignatureInstance::try_from_binding_set(
              shard_bindings);

  std::optional<std::set<ParallelismOperatorShardBinding>>
      parallelism_operator_binding_set = try_transform(
          shard_bindings,
          [&](GenericOperatorShardBinding const &b)
              -> std::optional<ParallelismOperatorShardBinding> {
            std::set<TensorSlotName> expected_slots = {TensorSlotName::INPUT,
                                                       TensorSlotName::OUTPUT};
            if (keys(b.tensor_coords) != expected_slots) {
              return std::nullopt;
            }

            auto [input_coord, output_coord] = require_two_keys(
                b.tensor_coords, TensorSlotName::INPUT, TensorSlotName::OUTPUT);

            return ParallelismOperatorShardBinding{
                /*input_coord=*/input_coord,
                /*output_coord=*/output_coord,
            };
          });

  std::optional<ParallelismOperatorShardSignatureInstance>
      maybe_parallelism_operator_shard_signature_instance = and_then(
          parallelism_operator_binding_set,
          [](std::set<ParallelismOperatorShardBinding> const &s)
              -> std::optional<ParallelismOperatorShardSignatureInstance> {
            return ParallelismOperatorShardSignatureInstance::
                try_from_binding_set(s);
          });

  if (maybe_standard_operator_shard_signature_instance.has_value()) {
    ASSERT(!maybe_parallelism_operator_shard_signature_instance.has_value());
  } else if (maybe_parallelism_operator_shard_signature_instance.has_value()) {
    ASSERT(!maybe_standard_operator_shard_signature_instance.has_value());
  } else {
    PANIC();
  }
}

bool GenericOperatorShardSignatureInstance::operator==(
    GenericOperatorShardSignatureInstance const &other) const {
  return this->tie() == other.tie();
}

bool GenericOperatorShardSignatureInstance::operator!=(
    GenericOperatorShardSignatureInstance const &other) const {
  return this->tie() != other.tie();
}

bool GenericOperatorShardSignatureInstance::operator<(
    GenericOperatorShardSignatureInstance const &other) const {
  return this->tie() < other.tie();
}

bool GenericOperatorShardSignatureInstance::operator>(
    GenericOperatorShardSignatureInstance const &other) const {
  return this->tie() > other.tie();
}

bool GenericOperatorShardSignatureInstance::operator<=(
    GenericOperatorShardSignatureInstance const &other) const {
  return this->tie() <= other.tie();
}

bool GenericOperatorShardSignatureInstance::operator>=(
    GenericOperatorShardSignatureInstance const &other) const {
  return this->tie() >= other.tie();
}

std::set<GenericOperatorShardBinding> const &
    GenericOperatorShardSignatureInstance::get_shard_bindings() const {
  return this->bindings;
}

std::tuple<std::set<GenericOperatorShardBinding> const &>
    GenericOperatorShardSignatureInstance::tie() const {
  return std::tie(this->bindings);
}

std::set<TensorSlotName>
    generic_operator_shard_signature_instance_get_slot_name_set(
        GenericOperatorShardSignatureInstance const
            &generic_operator_shard_signature_instance) {
  return require_all_same1(transform(
      generic_operator_shard_signature_instance.get_shard_bindings(),
      [&](GenericOperatorShardBinding const &b) -> std::set<TensorSlotName> {
        return keys(b.tensor_coords);
      }));
}

ParallelTensorDimDegrees
    generic_operator_shard_signature_instance_parallel_tensor_space_for_slot(
        GenericOperatorShardSignatureInstance const
            &generic_operator_shard_signature_instance,
        TensorSlotName slot_name) {
  std::set<ParallelTensorSpaceCoordinate> task_space_coords =
      transform(generic_operator_shard_signature_instance.get_shard_bindings(),
                [&](GenericOperatorShardBinding const &b)
                    -> ParallelTensorSpaceCoordinate {
                  return b.tensor_coords.at(slot_name);
                });

  return assert_unwrap(
      strict_parallel_tensor_dim_degrees_for_coord_set(task_space_coords));
}

nlohmann::json format_as(GenericOperatorShardSignatureInstance const &inst) {
  nlohmann::json j = inst;
  return j;
}

std::ostream &operator<<(std::ostream &s,
                         GenericOperatorShardSignatureInstance const &inst) {
  return (s << fmt::to_string(inst));
}

} // namespace FlexFlow

namespace std {

size_t hash<::FlexFlow::GenericOperatorShardSignatureInstance>::operator()(
    ::FlexFlow::GenericOperatorShardSignatureInstance const &inst) const {
  return get_std_hash(inst.tie());
};

} // namespace std

namespace nlohmann {

::FlexFlow::GenericOperatorShardSignatureInstance
    adl_serializer<::FlexFlow::GenericOperatorShardSignatureInstance>::
        from_json(json const &j) {
  return ::FlexFlow::GenericOperatorShardSignatureInstance{
      j.at("bindings")
          .template get<::FlexFlow::GenericOperatorShardSignatureInstance>(),
  };
}

void adl_serializer<::FlexFlow::GenericOperatorShardSignatureInstance>::to_json(
    json &j, ::FlexFlow::GenericOperatorShardSignatureInstance const &t) {
  j["bindings"] = t.get_shard_bindings();
}

} // namespace nlohmann
