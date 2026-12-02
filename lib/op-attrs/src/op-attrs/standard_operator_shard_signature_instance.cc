#include "op-attrs/standard_operator_shard_signature_instance.h"
#include "op-attrs/parallel_tensor_dim_degrees.h"
#include "op-attrs/parallel_tensor_space_coordinate.h"
#include "op-attrs/standard_operator_task_group.h"
#include "utils/bidict/algorithms/bidict_from_unstructured_relation.h"
#include "utils/binary_relation/binary_relation_is_biunique.h"
#include "utils/containers/get_one_of.h"
#include "utils/containers/require_all_same1.h"
#include "utils/containers/require_two_keys.h"
#include "utils/containers/transform.h"
#include "utils/containers/vector_of.h"
#include "utils/hash/set.h"
#include "utils/hash/tuple.h"
#include "utils/optional.h"

namespace FlexFlow {

StandardOperatorShardSignatureInstance
    StandardOperatorShardSignatureInstance::from_binding_set(
        std::set<GenericOperatorShardBinding> const &shard_bindings) {
  return StandardOperatorShardSignatureInstance{shard_bindings};
}

std::optional<StandardOperatorShardSignatureInstance>
    StandardOperatorShardSignatureInstance::try_from_binding_set(
        std::set<GenericOperatorShardBinding> const &shard_bindings) {
  std::set<TensorSlotName> slot_names = [&]() -> std::set<TensorSlotName> {
    std::vector<std::set<TensorSlotName>> binding_slot_sets = transform(
        vector_of(shard_bindings),
        [&](GenericOperatorShardBinding const &s) -> std::set<TensorSlotName> {
          return keys(s.tensor_coords);
        });

    return require_all_same1(binding_slot_sets);
  }();

  auto coords_for_slot = [&](TensorSlotName const &slot_name)
      -> std::set<ParallelTensorSpaceCoordinate> {
    return transform(shard_bindings,
                     [&](GenericOperatorShardBinding const &b)
                         -> ParallelTensorSpaceCoordinate {
                       return b.tensor_coords.at(slot_name);
                     });
  };

  for (TensorSlotName const &slot_name : slot_names) {
    if (!parallel_tensor_coord_set_is_orthotopic(coords_for_slot(slot_name))) {
      return std::nullopt;
    }
  }

  auto coord_relation_for_slots = [&](TensorSlotName slot_name1,
                                      TensorSlotName slot_name2)
      -> BinaryRelation<ParallelTensorSpaceCoordinate,
                        ParallelTensorSpaceCoordinate> {
    return BinaryRelation<ParallelTensorSpaceCoordinate,
                          ParallelTensorSpaceCoordinate>{
        transform(shard_bindings,
                  [&](GenericOperatorShardBinding const &b)
                      -> std::pair<ParallelTensorSpaceCoordinate,
                                   ParallelTensorSpaceCoordinate> {
                    return std::pair{
                        b.tensor_coords.at(slot_name1),
                        b.tensor_coords.at(slot_name2),
                    };
                  }),
    };
  };

  TensorSlotName chosen = get_one_of(slot_names);

  for (TensorSlotName const &slot_name : slot_names) {
    BinaryRelation<ParallelTensorSpaceCoordinate, ParallelTensorSpaceCoordinate>
        coord_rel = coord_relation_for_slots(chosen, slot_name);
    if (!binary_relation_is_biunique(coord_rel)) {
      return std::nullopt;
    }
  }

  return StandardOperatorShardSignatureInstance::from_binding_set(
      shard_bindings);
}

StandardOperatorShardSignatureInstance::StandardOperatorShardSignatureInstance(
    std::set<GenericOperatorShardBinding> const &shard_bindings)
    : bindings(shard_bindings) {

  std::set<TensorSlotName> slot_names = [&]() -> std::set<TensorSlotName> {
    std::vector<std::set<TensorSlotName>> binding_slot_sets = transform(
        vector_of(this->bindings),
        [&](GenericOperatorShardBinding const &s) -> std::set<TensorSlotName> {
          return keys(s.tensor_coords);
        });

    return require_all_same1(binding_slot_sets);
  }();

  auto coords_for_slot = [&](TensorSlotName const &slot_name)
      -> std::set<ParallelTensorSpaceCoordinate> {
    return transform(this->bindings,
                     [&](GenericOperatorShardBinding const &b)
                         -> ParallelTensorSpaceCoordinate {
                       return b.tensor_coords.at(slot_name);
                     });
  };

  for (TensorSlotName const &slot_name : slot_names) {
    ASSERT(parallel_tensor_coord_set_is_orthotopic(coords_for_slot(slot_name)));
  }

  auto coord_relation_for_slots = [&](TensorSlotName slot_name1,
                                      TensorSlotName slot_name2)
      -> BinaryRelation<ParallelTensorSpaceCoordinate,
                        ParallelTensorSpaceCoordinate> {
    return BinaryRelation<ParallelTensorSpaceCoordinate,
                          ParallelTensorSpaceCoordinate>{
        transform(shard_bindings,
                  [&](GenericOperatorShardBinding const &b)
                      -> std::pair<ParallelTensorSpaceCoordinate,
                                   ParallelTensorSpaceCoordinate> {
                    return std::pair{
                        b.tensor_coords.at(slot_name1),
                        b.tensor_coords.at(slot_name2),
                    };
                  }),
    };
  };

  TensorSlotName chosen = get_one_of(slot_names);

  for (TensorSlotName const &slot_name : slot_names) {
    BinaryRelation<ParallelTensorSpaceCoordinate, ParallelTensorSpaceCoordinate>
        coord_rel = coord_relation_for_slots(chosen, slot_name);
    ASSERT(binary_relation_is_biunique(coord_rel));
  }
}

bool StandardOperatorShardSignatureInstance::operator==(
    StandardOperatorShardSignatureInstance const &other) const {
  return this->tie() == other.tie();
}

bool StandardOperatorShardSignatureInstance::operator!=(
    StandardOperatorShardSignatureInstance const &other) const {
  return this->tie() != other.tie();
}

bool StandardOperatorShardSignatureInstance::operator<(
    StandardOperatorShardSignatureInstance const &other) const {
  return this->tie() < other.tie();
}

bool StandardOperatorShardSignatureInstance::operator>(
    StandardOperatorShardSignatureInstance const &other) const {
  return this->tie() > other.tie();
}

bool StandardOperatorShardSignatureInstance::operator<=(
    StandardOperatorShardSignatureInstance const &other) const {
  return this->tie() <= other.tie();
}

bool StandardOperatorShardSignatureInstance::operator>=(
    StandardOperatorShardSignatureInstance const &other) const {
  return this->tie() >= other.tie();
}

std::set<GenericOperatorShardBinding> const &
    StandardOperatorShardSignatureInstance::get_shard_bindings() const {
  return this->bindings;
}

std::tuple<std::set<GenericOperatorShardBinding> const &>
    StandardOperatorShardSignatureInstance::tie() const {
  return std::tie(this->bindings);
}

std::set<TensorSlotName>
    standard_operator_shard_signature_instance_get_slot_name_set(
        StandardOperatorShardSignatureInstance const
            &standard_operator_shard_signature_instance) {
  return require_all_same1(transform(
      standard_operator_shard_signature_instance.get_shard_bindings(),
      [&](GenericOperatorShardBinding const &b) -> std::set<TensorSlotName> {
        return keys(b.tensor_coords);
      }));
}

ParallelTensorDimDegrees
    parallel_tensor_space_for_standard_operator_shard_signature_instance_and_slot(
        StandardOperatorShardSignatureInstance const
            &standard_operator_shard_signature_instance,
        TensorSlotName slot_name) {
  std::set<ParallelTensorSpaceCoordinate> task_space_coords =
      transform(standard_operator_shard_signature_instance.get_shard_bindings(),
                [&](GenericOperatorShardBinding const &b)
                    -> ParallelTensorSpaceCoordinate {
                  return b.tensor_coords.at(slot_name);
                });

  return assert_unwrap(
      strict_parallel_tensor_dim_degrees_for_coord_set(task_space_coords));
}

nlohmann::json format_as(StandardOperatorShardSignatureInstance const &inst) {
  nlohmann::json j = inst;
  return j;
}

std::ostream &operator<<(std::ostream &s,
                         StandardOperatorShardSignatureInstance const &inst) {
  return (s << fmt::to_string(inst));
}

} // namespace FlexFlow

namespace std {

size_t hash<::FlexFlow::StandardOperatorShardSignatureInstance>::operator()(
    ::FlexFlow::StandardOperatorShardSignatureInstance const &inst) const {
  return get_std_hash(inst.tie());
};

} // namespace std

namespace nlohmann {

::FlexFlow::StandardOperatorShardSignatureInstance
    adl_serializer<::FlexFlow::StandardOperatorShardSignatureInstance>::
        from_json(json const &j) {
  return ::FlexFlow::StandardOperatorShardSignatureInstance{
      j.at("bindings")
          .template get<::FlexFlow::StandardOperatorShardSignatureInstance>(),
  };
}

void adl_serializer<::FlexFlow::StandardOperatorShardSignatureInstance>::
    to_json(json &j,
            ::FlexFlow::StandardOperatorShardSignatureInstance const &t) {
  j["bindings"] = t.get_shard_bindings();
}

} // namespace nlohmann
