#include "pcg/mapped_parallel_computation_graph/standard_operator_mapped_task_group.h"
#include "op-attrs/generic_operator_shard_binding.h"
#include "op-attrs/parallel_tensor_space_coordinate.h"
#include "pcg/mapped_parallel_computation_graph/generic_operator_mapped_shard_binding.dtg.h"
#include "utils/bidict/algorithms/unstructured_relation_from_bidict.h"
#include "utils/binary_relation/binary_relation_is_biunique.h"
#include "utils/containers/keys.h"
#include "utils/containers/require_all_same.h"
#include "utils/containers/restrict_keys_strict.h"
#include "utils/containers/set_minus.h"
#include "utils/containers/transform_pairs.h"
#include "utils/containers/vector_of.h"
#include "utils/hash-utils.h"
#include "utils/hash/tuple.h"

namespace FlexFlow {

StandardOperatorMappedTaskGroup::StandardOperatorMappedTaskGroup(
    bidict<MachineSpaceCoordinate, GenericOperatorShardBinding> const
        &shard_bindings)
    : shard_bindings(shard_bindings) {
  std::vector<std::set<TensorSlotName>> binding_slot_sets = transform(
      vector_of(shard_bindings.right_values()),
      [&](GenericOperatorShardBinding const &s) -> std::set<TensorSlotName> {
        return keys(s.tensor_coords);
      });

  std::set<TensorSlotName> slot_names =
      require_all_same(binding_slot_sets).value();

  auto project_out_key =
      [&](GenericOperatorMappedShardBinding const &b,
          TensorSlotName key) -> std::pair<ParallelTensorSpaceCoordinate,
                                           GenericOperatorMappedShardBinding> {
    std::set<TensorSlotName> remaining_keys =
        set_minus(keys(b.tensor_coords), std::set{key});

    return std::pair{
        b.tensor_coords.at(key),
        GenericOperatorMappedShardBinding{
            /*tensor_coords=*/restrict_keys_strict(b.tensor_coords,
                                                   remaining_keys),
            /*machine_coord=*/b.machine_coord,
        },
    };
  };

  std::set<GenericOperatorMappedShardBinding> mapped_bindings =
      transform_pairs(unstructured_relation_from_bidict(shard_bindings),
                      [&](MachineSpaceCoordinate const &mc,
                          GenericOperatorShardBinding const &b)
                          -> GenericOperatorMappedShardBinding {
                        return GenericOperatorMappedShardBinding{
                            /*tensor_coords=*/b.tensor_coords,
                            /*machine_coord=*/mc,
                        };
                      });

  auto is_1_unique = [&](TensorSlotName slot_name) -> bool {
    std::set<std::pair<ParallelTensorSpaceCoordinate,
                       GenericOperatorMappedShardBinding>>
        s = transform(mapped_bindings,
                      [&](GenericOperatorMappedShardBinding const &b)
                          -> std::pair<ParallelTensorSpaceCoordinate,
                                       GenericOperatorMappedShardBinding> {
                        return project_out_key(b, slot_name);
                      });

    BinaryRelation<ParallelTensorSpaceCoordinate,
                   GenericOperatorMappedShardBinding>
        r = BinaryRelation{s};

    return binary_relation_is_biunique(r);
  };

  for (TensorSlotName const &slot_name : slot_names) {
    ASSERT(is_1_unique(slot_name));

    std::vector<GenericOperatorShardBinding> signatures_for_key =
        vector_of(shard_bindings.right_values());

    std::vector<ParallelTensorSpaceCoordinate> coords_for_key = transform(
        signatures_for_key, [&](GenericOperatorShardBinding const &signature) {
          return generic_operator_shard_binding_ptensor_space_coord_for_slot_name(
              signature, slot_name);
        });

    std::vector<num_ptensor_parallel_dims_t> coord_dims_for_key =
        transform(coords_for_key, [](ParallelTensorSpaceCoordinate const &c) {
          return ptensor_coord_num_dims(c);
        });

    require_all_same(coord_dims_for_key);
  }
}

bool StandardOperatorMappedTaskGroup::operator==(
    StandardOperatorMappedTaskGroup const &other) const {
  return this->tie() == other.tie();
}

bool StandardOperatorMappedTaskGroup::operator!=(
    StandardOperatorMappedTaskGroup const &other) const {
  return this->tie() != other.tie();
}

bool StandardOperatorMappedTaskGroup::operator<(
    StandardOperatorMappedTaskGroup const &other) const {
  return this->tie() < other.tie();
}

bool StandardOperatorMappedTaskGroup::operator>(
    StandardOperatorMappedTaskGroup const &other) const {
  return this->tie() > other.tie();
}

bool StandardOperatorMappedTaskGroup::operator<=(
    StandardOperatorMappedTaskGroup const &other) const {
  return this->tie() <= other.tie();
}

bool StandardOperatorMappedTaskGroup::operator>=(
    StandardOperatorMappedTaskGroup const &other) const {
  return this->tie() >= other.tie();
}

std::tuple<bidict<MachineSpaceCoordinate, GenericOperatorShardBinding> const &>
    StandardOperatorMappedTaskGroup::tie() const {

  return std::tie(this->shard_bindings);
}

bidict<MachineSpaceCoordinate, GenericOperatorShardBinding> const &
    StandardOperatorMappedTaskGroup::get_shard_bindings() const {
  return this->shard_bindings;
}

nlohmann::json format_as(::FlexFlow::StandardOperatorMappedTaskGroup const &m) {
  return m;
}

std::ostream &operator<<(std::ostream &s,
                         ::FlexFlow::StandardOperatorMappedTaskGroup const &x) {
  return (s << fmt::to_string(x));
}

} // namespace FlexFlow

namespace std {

size_t hash<::FlexFlow::StandardOperatorMappedTaskGroup>::operator()(
    ::FlexFlow::StandardOperatorMappedTaskGroup const &x) const {
  return ::FlexFlow::get_std_hash(x.tie());
}

} // namespace std

namespace nlohmann {

::FlexFlow::StandardOperatorMappedTaskGroup
    adl_serializer<::FlexFlow::StandardOperatorMappedTaskGroup>::from_json(
        json const &j) {
  return ::FlexFlow::StandardOperatorMappedTaskGroup{j.template get<
      ::FlexFlow::bidict<::FlexFlow::MachineSpaceCoordinate,
                         ::FlexFlow::GenericOperatorShardBinding>>()};
}

void adl_serializer<::FlexFlow::StandardOperatorMappedTaskGroup>::to_json(
    json &j, ::FlexFlow::StandardOperatorMappedTaskGroup const &t) {
  j = t.get_shard_bindings();
}

} // namespace nlohmann
