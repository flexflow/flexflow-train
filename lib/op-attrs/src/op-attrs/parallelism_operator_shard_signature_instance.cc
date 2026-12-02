#include "op-attrs/parallelism_operator_shard_signature_instance.h"
#include "op-attrs/parallel_tensor_dim_degrees.h"
#include "op-attrs/parallel_tensor_space_coordinate.h"
#include "op-attrs/parallelism_operator_shard_binding.h"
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
#include "utils/orthotope/dim_coord_relation_is_k_unique_for_exactly_one_dimension.h"

namespace FlexFlow {

ParallelismOperatorShardSignatureInstance
    ParallelismOperatorShardSignatureInstance::from_binding_set(
        std::set<ParallelismOperatorShardBinding> const &shard_bindings) {
  return ParallelismOperatorShardSignatureInstance{shard_bindings};
}

std::optional<ParallelismOperatorShardSignatureInstance>
    ParallelismOperatorShardSignatureInstance::try_from_binding_set(
        std::set<ParallelismOperatorShardBinding> const &shard_bindings) {
  BinaryRelation<ParallelTensorSpaceCoordinate, ParallelTensorSpaceCoordinate>
      coord_relation = BinaryRelation<ParallelTensorSpaceCoordinate,
                                      ParallelTensorSpaceCoordinate>{
          transform(shard_bindings,
                    [&](ParallelismOperatorShardBinding const &b)
                        -> std::pair<ParallelTensorSpaceCoordinate,
                                     ParallelTensorSpaceCoordinate> {
                      return std::pair{
                          b.input_coord,
                          b.output_coord,
                      };
                    }),
      };

  if (!parallel_tensor_coord_set_is_orthotopic(coord_relation.right_values())) {
    return std::nullopt;
  }

  if (!parallel_tensor_coord_set_is_orthotopic(coord_relation.left_values())) {
    return std::nullopt;
  }

  BinaryRelation<DimCoord<parallel_tensor_dim_idx_t>,
                 DimCoord<parallel_tensor_dim_idx_t>>
      dim_coord_relation = binary_relation_transform_l_and_r(
          coord_relation,
          dim_coord_from_parallel_tensor_space_coord,
          dim_coord_from_parallel_tensor_space_coord);

  {
    std::set<parallel_tensor_dim_idx_t> left_dim_names = require_all_same1(
        transform(dim_coord_relation.left_values(),
                  [&](DimCoord<parallel_tensor_dim_idx_t> const &c)
                      -> std::set<parallel_tensor_dim_idx_t> {
                    return get_coord_dims(c);
                  }));

    std::set<parallel_tensor_dim_idx_t> right_dim_names = require_all_same1(
        transform(dim_coord_relation.right_values(),
                  [&](DimCoord<parallel_tensor_dim_idx_t> const &c)
                      -> std::set<parallel_tensor_dim_idx_t> {
                    return get_coord_dims(c);
                  }));

    if (left_dim_names != right_dim_names) {
      return std::nullopt;
    }
  }

  if (!is_k_hemiunique_for_exactly_one_dimension(dim_coord_relation)) {
    return std::nullopt;
  }

  return ParallelismOperatorShardSignatureInstance::from_binding_set(
      shard_bindings);
}

ParallelismOperatorShardSignatureInstance::
    ParallelismOperatorShardSignatureInstance(
        std::set<ParallelismOperatorShardBinding> const &shard_bindings)
    : bindings(shard_bindings) {

  BinaryRelation<ParallelTensorSpaceCoordinate, ParallelTensorSpaceCoordinate>
      coord_relation = BinaryRelation<ParallelTensorSpaceCoordinate,
                                      ParallelTensorSpaceCoordinate>{
          transform(shard_bindings,
                    [&](ParallelismOperatorShardBinding const &b)
                        -> std::pair<ParallelTensorSpaceCoordinate,
                                     ParallelTensorSpaceCoordinate> {
                      return std::pair{
                          b.input_coord,
                          b.output_coord,
                      };
                    }),
      };

  ASSERT(
      parallel_tensor_coord_set_is_orthotopic(coord_relation.right_values()));
  ASSERT(parallel_tensor_coord_set_is_orthotopic(coord_relation.left_values()));

  BinaryRelation<DimCoord<parallel_tensor_dim_idx_t>,
                 DimCoord<parallel_tensor_dim_idx_t>>
      dim_coord_relation = binary_relation_transform_l_and_r(
          coord_relation,
          dim_coord_from_parallel_tensor_space_coord,
          dim_coord_from_parallel_tensor_space_coord);

  ASSERT(is_k_hemiunique_for_exactly_one_dimension(dim_coord_relation));
}

bool ParallelismOperatorShardSignatureInstance::operator==(
    ParallelismOperatorShardSignatureInstance const &other) const {
  return this->tie() == other.tie();
}

bool ParallelismOperatorShardSignatureInstance::operator!=(
    ParallelismOperatorShardSignatureInstance const &other) const {
  return this->tie() != other.tie();
}

bool ParallelismOperatorShardSignatureInstance::operator<(
    ParallelismOperatorShardSignatureInstance const &other) const {
  return this->tie() < other.tie();
}

bool ParallelismOperatorShardSignatureInstance::operator>(
    ParallelismOperatorShardSignatureInstance const &other) const {
  return this->tie() > other.tie();
}

bool ParallelismOperatorShardSignatureInstance::operator<=(
    ParallelismOperatorShardSignatureInstance const &other) const {
  return this->tie() <= other.tie();
}

bool ParallelismOperatorShardSignatureInstance::operator>=(
    ParallelismOperatorShardSignatureInstance const &other) const {
  return this->tie() >= other.tie();
}

std::set<ParallelismOperatorShardBinding> const &
    ParallelismOperatorShardSignatureInstance::get_shard_bindings() const {
  return this->bindings;
}

ParallelTensorDimDegrees
    ParallelismOperatorShardSignatureInstance::input_dim_degrees() const {
  std::set<ParallelTensorSpaceCoordinate> input_coords =
      transform(this->bindings,
                [&](ParallelismOperatorShardBinding const &b)
                    -> ParallelTensorSpaceCoordinate { return b.input_coord; });

  return assert_unwrap(
      strict_parallel_tensor_dim_degrees_for_coord_set(input_coords));
}

ParallelTensorDimDegrees
    ParallelismOperatorShardSignatureInstance::output_dim_degrees() const {
  std::set<ParallelTensorSpaceCoordinate> output_coords = transform(
      this->bindings,
      [&](ParallelismOperatorShardBinding const &b)
          -> ParallelTensorSpaceCoordinate { return b.output_coord; });

  return assert_unwrap(
      strict_parallel_tensor_dim_degrees_for_coord_set(output_coords));
}

std::tuple<std::set<ParallelismOperatorShardBinding> const &>
    ParallelismOperatorShardSignatureInstance::tie() const {
  return std::tie(this->bindings);
}

ParallelTensorDimDegrees
    parallel_tensor_space_for_parallelism_operator_shard_signature_instance_and_slot(
        ParallelismOperatorShardSignatureInstance const
            &parallelism_operator_shard_signature_instance,
        TensorSlotName slot_name) {
  std::set<ParallelTensorSpaceCoordinate> task_space_coords = transform(
      parallelism_operator_shard_signature_instance.get_shard_bindings(),
      [&](ParallelismOperatorShardBinding const &b)
          -> ParallelTensorSpaceCoordinate {
        return parallelism_operator_shard_binding_get_slot_name(b, slot_name);
      });

  return assert_unwrap(
      strict_parallel_tensor_dim_degrees_for_coord_set(task_space_coords));
}

nlohmann::json
    format_as(ParallelismOperatorShardSignatureInstance const &inst) {
  nlohmann::json j = inst;
  return j;
}

std::ostream &
    operator<<(std::ostream &s,
               ParallelismOperatorShardSignatureInstance const &inst) {
  return (s << fmt::to_string(inst));
}

} // namespace FlexFlow

namespace std {

size_t hash<::FlexFlow::ParallelismOperatorShardSignatureInstance>::operator()(
    ::FlexFlow::ParallelismOperatorShardSignatureInstance const &inst) const {
  return get_std_hash(inst.tie());
};

} // namespace std

namespace nlohmann {

::FlexFlow::ParallelismOperatorShardSignatureInstance
    adl_serializer<::FlexFlow::ParallelismOperatorShardSignatureInstance>::
        from_json(json const &j) {
  return ::FlexFlow::ParallelismOperatorShardSignatureInstance{
      j.at("bindings")
          .template get<
              ::FlexFlow::ParallelismOperatorShardSignatureInstance>(),
  };
}

void adl_serializer<::FlexFlow::ParallelismOperatorShardSignatureInstance>::
    to_json(json &j,
            ::FlexFlow::ParallelismOperatorShardSignatureInstance const &t) {
  j["bindings"] = t.get_shard_bindings();
}

} // namespace nlohmann
