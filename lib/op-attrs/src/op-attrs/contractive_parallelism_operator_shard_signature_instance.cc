#include "op-attrs/contractive_parallelism_operator_shard_signature_instance.h"
#include "op-attrs/parallel_tensor_space_coordinate.h"
#include "op-attrs/parallel_tensor_space_coordinate_interval.h"
#include "utils/binary_relation/binary_relation.h"
#include "utils/containers/transform.h"
#include "utils/orthotope/dim_coord.dtg.h"
#include "utils/orthotope/dim_coord.h"
#include "utils/orthotope/dim_coord_relation_is_k_unique_for_exactly_one_dimension.h"

namespace FlexFlow {

ContractiveParallelismOperatorShardSignatureInstance
    ContractiveParallelismOperatorShardSignatureInstance::from_binding_set(
        std::set<ParallelismOperatorShardBinding> const &shard_bindings) {
  return ContractiveParallelismOperatorShardSignatureInstance{shard_bindings};
}

std::optional<ContractiveParallelismOperatorShardSignatureInstance>
    ContractiveParallelismOperatorShardSignatureInstance::try_from_binding_set(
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

  if (!is_left_k_unique_for_exactly_one_dimension(dim_coord_relation)) {
    return std::nullopt;
  }

  return ContractiveParallelismOperatorShardSignatureInstance::from_binding_set(
      shard_bindings);
}

ContractiveParallelismOperatorShardSignatureInstance::
    ContractiveParallelismOperatorShardSignatureInstance(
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

  ASSERT(parallel_tensor_coord_set_is_orthotopic(coord_relation.right_values()),
         fmt::format("Output coordinates are not orthotopic: {}",
                     coord_relation.right_values()));

  ASSERT(parallel_tensor_coord_set_is_orthotopic(coord_relation.left_values()),
         fmt::format("Input coordinates are not orthotopic: {}",
                     coord_relation.left_values()));

  BinaryRelation<DimCoord<parallel_tensor_dim_idx_t>,
                 DimCoord<parallel_tensor_dim_idx_t>>
      dim_coord_relation = binary_relation_transform_l_and_r(
          coord_relation,
          dim_coord_from_parallel_tensor_space_coord,
          dim_coord_from_parallel_tensor_space_coord);

  ASSERT(is_left_k_unique_for_exactly_one_dimension(dim_coord_relation));
}

bool ContractiveParallelismOperatorShardSignatureInstance::operator==(
    ContractiveParallelismOperatorShardSignatureInstance const &other) const {
  return this->tie() == other.tie();
}

bool ContractiveParallelismOperatorShardSignatureInstance::operator!=(
    ContractiveParallelismOperatorShardSignatureInstance const &other) const {
  return this->tie() != other.tie();
}

bool ContractiveParallelismOperatorShardSignatureInstance::operator<(
    ContractiveParallelismOperatorShardSignatureInstance const &other) const {
  return this->tie() < other.tie();
}

bool ContractiveParallelismOperatorShardSignatureInstance::operator>(
    ContractiveParallelismOperatorShardSignatureInstance const &other) const {
  return this->tie() > other.tie();
}

bool ContractiveParallelismOperatorShardSignatureInstance::operator<=(
    ContractiveParallelismOperatorShardSignatureInstance const &other) const {
  return this->tie() <= other.tie();
}

bool ContractiveParallelismOperatorShardSignatureInstance::operator>=(
    ContractiveParallelismOperatorShardSignatureInstance const &other) const {
  return this->tie() >= other.tie();
}

std::set<ParallelismOperatorShardBinding> const &
    ContractiveParallelismOperatorShardSignatureInstance::get_shard_bindings()
        const {
  return this->bindings;
}

ManyToOne<ParallelTensorSpaceCoordinate, ParallelTensorSpaceCoordinate>
    ContractiveParallelismOperatorShardSignatureInstance::get_coord_relation()
        const {
  std::set<
      std::pair<ParallelTensorSpaceCoordinate, ParallelTensorSpaceCoordinate>>
      rel = transform(this->bindings,
                      [&](ParallelismOperatorShardBinding const &b)
                          -> std::pair<ParallelTensorSpaceCoordinate,
                                       ParallelTensorSpaceCoordinate> {
                        return {b.input_coord, b.output_coord};
                      });

  return many_to_one_from_unstructured_relation(rel);
}

ParallelismOperatorShardSignatureInstance
    ContractiveParallelismOperatorShardSignatureInstance::
        as_parallelism_operator_shard_signature_instance() const {
  return ParallelismOperatorShardSignatureInstance::from_binding_set(
      this->bindings);
}

ParallelTensorDimDegrees
    ContractiveParallelismOperatorShardSignatureInstance::input_dim_degrees()
        const {
  std::set<ParallelTensorSpaceCoordinate> input_coordinates =
      transform(this->bindings,
                [&](ParallelismOperatorShardBinding const &b)
                    -> ParallelTensorSpaceCoordinate { return b.input_coord; });

  return assert_unwrap(
      strict_parallel_tensor_dim_degrees_for_coord_set(input_coordinates));
}

ParallelTensorDimDegrees
    ContractiveParallelismOperatorShardSignatureInstance::output_dim_degrees()
        const {
  std::set<ParallelTensorSpaceCoordinate> output_coordinates = transform(
      this->bindings,
      [&](ParallelismOperatorShardBinding const &b)
          -> ParallelTensorSpaceCoordinate { return b.output_coord; });

  return assert_unwrap(
      strict_parallel_tensor_dim_degrees_for_coord_set(output_coordinates));
}

ParallelTensorDimDegrees ContractiveParallelismOperatorShardSignatureInstance::
    input_dim_degrees_for_single_output_piece() const {
  return require_all_same1(transform(
      values(this->get_coord_relation().r_to_l()),
      [&](nonempty_set<ParallelTensorSpaceCoordinate> const &input_coords)
          -> ParallelTensorDimDegrees {
        ParallelTensorSpaceCoordinateInterval interval = assert_unwrap(
            parallel_tensor_space_coordinate_interval_equivalent_to_nonempty_coord_set(
                input_coords));

        return interval.get_shape();
      }));
}

std::tuple<std::set<ParallelismOperatorShardBinding> const &>
    ContractiveParallelismOperatorShardSignatureInstance::tie() const {
  return std::tie(this->bindings);
}

nlohmann::json format_as(
    ContractiveParallelismOperatorShardSignatureInstance const &inst) {
  nlohmann::json j = inst;
  return j;
}

std::ostream &operator<<(
    std::ostream &s,
    ContractiveParallelismOperatorShardSignatureInstance const &inst) {
  return (s << fmt::to_string(inst));
}

} // namespace FlexFlow

namespace std {

size_t hash<::FlexFlow::ContractiveParallelismOperatorShardSignatureInstance>::
    operator()(
        ::FlexFlow::ContractiveParallelismOperatorShardSignatureInstance const
            &inst) const {
  return get_std_hash(inst.tie());
};

} // namespace std

namespace nlohmann {

///\cond
::FlexFlow::ContractiveParallelismOperatorShardSignatureInstance adl_serializer<
    ::FlexFlow::ContractiveParallelismOperatorShardSignatureInstance>::
    from_json(json const &j) {
  return ::FlexFlow::ContractiveParallelismOperatorShardSignatureInstance{
      j.at("bindings")
          .template get<
              ::FlexFlow::
                  ContractiveParallelismOperatorShardSignatureInstance>(),
  };
}

void adl_serializer<
    ::FlexFlow::ContractiveParallelismOperatorShardSignatureInstance>::
    to_json(
        json &j,
        ::FlexFlow::ContractiveParallelismOperatorShardSignatureInstance const
            &t) {
  j["__type"] = "ContractiveParallelismOperatorShardSignatureInstance";
  j["bindings"] = t.get_shard_bindings();
}
///\endcond

} // namespace nlohmann
