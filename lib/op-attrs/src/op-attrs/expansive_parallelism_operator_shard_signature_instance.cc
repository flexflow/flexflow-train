#include "op-attrs/expansive_parallelism_operator_shard_signature_instance.h"
#include "op-attrs/parallel_tensor_space_coordinate.h"
#include "utils/binary_relation/binary_relation.h"
#include "utils/binary_relation/binary_relation_transform_l_and_r.h"
#include "utils/containers/require_all_same1.h"
#include "utils/containers/values.h"
#include "utils/one_to_many/one_to_many.h"
#include "utils/optional.h"
#include "utils/orthotope/dim_coord.h"
#include "utils/orthotope/dim_coord_relation_is_k_unique_for_exactly_one_dimension.h"
#include <libassert/assert.hpp>

namespace FlexFlow {

ExpansiveParallelismOperatorShardSignatureInstance::
    ExpansiveParallelismOperatorShardSignatureInstance(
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

  ASSERT(is_right_k_unique_for_exactly_one_dimension(dim_coord_relation));
}

ExpansiveParallelismOperatorShardSignatureInstance
    ExpansiveParallelismOperatorShardSignatureInstance::from_binding_set(
        std::set<ParallelismOperatorShardBinding> const &binding_set) {
  return ExpansiveParallelismOperatorShardSignatureInstance{binding_set};
}

std::optional<ExpansiveParallelismOperatorShardSignatureInstance>
    ExpansiveParallelismOperatorShardSignatureInstance::try_from_binding_set(
        std::set<ParallelismOperatorShardBinding> const &binding_set) {
  BinaryRelation<ParallelTensorSpaceCoordinate, ParallelTensorSpaceCoordinate>
      coord_relation = BinaryRelation<ParallelTensorSpaceCoordinate,
                                      ParallelTensorSpaceCoordinate>{
          transform(binding_set,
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

  if (!is_right_k_unique_for_exactly_one_dimension(dim_coord_relation)) {
    return std::nullopt;
  }

  return ExpansiveParallelismOperatorShardSignatureInstance::from_binding_set(
      binding_set);
}

bool ExpansiveParallelismOperatorShardSignatureInstance::operator==(
    ExpansiveParallelismOperatorShardSignatureInstance const &other) const {
  return this->tie() == other.tie();
}

bool ExpansiveParallelismOperatorShardSignatureInstance::operator!=(
    ExpansiveParallelismOperatorShardSignatureInstance const &other) const {
  return this->tie() != other.tie();
}

bool ExpansiveParallelismOperatorShardSignatureInstance::operator<(
    ExpansiveParallelismOperatorShardSignatureInstance const &other) const {
  return this->tie() < other.tie();
}

bool ExpansiveParallelismOperatorShardSignatureInstance::operator>(
    ExpansiveParallelismOperatorShardSignatureInstance const &other) const {
  return this->tie() > other.tie();
}

bool ExpansiveParallelismOperatorShardSignatureInstance::operator<=(
    ExpansiveParallelismOperatorShardSignatureInstance const &other) const {
  return this->tie() <= other.tie();
}

bool ExpansiveParallelismOperatorShardSignatureInstance::operator>=(
    ExpansiveParallelismOperatorShardSignatureInstance const &other) const {
  return this->tie() >= other.tie();
}

std::set<ParallelismOperatorShardBinding> const &
    ExpansiveParallelismOperatorShardSignatureInstance::get_shard_bindings()
        const {
  return this->bindings;
}

OneToMany<ParallelTensorSpaceCoordinate, ParallelTensorSpaceCoordinate>
    ExpansiveParallelismOperatorShardSignatureInstance::get_coord_relation()
        const {
  std::set<
      std::pair<ParallelTensorSpaceCoordinate, ParallelTensorSpaceCoordinate>>
      rel = transform(this->bindings,
                      [&](ParallelismOperatorShardBinding const &b)
                          -> std::pair<ParallelTensorSpaceCoordinate,
                                       ParallelTensorSpaceCoordinate> {
                        return {b.input_coord, b.output_coord};
                      });

  return one_to_many_from_unstructured_relation(rel);
}

ParallelismOperatorShardSignatureInstance
    ExpansiveParallelismOperatorShardSignatureInstance::
        as_parallelism_operator_shard_signature_instance() const {
  return ParallelismOperatorShardSignatureInstance::from_binding_set(
      this->bindings);
}

ParallelTensorDimDegrees
    ExpansiveParallelismOperatorShardSignatureInstance::input_dim_degrees()
        const {
  std::set<ParallelTensorSpaceCoordinate> input_coordinates =
      transform(this->bindings,
                [&](ParallelismOperatorShardBinding const &b)
                    -> ParallelTensorSpaceCoordinate { return b.input_coord; });

  return assert_unwrap(
      strict_parallel_tensor_dim_degrees_for_coord_set(input_coordinates));
}

ParallelTensorDimDegrees
    ExpansiveParallelismOperatorShardSignatureInstance::output_dim_degrees()
        const {
  std::set<ParallelTensorSpaceCoordinate> output_coordinates = transform(
      this->bindings,
      [&](ParallelismOperatorShardBinding const &b)
          -> ParallelTensorSpaceCoordinate { return b.output_coord; });

  return assert_unwrap(
      strict_parallel_tensor_dim_degrees_for_coord_set(output_coordinates));
}

ParallelTensorDimDegrees ExpansiveParallelismOperatorShardSignatureInstance::
    output_dim_degrees_for_single_input_piece() const {
  return require_all_same1(transform(
      values(this->get_coord_relation().l_to_r()),
      [&](nonempty_set<ParallelTensorSpaceCoordinate> const &coord)
          -> ParallelTensorDimDegrees {
        return assert_unwrap(strict_parallel_tensor_dim_degrees_for_coord_set(
            coord.unwrap_as_set()));
      }));
}

std::tuple<std::set<ParallelismOperatorShardBinding> const &>
    ExpansiveParallelismOperatorShardSignatureInstance::tie() const {
  return std::tie(this->bindings);
}

nlohmann::json
    format_as(ExpansiveParallelismOperatorShardSignatureInstance const &inst) {
  nlohmann::json j = inst;
  return j;
}

std::ostream &
    operator<<(std::ostream &s,
               ExpansiveParallelismOperatorShardSignatureInstance const &inst) {
  return (s << fmt::to_string(inst));
}

} // namespace FlexFlow

namespace std {

size_t hash<::FlexFlow::ExpansiveParallelismOperatorShardSignatureInstance>::
    operator()(
        ::FlexFlow::ExpansiveParallelismOperatorShardSignatureInstance const
            &inst) const {
  return get_std_hash(inst.tie());
};

} // namespace std

namespace nlohmann {

///\cond
::FlexFlow::ExpansiveParallelismOperatorShardSignatureInstance adl_serializer<
    ::FlexFlow::ExpansiveParallelismOperatorShardSignatureInstance>::
    from_json(json const &j) {
  return ::FlexFlow::ExpansiveParallelismOperatorShardSignatureInstance{
      j.at("bindings")
          .template get<
              ::FlexFlow::ExpansiveParallelismOperatorShardSignatureInstance>(),
  };
}

void adl_serializer<
    ::FlexFlow::ExpansiveParallelismOperatorShardSignatureInstance>::
    to_json(json &j,
            ::FlexFlow::ExpansiveParallelismOperatorShardSignatureInstance const
                &t) {
  j["__type"] = "ExpansiveParallelismOperatorShardSignatureInstance";
  j["bindings"] = t.get_shard_bindings();
}
///\endcond

} // namespace nlohmann
