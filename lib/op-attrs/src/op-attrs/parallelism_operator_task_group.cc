#include "op-attrs/parallelism_operator_task_group.h"
#include "op-attrs/contractive_parallelism_operator_task_group.h"
#include "op-attrs/contractive_parallelism_operator_task_shard_binding.h"
#include "op-attrs/expansive_parallelism_operator_task_group.h"
#include "op-attrs/expansive_parallelism_operator_task_shard_binding.h"
#include "op-attrs/operator_task_space.h"
#include "op-attrs/parallel_tensor_dim_degrees.h"
#include "op-attrs/parallel_tensor_space_coordinate.h"
#include "op-attrs/parallelism_operator_task_shard_binding.h"
#include "op-attrs/task_space_coordinate.h"
#include "utils/binary_relation/binary_relation.h"
#include "utils/binary_relation/binary_relation_is_left_k_unique.h"
#include "utils/binary_relation/binary_relation_is_right_k_unique.h"
#include "utils/binary_relation/binary_relation_transform_l_and_r.h"
#include "utils/containers/filtrans.h"
#include "utils/containers/get_element_counts.h"
#include "utils/containers/get_only.h"
#include "utils/containers/group_by.h"
#include "utils/containers/map_values.h"
#include "utils/containers/require_all_same1.h"
#include "utils/containers/require_two_keys.h"
#include "utils/containers/transform.h"
#include "utils/containers/values.h"
#include "utils/containers/vector_of.h"
#include "utils/hash/set.h"
#include "utils/hash/tuple.h"
#include "utils/nonempty_set/transform_nonempty_set.h"
#include "utils/nonnegative_int/num_elements.h"
#include "utils/optional.h"
#include "utils/orthotope/dim_coord.h"
#include "utils/orthotope/dim_coord_relation_is_k_unique_for_exactly_one_dimension.h"
#include "utils/overload.h"

namespace FlexFlow {

ParallelismOperatorTaskGroup ParallelismOperatorTaskGroup::from_binding_set(
    std::set<ParallelismOperatorTaskShardBinding> const &binding_set) {
  return ParallelismOperatorTaskGroup{binding_set};
}

ParallelismOperatorTaskGroup::ParallelismOperatorTaskGroup(
    std::set<ParallelismOperatorTaskShardBinding> const &shard_bindings)
    : bindings(shard_bindings) {

  auto coords_for_slot = [&](TensorSlotName const &slot_name)
      -> std::set<ParallelTensorSpaceCoordinate> {
    return transform(this->bindings,
                     [&](ParallelismOperatorTaskShardBinding const &b)
                         -> ParallelTensorSpaceCoordinate {
                       return parallelism_operator_task_shard_binding_get_slot(
                           b, slot_name);
                     });
  };

  std::set<TaskSpaceCoordinate> task_space_coordinates = transform(
      this->bindings,
      [&](ParallelismOperatorTaskShardBinding const &b) -> TaskSpaceCoordinate {
        return b.task_coord;
      });

  ASSERT(task_space_coord_set_is_orthotopic(task_space_coordinates));

  ParallelTensorDimDegrees input_dim_degrees =
      assert_unwrap(strict_parallel_tensor_dim_degrees_for_coord_set(
          coords_for_slot(TensorSlotName::INPUT)));
  ParallelTensorDimDegrees output_dim_degrees =
      assert_unwrap(strict_parallel_tensor_dim_degrees_for_coord_set(
          coords_for_slot(TensorSlotName::OUTPUT)));

  std::set<parallel_tensor_dim_idx_t> dim_idxs =
      require_same(get_parallel_tensor_dim_indices(input_dim_degrees),
                   get_parallel_tensor_dim_indices(output_dim_degrees));

  BinaryRelation<ParallelTensorSpaceCoordinate, ParallelTensorSpaceCoordinate>
      coord_relation = BinaryRelation<ParallelTensorSpaceCoordinate,
                                      ParallelTensorSpaceCoordinate>{
          transform(shard_bindings,
                    [&](ParallelismOperatorTaskShardBinding const &b)
                        -> std::pair<ParallelTensorSpaceCoordinate,
                                     ParallelTensorSpaceCoordinate> {
                      return std::pair{
                          b.input_coord,
                          b.output_coord,
                      };
                    }),
      };

  BinaryRelation<DimCoord<parallel_tensor_dim_idx_t>,
                 DimCoord<parallel_tensor_dim_idx_t>>
      dim_coord_relation = binary_relation_transform_l_and_r(
          coord_relation,
          dim_coord_from_parallel_tensor_space_coord,
          dim_coord_from_parallel_tensor_space_coord);

  ASSERT(is_k_hemiunique_for_exactly_one_dimension(dim_coord_relation));
}

bool ParallelismOperatorTaskGroup::operator==(
    ParallelismOperatorTaskGroup const &other) const {
  return this->tie() == other.tie();
}

bool ParallelismOperatorTaskGroup::operator!=(
    ParallelismOperatorTaskGroup const &other) const {
  return this->tie() == other.tie();
}

bool ParallelismOperatorTaskGroup::operator<(
    ParallelismOperatorTaskGroup const &other) const {
  return this->tie() < other.tie();
}

bool ParallelismOperatorTaskGroup::operator>(
    ParallelismOperatorTaskGroup const &other) const {
  return this->tie() > other.tie();
}

bool ParallelismOperatorTaskGroup::operator<=(
    ParallelismOperatorTaskGroup const &other) const {
  return this->tie() <= other.tie();
}

bool ParallelismOperatorTaskGroup::operator>=(
    ParallelismOperatorTaskGroup const &other) const {
  return this->tie() >= other.tie();
}

std::set<ParallelismOperatorTaskShardBinding> const &
    ParallelismOperatorTaskGroup::get_shard_bindings() const {
  return this->bindings;
}

ParallelismOperatorShardSignatureInstance
    ParallelismOperatorTaskGroup::get_shard_signature_instance() const {
  return ParallelismOperatorShardSignatureInstance::from_binding_set(
      transform(this->bindings,
                [&](ParallelismOperatorTaskShardBinding const &b)
                    -> ParallelismOperatorShardBinding {
                  return ParallelismOperatorShardBinding{
                      /*input_coord=*/b.input_coord,
                      /*output_coord=*/b.output_coord,
                  };
                }));
}

std::tuple<std::set<ParallelismOperatorTaskShardBinding> const &>
    ParallelismOperatorTaskGroup::tie() const {
  return std::tie(this->bindings);
}

ParallelismOperatorTaskGroup parallelism_operator_task_group_from_expansive(
    ExpansiveParallelismOperatorTaskGroup const &expansive) {
  return ParallelismOperatorTaskGroup::from_binding_set(
      flatmap(expansive.get_binding_set(),
              task_shard_binding_set_for_expansive_shard_binding));
}

ParallelismOperatorTaskGroup parallelism_operator_task_group_from_contractive(
    ContractiveParallelismOperatorTaskGroup const &contractive) {
  return ParallelismOperatorTaskGroup::from_binding_set(
      flatmap(contractive.get_binding_set(),
              task_shard_binding_set_for_contractive_shard_binding));
}

std::optional<ExpansiveParallelismOperatorTaskGroup>
    parallelism_operator_task_group_try_require_expansive(
        ParallelismOperatorTaskGroup const &g) {
  auto get_input_coord = [&](ParallelismOperatorTaskShardBinding const &b)
      -> ParallelTensorSpaceCoordinate { return b.input_coord; };

  auto get_task_and_output_coords =
      [&](ParallelismOperatorTaskShardBinding const &b)
      -> std::pair<TaskSpaceCoordinate, ParallelTensorSpaceCoordinate> {
    return std::pair{b.task_coord, b.output_coord};
  };

  OneToMany<ParallelTensorSpaceCoordinate, ParallelismOperatorTaskShardBinding>
      by_input_coord = group_by(g.get_shard_bindings(), get_input_coord);

  std::set<ExpansiveParallelismOperatorTaskShardBinding> expansive_binding_set =
      transform(
          by_input_coord.right_groups(),
          [&](nonempty_set<ParallelismOperatorTaskShardBinding> const &bs)
              -> ExpansiveParallelismOperatorTaskShardBinding {
            ParallelTensorSpaceCoordinate input_coord =
                require_all_same1(transform_nonempty_set(bs, get_input_coord));

            std::vector<
                std::pair<TaskSpaceCoordinate, ParallelTensorSpaceCoordinate>>
                task_and_output_coords = sorted_by(
                    transform_nonempty_set(bs, get_task_and_output_coords),
                    [&](std::pair<TaskSpaceCoordinate,
                                  ParallelTensorSpaceCoordinate> const &lhs,
                        std::pair<TaskSpaceCoordinate,
                                  ParallelTensorSpaceCoordinate> const &rhs)
                        -> bool { return lhs.first < rhs.first; });

            std::vector<TaskSpaceCoordinate> task_coords =
                transform(task_and_output_coords,
                          [&](std::pair<TaskSpaceCoordinate,
                                        ParallelTensorSpaceCoordinate> const &p)
                              -> TaskSpaceCoordinate { return p.first; });

            std::vector<ParallelTensorSpaceCoordinate> output_coords =
                transform(
                    task_and_output_coords,
                    [&](std::pair<TaskSpaceCoordinate,
                                  ParallelTensorSpaceCoordinate> const &p)
                        -> ParallelTensorSpaceCoordinate { return p.second; });

            return ExpansiveParallelismOperatorTaskShardBinding{
                /*input_coord=*/input_coord,
                /*output_coords=*/output_coords,
                /*task_coords=*/task_coords,
            };
          });

  return ExpansiveParallelismOperatorTaskGroup::try_from_binding_set(
      expansive_binding_set);
}

std::optional<ContractiveParallelismOperatorTaskGroup>
    parallelism_operator_task_group_try_require_contractive(
        ParallelismOperatorTaskGroup const &g) {
  auto get_input_coord = [&](ParallelismOperatorTaskShardBinding const &b)
      -> ParallelTensorSpaceCoordinate { return b.input_coord; };

  auto get_task_coord =
      [&](ParallelismOperatorTaskShardBinding const &b) -> TaskSpaceCoordinate {
    return b.task_coord;
  };

  auto get_output_coord = [&](ParallelismOperatorTaskShardBinding const &b)
      -> ParallelTensorSpaceCoordinate { return b.output_coord; };

  OneToMany<ParallelTensorSpaceCoordinate, ParallelismOperatorTaskShardBinding>
      by_output_coord = group_by(g.get_shard_bindings(), get_output_coord);

  std::set<ContractiveParallelismOperatorTaskShardBinding>
      contractive_binding_set = transform(
          by_output_coord.right_groups(),
          [&](nonempty_set<ParallelismOperatorTaskShardBinding> const &bs)
              -> ContractiveParallelismOperatorTaskShardBinding {
            std::vector<ParallelTensorSpaceCoordinate> input_coords =
                sorted(transform_nonempty_set(bs, get_input_coord));

            ParallelTensorSpaceCoordinate output_coord =
                require_all_same1(transform_nonempty_set(bs, get_output_coord));

            TaskSpaceCoordinate task_coord =
                require_all_same1(transform_nonempty_set(bs, get_task_coord));

            return ContractiveParallelismOperatorTaskShardBinding{
                /*input_coords=*/input_coords,
                /*output_coord=*/output_coord,
                /*task_coord=*/task_coord,
            };
          });

  return ContractiveParallelismOperatorTaskGroup::try_from_binding_set(
      contractive_binding_set);
}

std::variant<ExpansiveParallelismOperatorTaskGroup,
             ContractiveParallelismOperatorTaskGroup>
    parallelism_operator_task_group_as_expansive_or_contractive(
        ParallelismOperatorTaskGroup const &g) {
  std::optional<ExpansiveParallelismOperatorTaskGroup> expansive =
      parallelism_operator_task_group_try_require_expansive(g);

  std::optional<ContractiveParallelismOperatorTaskGroup> contractive =
      parallelism_operator_task_group_try_require_contractive(g);

  ASSERT(expansive.has_value() != contractive.has_value());

  if (expansive.has_value()) {
    ASSERT(!contractive.has_value());

    return assert_unwrap(expansive);
  } else if (contractive.has_value()) {
    ASSERT(!expansive.has_value());

    return assert_unwrap(contractive);
  } else {
    PANIC(fmt::format("Failed to convert ParallelismOperatorTaskGroup to "
                      "either expansive or contractive: {}. "
                      "Please report this as a bug.",
                      g));
  }
}

OperatorTaskSpace task_space_for_parallelism_operator_task_group(
    ParallelismOperatorTaskGroup const &task_group) {
  std::set<TaskSpaceCoordinate> task_space_coords = transform(
      task_group.get_shard_bindings(),
      [&](ParallelismOperatorTaskShardBinding const &b) -> TaskSpaceCoordinate {
        return b.task_coord;
      });

  return assert_unwrap(
      strict_operator_task_space_for_coord_set(task_space_coords));
}

ParallelTensorDimDegrees
    parallel_tensor_space_for_parallelism_operator_task_group_and_slot(
        ParallelismOperatorTaskGroup const &task_group,
        TensorSlotName slot_name) {
  std::set<ParallelTensorSpaceCoordinate> task_space_coords = transform(
      task_group.get_shard_bindings(),
      [&](ParallelismOperatorTaskShardBinding const &b)
          -> ParallelTensorSpaceCoordinate {
        return parallelism_operator_task_shard_binding_get_slot(b, slot_name);
      });

  return assert_unwrap(
      strict_parallel_tensor_dim_degrees_for_coord_set(task_space_coords));
}

ParallelismOperatorShardBinding
    parallelism_op_task_group_get_binding_for_task_space_coord(
        ParallelismOperatorTaskGroup const &task_group,
        TaskSpaceCoordinate const &task_coord) {
  {
    OperatorTaskSpace task_group_task_space =
        task_space_for_parallelism_operator_task_group(task_group);

    ASSERT(
        operator_task_space_contains_coord(task_group_task_space, task_coord));
  }

  return get_only(
      filtrans(task_group.get_shard_bindings(),
               [&](ParallelismOperatorTaskShardBinding const &b)
                   -> std::optional<ParallelismOperatorShardBinding> {
                 if (b.task_coord == task_coord) {
                   return ParallelismOperatorShardBinding{
                       /*input_coord=*/b.input_coord,
                       /*output_coord=*/b.output_coord,
                   };
                 } else {
                   return std::nullopt;
                 }
               }));
}

OperatorSpaceToParallelTensorSpaceMapping
    parallelism_operator_task_group_get_operator_to_ptensor_mapping(
        ParallelismOperatorTaskGroup const &g, TensorSlotName slot_name) {
  return std::visit(
      overload{
          [&](ExpansiveParallelismOperatorTaskGroup const &expansive)
              -> OperatorSpaceToParallelTensorSpaceMapping {
            return expansive_parallelism_operator_task_group_get_operator_to_ptensor_mapping(
                expansive, slot_name);
          },
          [&](ContractiveParallelismOperatorTaskGroup const &contractive)
              -> OperatorSpaceToParallelTensorSpaceMapping {
            return contractive_parallelism_operator_task_group_get_operator_to_ptensor_mapping(
                contractive, slot_name);
          }},
      parallelism_operator_task_group_as_expansive_or_contractive(g));
}

nlohmann::json format_as(ParallelismOperatorTaskGroup const &g) {
  nlohmann::json j = g;
  return j;
}

std::ostream &operator<<(std::ostream &s,
                         ParallelismOperatorTaskGroup const &g) {
  return (s << fmt::to_string(g));
}

} // namespace FlexFlow

///\cond
namespace std {

using ::FlexFlow::ParallelismOperatorTaskGroup;

size_t hash<ParallelismOperatorTaskGroup>::operator()(
    ParallelismOperatorTaskGroup const &t) const {
  return ::FlexFlow::get_std_hash(t.tie());
}

} // namespace std
///\endcond

///\cond
namespace nlohmann {

using ::FlexFlow::ParallelismOperatorTaskGroup;

ParallelismOperatorTaskGroup
    adl_serializer<ParallelismOperatorTaskGroup>::from_json(json const &j) {
  return ParallelismOperatorTaskGroup::from_binding_set(
      j.template get<
          ::std::set<::FlexFlow::ParallelismOperatorTaskShardBinding>>());
}

void adl_serializer<ParallelismOperatorTaskGroup>::to_json(
    json &j, ParallelismOperatorTaskGroup const &t) {
  j = t.get_shard_bindings();
}

} // namespace nlohmann
///\endcond
