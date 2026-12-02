#include "kernels/emulated_parallel_tensor/parallel_tensor_reduction.h"
#include "kernels/accessors_are_equal.h"
#include "kernels/emulated_parallel_tensor/emulated_parallel_tensor.h"
#include "kernels/format_accessor_contents.h"
#include "kernels/local_cpu_allocator.h"
#include "kernels/tensor_accessor_binary_ops.h"
#include "op-attrs/parallel_tensor_dim_degrees.h"
#include "op-attrs/parallel_tensor_dim_idx_t.h"
#include "op-attrs/parallel_tensor_shape.h"
#include "op-attrs/parallel_tensor_space_coordinate.h"
#include "op-attrs/parallel_tensor_space_delta.h"
#include "utils/containers/copy_with_modification.h"
#include "utils/containers/copy_with_ref_transformed.h"
#include "utils/containers/flatmap.h"
#include "utils/containers/foldl1.h"
#include "utils/containers/generate_map.h"
#include "utils/containers/get_only.h"
#include "utils/containers/is_subseteq_of.h"
#include "utils/containers/map_keys.h"
#include "utils/containers/map_keys_and_values.h"
#include "utils/containers/map_values.h"
#include "utils/containers/map_values2.h"
#include "utils/containers/require_all_same1.h"
#include "utils/containers/require_only_key.h"
#include "utils/containers/sorted_by.h"
#include "utils/containers/transform.h"
#include "utils/containers/values.h"
#include "utils/containers/zip_values_strict_with.h"
#include "utils/many_to_one/many_to_one_from_map.h"
#include "utils/nonnegative_int/num_elements.h"

namespace FlexFlow {

static std::map<TensorSlotName, GenericTensorAccessorR> get_inputs_for_binding(
    std::map<TensorSlotName, EmulatedParallelTensor> const &inputs,
    GenericOperatorShardBinding const &binding) {
  ASSERT(is_subseteq_of(keys(inputs), keys(binding.tensor_coords)));

  std::set<TensorSlotName> input_slots = keys(inputs);

  return generate_map(input_slots,
                      [&](TensorSlotName slot_name) -> GenericTensorAccessorR {
                        ParallelTensorSpaceCoordinate ptensor_coord =
                            binding.tensor_coords.at(slot_name);
                        EmulatedParallelTensor t = inputs.at(slot_name);

                        return t.at(ptensor_coord);
                      });
}

static std::map<TensorSlotName, GenericTensorAccessorR>
    apply_tensor_operation_to_binding(
        std::map<TensorSlotName, EmulatedParallelTensor> const &parallel_inputs,
        GenericOperatorShardBinding const &binding,
        std::function<std::map<TensorSlotName, GenericTensorAccessorR>(
            std::map<TensorSlotName, GenericTensorAccessorR> const &)> const
            &operation) {
  std::map<TensorSlotName, GenericTensorAccessorR> inputs =
      get_inputs_for_binding(parallel_inputs, binding);

  return operation(inputs);
}

static EmulatedParallelTensor reconstruct_parallel_tensor_for_slot(
    std::map<GenericOperatorShardBinding,
             std::map<TensorSlotName, GenericTensorAccessorR>> const
        &raw_outputs_for_bindings,
    TensorSlotName slot_name) {
  return EmulatedParallelTensor::from_piece_map(map_keys_and_values(
      raw_outputs_for_bindings,
      [&](GenericOperatorShardBinding const &b)
          -> ParallelTensorSpaceCoordinate {
        return b.tensor_coords.at(slot_name);
      },
      [&](std::map<TensorSlotName, GenericTensorAccessorR> const &raw_outputs)
          -> GenericTensorAccessorR { return raw_outputs.at(slot_name); }));
}

static std::map<TensorSlotName, EmulatedParallelTensor>
    reconstruct_parallel_tensors(
        std::map<GenericOperatorShardBinding,
                 std::map<TensorSlotName, GenericTensorAccessorR>> const
            &raw_outputs_for_bindings) {
  std::set<TensorSlotName> output_slots = require_all_same1(transform(
      values(raw_outputs_for_bindings),
      [&](std::map<TensorSlotName, GenericTensorAccessorR> const &raw_outputs)
          -> std::set<TensorSlotName> { return keys(raw_outputs); }));

  return generate_map(output_slots,
                      [&](TensorSlotName slot_name) -> EmulatedParallelTensor {
                        return reconstruct_parallel_tensor_for_slot(
                            raw_outputs_for_bindings, slot_name);
                      });
}

std::function<std::map<TensorSlotName, EmulatedParallelTensor>(
    std::map<TensorSlotName, EmulatedParallelTensor> const &)>
    parallelize_standard_tensor_operation(
        StandardOperatorShardSignatureInstance const &shard_signature_instance,
        std::function<std::map<TensorSlotName, GenericTensorAccessorR>(
            std::map<TensorSlotName, GenericTensorAccessorR> const &)> const
            &operation) {
  return [=](std::map<TensorSlotName, EmulatedParallelTensor> const &inputs)
             -> std::map<TensorSlotName, EmulatedParallelTensor> {
    std::map<GenericOperatorShardBinding,
             std::map<TensorSlotName, GenericTensorAccessorR>>
        raw_outputs_for_bindings = generate_map(
            shard_signature_instance.get_shard_bindings(),
            [&](GenericOperatorShardBinding const &b)
                -> std::map<TensorSlotName, GenericTensorAccessorR> {
              return apply_tensor_operation_to_binding(inputs, b, operation);
            });

    return reconstruct_parallel_tensors(raw_outputs_for_bindings);
  };
}

std::function<EmulatedParallelTensor(EmulatedParallelTensor const &)>
    parallelize_expansive_parallel_tensor_operation(
        ExpansiveParallelismOperatorShardSignatureInstance const
            &shard_signature_instance,
        std::function<EmulatedParallelTensor(
            GenericTensorAccessorR const &)> const &operation) {
  return [=](EmulatedParallelTensor const &input) -> EmulatedParallelTensor {
    std::map<ParallelTensorSpaceCoordinate, EmulatedParallelTensor>
        raw_outputs_by_input_coord = map_values2(
            shard_signature_instance.get_coord_relation().l_to_r(),
            [&](ParallelTensorSpaceCoordinate const &in_coord,
                nonempty_set<ParallelTensorSpaceCoordinate> const &out_coords)
                -> EmulatedParallelTensor {
              GenericTensorAccessorR input_shard = input.at(in_coord);

              return operation(input_shard);
            });

    auto compute_offset = [&](ParallelTensorSpaceCoordinate const &lhs,
                              ParallelTensorSpaceCoordinate const &rhs)
        -> std::map<parallel_tensor_dim_idx_t, nonnegative_int> {
      return map_values((lhs - rhs).as_map(), [&](int x) -> nonnegative_int {
        return nonnegative_int{x};
      });
    };

    return EmulatedParallelTensor::from_piece_map(flatmap(
        raw_outputs_by_input_coord,
        [&](ParallelTensorSpaceCoordinate const &input_coord,
            EmulatedParallelTensor const &output)
            -> std::map<ParallelTensorSpaceCoordinate, GenericTensorAccessorR> {
          nonempty_set<ParallelTensorSpaceCoordinate> signature_output_coords =
              shard_signature_instance.get_coord_relation().at_l(input_coord);

          ParallelTensorSpaceCoordinateInterval
              signature_output_coord_interval = assert_unwrap(
                  parallel_tensor_space_coordinate_interval_equivalent_to_nonempty_coord_set(
                      signature_output_coords));

          ParallelTensorDimDegrees output_degrees =
              get_parallel_degrees(output.get_shape());

          ParallelTensorSpaceCoordinateInterval output_degrees_coord_interval =
              parallel_tensor_space_coordinate_interval_from_from_dim_degrees(
                  output_degrees);

          ASSERT(signature_output_coord_interval.get_shape() ==
                 output_degrees_coord_interval.get_shape());

          std::map<parallel_tensor_dim_idx_t, nonnegative_int>
              lower_bound_offset = compute_offset(
                  signature_output_coord_interval.get_inclusive_lower_bound(),
                  output_degrees_coord_interval.get_inclusive_lower_bound());

          std::map<parallel_tensor_dim_idx_t, nonnegative_int>
              upper_bound_offset = compute_offset(
                  signature_output_coord_interval.get_inclusive_upper_bound(),
                  output_degrees_coord_interval.get_inclusive_upper_bound());

          ParallelTensorSpaceDelta<nonnegative_int> offset =
              ParallelTensorSpaceDelta<nonnegative_int>::from_map(
                  require_same(lower_bound_offset, upper_bound_offset));

          return map_keys(
              output.get_piece_map(),
              [&](ParallelTensorSpaceCoordinate const &c)
                  -> ParallelTensorSpaceCoordinate { return c + offset; });
        }));
  };
}

std::function<EmulatedParallelTensor(EmulatedParallelTensor const &)>
    parallelize_contractive_parallel_tensor_operation(
        ContractiveParallelismOperatorShardSignatureInstance const
            &shard_signature_instance,
        std::function<GenericTensorAccessorR(
            EmulatedParallelTensor const &)> const &operation) {
  return [=](EmulatedParallelTensor const &input) -> EmulatedParallelTensor {
    std::set<ParallelTensorSpaceCoordinate> output_coords =
        get_parallel_tensor_space_coordinates(
            shard_signature_instance.output_dim_degrees());

    EmulatedParallelTensor output = EmulatedParallelTensor::from_piece_map(
        /*piece_map=*/generate_map(
            output_coords,
            [&](ParallelTensorSpaceCoordinate const &output_coord)
                -> GenericTensorAccessorR {
              nonempty_set<ParallelTensorSpaceCoordinate>
                  input_coords_for_output_coord =
                      shard_signature_instance.get_coord_relation().at_r(
                          output_coord);

              ParallelTensorSpaceCoordinateInterval
                  input_interval_for_output_coord = assert_unwrap(
                      parallel_tensor_space_coordinate_interval_equivalent_to_nonempty_coord_set(
                          input_coords_for_output_coord));

              EmulatedParallelTensor sub_input_for_output_coord =
                  input.restricted_to(input_interval_for_output_coord);

              return operation(sub_input_for_output_coord);
            }));

    return output;
  };
}

EmulatedParallelTensor fold_parallel_tensor_dimension(
    EmulatedParallelTensor const &input,
    parallel_tensor_dim_idx_t const &dim_idx,
    std::optional<positive_int> const &degree,
    std::function<
        GenericTensorAccessorR(GenericTensorAccessorR const &lhs,
                               GenericTensorAccessorR const &rhs)> const &f) {

  ParallelTensorDimDegrees input_dim_degrees =
      emulated_parallel_tensor_get_dim_degrees(input);

  positive_int resolved_degree = degree.value_or(
      get_degree_for_parallel_tensor_dim_idx(input_dim_degrees, dim_idx));

  ParallelTensorDimDegrees output_dim_degrees = copy_with_ref_transformed(
      input_dim_degrees,
      [&](ParallelTensorDimDegrees &d) -> positive_int & {
        return get_degree_for_parallel_tensor_dim_idx(d, dim_idx);
      },
      [&](positive_int output_degree) -> positive_int {
        return positive_int{output_degree / resolved_degree};
      });

  std::set<ParallelTensorSpaceCoordinate> input_coords = input.get_coord_set();

  std::map<ParallelTensorSpaceCoordinate, ParallelTensorSpaceCoordinate>
      input_coord_to_output_coord_map = generate_map(
          input_coords,
          [&](ParallelTensorSpaceCoordinate const &input_coord)
              -> ParallelTensorSpaceCoordinate {
            return copy_with_modification(
                input_coord, [&](ParallelTensorSpaceCoordinate &output_coord) {
                  ptensor_coord_component_for_ptensor_dim_idx(
                      output_coord, dim_idx) /= resolved_degree;
                });
          });

  ManyToOne<ParallelTensorSpaceCoordinate, ParallelTensorSpaceCoordinate>
      input_coords_to_output_coord =
          many_to_one_from_map(input_coord_to_output_coord_map);

  if (resolved_degree == 1) {
    return input;
  }

  std::map<ParallelTensorSpaceCoordinate, GenericTensorAccessorR>
      result_shards = map_values(
          input_coords_to_output_coord.r_to_l(),
          [&](nonempty_set<ParallelTensorSpaceCoordinate> const
                  &for_single_output_coord) -> GenericTensorAccessorR {
            std::vector<ParallelTensorSpaceCoordinate> ordered_input_coords =
                sorted_by(
                    for_single_output_coord,
                    [&](ParallelTensorSpaceCoordinate const &lhs,
                        ParallelTensorSpaceCoordinate const &rhs) -> bool {
                      nonnegative_int lhs_value =
                          ptensor_coord_component_for_ptensor_dim_idx(lhs,
                                                                      dim_idx);

                      nonnegative_int rhs_value =
                          ptensor_coord_component_for_ptensor_dim_idx(rhs,
                                                                      dim_idx);

                      return lhs < rhs;
                    });

            std::vector<GenericTensorAccessorR> input_shards = transform(
                ordered_input_coords,
                [&](ParallelTensorSpaceCoordinate const &c)
                    -> GenericTensorAccessorR { return input.at(c); });

            return foldl1(input_shards, f);
          });

  return EmulatedParallelTensor::from_piece_map(result_shards);
}

EmulatedParallelTensor
    perform_parallel_tensor_reduction(EmulatedParallelTensor const &ptensor,
                                      int_ge_two degree,
                                      Allocator &allocator) {
  return fold_parallel_tensor_dimension(
      ptensor,
      sum_dim_idx(),
      /*degree=*/degree.positive_int_from_int_ge_two(),
      [&](GenericTensorAccessorR const &lhs,
          GenericTensorAccessorR const &rhs) -> GenericTensorAccessorR {
        return read_only_accessor_from_write_accessor(
            tensor_accessor_elementwise_add(lhs, rhs, allocator));
      });
}

EmulatedParallelTensor
    perform_parallel_tensor_discard_copy(EmulatedParallelTensor const &ptensor,
                                         int_ge_two degree) {
  return fold_parallel_tensor_dimension(
      ptensor,
      discard_copy_dim_idx(),
      /*degree=*/degree.positive_int_from_int_ge_two(),
      [&](GenericTensorAccessorR const &lhs,
          GenericTensorAccessorR const &rhs) -> GenericTensorAccessorR {
        ASSERT(accessors_are_equal(lhs, rhs),
               fmt::format("lhs:\n{}\nrhs:\n{}\n",
                           format_accessor_r_contents(lhs),
                           format_accessor_r_contents(rhs)));
        return lhs;
      });
}

EmulatedParallelTensor
    perform_parallel_tensor_combination(EmulatedParallelTensor const &ptensor,
                                        ff_dim_t dim_idx,
                                        int_ge_two degree,
                                        Allocator &allocator) {
  return fold_parallel_tensor_dimension(
      ptensor,
      shard_dim_idx(dim_idx),
      /*degree=*/degree.positive_int_from_int_ge_two(),
      [&](GenericTensorAccessorR const &lhs,
          GenericTensorAccessorR const &rhs) -> GenericTensorAccessorR {
        return tensor_accessor_binary_concat(lhs, rhs, dim_idx, allocator);
      });
}

static EmulatedParallelTensor unparallelize_parallel_tensor_in_dimension(
    EmulatedParallelTensor const &ptensor,
    parallel_tensor_dim_idx_t dim_idx,
    int_ge_two degree,
    Allocator &allocator) {
  if (dim_idx == sum_dim_idx()) {
    return perform_parallel_tensor_reduction(ptensor, degree, allocator);
  } else if (dim_idx == discard_copy_dim_idx()) {
    return perform_parallel_tensor_discard_copy(ptensor, degree);
  } else {
    return perform_parallel_tensor_combination(
        ptensor, dim_idx.require_shard_dim(), degree, allocator);
  }
}

GenericTensorAccessorR
    unparallelize_parallel_tensor(EmulatedParallelTensor const &ptensor,
                                  Allocator &allocator) {
  ParallelTensorDimDegrees target = trivial_degrees_for_tensor_dims(
      get_piece_shape(ptensor.get_shape()).dims);

  EmulatedParallelTensor result =
      unparallelize_parallel_tensor_to_degrees(ptensor, target, allocator);

  return get_only(values(result.get_piece_map()));
}

EmulatedParallelTensor unparallelize_parallel_tensor_to_degrees(
    EmulatedParallelTensor const &input,
    ParallelTensorDimDegrees const &target,
    Allocator &allocator) {
  std::map<parallel_tensor_dim_idx_t, positive_int> degrees =
      zip_values_strict_with(get_parallel_tensor_degree_map(
                                 get_parallel_degrees(input.get_shape())),
                             get_parallel_tensor_degree_map(target),
                             [&](positive_int input_degree,
                                 positive_int target_degree) -> positive_int {
                               ASSERT(input_degree % target_degree == 0);
                               return positive_int{input_degree /
                                                   target_degree};
                             });

  EmulatedParallelTensor result = input;
  for (auto const &[dim_idx, degree] : degrees) {
    if (degree >= 2) {
      result = unparallelize_parallel_tensor_in_dimension(
          result, dim_idx, int_ge_two{degree}, allocator);
    }
  }

  return result;
}

bool lhs_is_approximately_unparallelizable_to_rhs(
    EmulatedParallelTensor const &lhs, EmulatedParallelTensor const &rhs) {
  Allocator allocator = create_local_cpu_memory_allocator();

  EmulatedParallelTensor unpared_lhs = unparallelize_parallel_tensor_to_degrees(
      lhs, get_parallel_degrees(rhs.get_shape()), allocator);

  return emulated_parallel_tensors_are_approximately_equal(unpared_lhs, rhs);
}

} // namespace FlexFlow
