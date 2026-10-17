#include "kernels/emulated_parallel_tensor/shard_signature_instance_is_valid.h"
#include "kernels/accessors_are_approximately_equal.h"
#include "kernels/emulated_parallel_tensor/emulated_parallel_tensor.h"
#include "kernels/emulated_parallel_tensor/parallel_tensor_reduction.h"
#include "kernels/local_cpu_allocator.h"
#include "op-attrs/get_incoming_tensor_roles.h"
#include "op-attrs/get_shard_signature_instance.h"
#include "op-attrs/parallel_tensor_shape.h"
#include "op-attrs/pcg_operator_attrs.h"
#include "op-attrs/shape_inference.h"
#include "op-attrs/standard_operator_shard_signature_instance.h"
#include "utils/containers/all_of.h"
#include "utils/containers/binary_merge_disjoint_maps.h"
#include "utils/containers/filter_keys.h"
#include "utils/containers/generate_map.h"
#include "utils/containers/keys.h"
#include "utils/containers/map_values.h"
#include "utils/containers/require_same.h"
#include "utils/containers/zip_values_strict_with.h"
#include <random>

namespace FlexFlow {

bool standard_operator_shard_signature_instance_is_valid(
    ComputationGraphOpAttrs const &attrs,
    std::map<TensorSlotName, ParallelTensorShape> const &incoming_shapes,
    std::function<std::map<TensorSlotName, GenericTensorAccessorR>(
        std::map<TensorSlotName, GenericTensorAccessorR> const &)> const
        &run_op,
    int seed) {
  Allocator cpu_allocator = create_local_cpu_memory_allocator();

  std::mt19937 gen(seed);

  std::map<TensorSlotName, int> incoming_seeds =
      generate_map(keys(incoming_shapes),
                   [&](TensorSlotName const &) -> int { return gen(); });

  std::map<TensorSlotName, ParallelTensorDimDegrees> incoming_degrees =
      map_values(
          incoming_shapes,
          [&](ParallelTensorShape const &shape) -> ParallelTensorDimDegrees {
            return get_parallel_degrees(shape);
          });

  std::map<TensorSlotName, IncomingTensorRole> incoming_tensor_roles =
      get_incoming_tensor_roles(attrs);

  std::map<TensorSlotName, ParallelTensorDimDegrees> input_degrees =
      filter_keys(incoming_degrees, [&](TensorSlotName slot_name) -> bool {
        return incoming_tensor_roles.at(slot_name) == IncomingTensorRole::INPUT;
      });

  StandardOperatorShardSignatureInstance shard_signature_instance =
      get_standard_operator_shard_signature_instance(attrs, input_degrees);

  {
    // TODO(@lockshaw): add additional checks for output shapes
    std::set<TensorSlotName> incoming_slot_names = keys(incoming_shapes);

    std::map<TensorSlotName, ParallelTensorDimDegrees> incoming_degrees =
        generate_map(incoming_slot_names,
                     [&](TensorSlotName slot_name) -> ParallelTensorDimDegrees {
                       return get_parallel_degrees(
                           incoming_shapes.at(slot_name));
                     });

    std::map<TensorSlotName, ParallelTensorDimDegrees>
        incoming_degrees_according_to_signature = generate_map(
            incoming_slot_names,
            [&](TensorSlotName slot_name) -> ParallelTensorDimDegrees {
              return parallel_tensor_space_for_standard_operator_shard_signature_instance_and_slot(
                  shard_signature_instance, slot_name);
            });

    ASSERT(
        incoming_degrees == incoming_degrees_according_to_signature,
        fmt::format(
            "incoming_degrees={}\nincoming_degrees_according_to_signature={}",
            incoming_degrees,
            incoming_degrees_according_to_signature));
  }

  std::map<TensorSlotName, EmulatedParallelTensor> incoming =
      zip_values_strict_with(incoming_shapes,
                             incoming_seeds,
                             [&](ParallelTensorShape const &shape,
                                 int seed) -> EmulatedParallelTensor {
                               return random_emulated_parallel_tensor_of_shape(
                                   shape, cpu_allocator, seed);
                             });

  auto unparallelize =
      [&](std::map<TensorSlotName, EmulatedParallelTensor> const
              &parallel_tensors)
      -> std::map<TensorSlotName, GenericTensorAccessorR> {
    return map_values(
        parallel_tensors,
        [&](EmulatedParallelTensor const &ptensor) -> GenericTensorAccessorR {
          return unparallelize_parallel_tensor(ptensor, cpu_allocator);
        });
  };

  std::map<TensorSlotName, GenericTensorAccessorR> op_then_unpar =
      unparallelize(parallelize_standard_tensor_operation(
          shard_signature_instance, run_op)(incoming));

  std::map<TensorSlotName, GenericTensorAccessorR> unpar_then_op =
      run_op(unparallelize(incoming));

  std::set<TensorSlotName> output_slots =
      require_same(keys(op_then_unpar), keys(unpar_then_op));

  return all_of(output_slots, [&](TensorSlotName output_slot_name) -> bool {
    GenericTensorAccessorR slot_op_then_unpar =
        op_then_unpar.at(output_slot_name);
    GenericTensorAccessorR slot_unpar_then_op =
        unpar_then_op.at(output_slot_name);

    return accessors_are_approximately_equal(slot_op_then_unpar,
                                             slot_unpar_then_op);
  });
}

bool expansive_parallelism_operator_shard_signature_instance_is_valid(
    ExpansiveParallelOpAttrs const &attrs,
    ParallelTensorShape const &input_shape,
    std::function<EmulatedParallelTensor(GenericTensorAccessorR const &)>
        run_op,
    int seed) {
  Allocator cpu_allocator = create_local_cpu_memory_allocator();

  EmulatedParallelTensor input = random_emulated_parallel_tensor_of_shape(
      input_shape, cpu_allocator, seed);

  ExpansiveParallelismOperatorShardSignatureInstance shard_signature_instance =
      get_expansive_parallelism_operator_shard_signature_instance(
          attrs, get_parallel_degrees(input_shape));

  std::function<EmulatedParallelTensor(EmulatedParallelTensor const &)>
      parallelized_op = parallelize_expansive_parallel_tensor_operation(
          shard_signature_instance, run_op);

  EmulatedParallelTensor parallelized_op_only = parallelized_op(input);
  EmulatedParallelTensor unpar_then_op =
      run_op(unparallelize_parallel_tensor(input, cpu_allocator));

  return lhs_is_approximately_unparallelizable_to_rhs(parallelized_op_only,
                                                      unpar_then_op);
}

bool contractive_parallelism_operator_shard_signature_instance_is_valid(
    ContractiveParallelOpAttrs const &attrs,
    ParallelTensorShape const &input_shape,
    std::function<GenericTensorAccessorR(EmulatedParallelTensor const &)>
        run_op,
    int seed) {
  Allocator cpu_allocator = create_local_cpu_memory_allocator();

  EmulatedParallelTensor input = random_emulated_parallel_tensor_of_shape(
      input_shape, cpu_allocator, seed);

  ContractiveParallelismOperatorShardSignatureInstance
      shard_signature_instance =
          get_contractive_parallelism_operator_shard_signature_instance(
              attrs, get_parallel_degrees(input_shape));

  std::function<EmulatedParallelTensor(EmulatedParallelTensor const &)>
      parallelized_op = parallelize_contractive_parallel_tensor_operation(
          shard_signature_instance, run_op);

  GenericTensorAccessorR op_then_unpar =
      unparallelize_parallel_tensor(parallelized_op(input), cpu_allocator);

  EmulatedParallelTensor unpared_input =
      unparallelize_parallel_tensor_to_degrees(
          input,
          shard_signature_instance.input_dim_degrees_for_single_output_piece(),
          cpu_allocator);
  GenericTensorAccessorR unpar_then_op = run_op(unpared_input);

  return accessors_are_approximately_equal(op_then_unpar, unpar_then_op);
}

} // namespace FlexFlow
