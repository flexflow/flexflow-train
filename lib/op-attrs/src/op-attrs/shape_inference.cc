#include "op-attrs/shape_inference.h"
#include "op-attrs/degree_inference.h"
#include "op-attrs/get_incoming_tensor_roles.h"
#include "op-attrs/ops/attention.h"
#include "op-attrs/ops/batch_matmul.h"
#include "op-attrs/ops/batch_norm.h"
#include "op-attrs/ops/broadcast.h"
#include "op-attrs/ops/cast.h"
#include "op-attrs/ops/combine.h"
#include "op-attrs/ops/concat.h"
#include "op-attrs/ops/conv_2d.h"
#include "op-attrs/ops/dropout.h"
#include "op-attrs/ops/element_binary.h"
#include "op-attrs/ops/element_unary.h"
#include "op-attrs/ops/embedding.h"
#include "op-attrs/ops/flat.h"
#include "op-attrs/ops/gather.h"
#include "op-attrs/ops/input.h"
#include "op-attrs/ops/layer_norm.h"
#include "op-attrs/ops/linear.h"
#include "op-attrs/ops/noop.h"
#include "op-attrs/ops/pool_2d.h"
#include "op-attrs/ops/reduce.h"
#include "op-attrs/ops/reduction.h"
#include "op-attrs/ops/repartition.h"
#include "op-attrs/ops/replicate.h"
#include "op-attrs/ops/reshape.h"
#include "op-attrs/ops/reverse.h"
#include "op-attrs/ops/softmax.h"
#include "op-attrs/ops/split.h"
#include "op-attrs/ops/topk.h"
#include "op-attrs/ops/transpose.h"
#include "op-attrs/ops/upsample.h"
#include "op-attrs/ops/weight.h"
#include "op-attrs/parallel_tensor_shape.h"
#include "op-attrs/tensor_slot_name.h"
#include "utils/containers/filter_keys.h"
#include "utils/containers/get_only.h"
#include "utils/containers/map_values.h"
#include "utils/containers/require_only_key.h"
#include "utils/containers/require_three_keys.h"
#include "utils/containers/require_two_keys.h"
#include "utils/containers/slice.h"
#include "utils/containers/try_at.h"
#include "utils/containers/zip_strict.h"
#include "utils/containers/zip_values_strict_with.h"
#include "utils/not_implemented.h"
#include "utils/overload.h"

namespace FlexFlow {

template <typename T>
static std::vector<T>
    require_only_slots_sequence(std::map<TensorSlotName, T> const &v,
                                std::vector<TensorSlotName> const &slots) {
  nonnegative_int v_num_slots = num_elements(v);
  ASSERT(v_num_slots <= slots.size());

  std::vector<TensorSlotName> expected_slots =
      slice(slots, 0, v_num_slots.unwrap_nonnegative());

  ASSERT(set_of(expected_slots) == keys(v));

  return transform(expected_slots, [&](TensorSlotName const &slot_name) {
    return v.at(slot_name);
  });
};

std::map<TensorSlotName, TensorShape> infer_output_shapes(
    PCGOperatorAttrs const &op_attrs,
    std::map<TensorSlotName, TensorShape> const &incoming_shapes) {
  ASSERT(keys(incoming_shapes) == keys(get_incoming_tensor_roles(op_attrs)));

  return op_attrs.visit<std::map<TensorSlotName, TensorShape>>(overload{
      [&](BatchMatmulAttrs const &attrs)
          -> std::map<TensorSlotName, TensorShape> {
        auto [lhs, rhs] = require_two_keys(incoming_shapes,
                                           TensorSlotName::LHS_INPUT,
                                           TensorSlotName::RHS_INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                batch_matmul_get_output_shape(attrs, lhs, rhs),
            },
        };
      },
      [&](BatchNormAttrs const &attrs)
          -> std::map<TensorSlotName, TensorShape> {
        TensorShape input = incoming_shapes.at(TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                batch_norm_get_output_shape(attrs, input),
            },
        };
      },
      [&](BroadcastAttrs const &attrs)
          -> std::map<TensorSlotName, TensorShape> {
        TensorShape input =
            require_only_key(incoming_shapes, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                broadcast_get_output_shape(attrs, input),
            },
        };
      },
      [&](CastAttrs const &attrs) -> std::map<TensorSlotName, TensorShape> {
        TensorShape input =
            require_only_key(incoming_shapes, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                cast_get_output_shape(attrs, input),
            },
        };
      },
      [&](CombineAttrs const &attrs) -> std::map<TensorSlotName, TensorShape> {
        TensorShape input_shape =
            require_only_key(incoming_shapes, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                input_shape,
            },
        };
      },
      [&](ConcatAttrs const &attrs) -> std::map<TensorSlotName, TensorShape> {
        std::vector<TensorShape> inputs = require_only_slots_sequence(
            incoming_shapes, get_variadic_inputs_slot_name_sequence());

        return {
            {
                TensorSlotName::OUTPUT,
                concat_get_output_shape(attrs, inputs),
            },
        };
      },
      [&](Conv2DAttrs const &attrs) -> std::map<TensorSlotName, TensorShape> {
        TensorShape input = incoming_shapes.at(TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                conv2d_get_output_shape(attrs, input),
            },
        };
      },
      [&](DropoutAttrs const &attrs) -> std::map<TensorSlotName, TensorShape> {
        TensorShape input =
            require_only_key(incoming_shapes, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                dropout_get_output_shape(attrs, input),
            },
        };
      },
      [&](ElementBinaryAttrs const &attrs)
          -> std::map<TensorSlotName, TensorShape> {
        auto [lhs, rhs] = require_two_keys(incoming_shapes,
                                           TensorSlotName::LHS_INPUT,
                                           TensorSlotName::RHS_INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                element_binary_get_output_shape(attrs, lhs, rhs),
            },
        };
      },
      [&](ElementUnaryAttrs const &attrs)
          -> std::map<TensorSlotName, TensorShape> {
        TensorShape input =
            require_only_key(incoming_shapes, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                element_unary_get_output_shape(attrs, input),
            },
        };
      },
      [&](EmbeddingAttrs const &attrs)
          -> std::map<TensorSlotName, TensorShape> {
        auto [input, weight] = require_two_keys(
            incoming_shapes, TensorSlotName::INPUT, TensorSlotName::WEIGHT);

        return {
            {
                TensorSlotName::OUTPUT,
                embedding_get_output_shape(attrs, input, weight),
            },
        };
      },
      [&](FlatAttrs const &attrs) -> std::map<TensorSlotName, TensorShape> {
        TensorShape input =
            require_only_key(incoming_shapes, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                flat_get_output_shape(attrs, input),
            },
        };
      },
      [&](GatherAttrs const &attrs) -> std::map<TensorSlotName, TensorShape> {
        auto [input, index] = require_two_keys(
            incoming_shapes, TensorSlotName::INPUT, TensorSlotName::INDEX);

        return {
            {
                TensorSlotName::OUTPUT,
                gather_get_output_shape(attrs, input, index),
            },
        };
      },
      [&](InputAttrs const &attrs) -> std::map<TensorSlotName, TensorShape> {
        ASSERT(incoming_shapes.size() == 0);

        return {
            {
                TensorSlotName::OUTPUT,
                input_get_output_shape(attrs),
            },
        };
      },
      [&](LayerNormAttrs const &attrs)
          -> std::map<TensorSlotName, TensorShape> {
        TensorShape input = incoming_shapes.at(TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                layer_norm_get_output_shape(attrs, input),
            },
        };
      },
      [&](LinearAttrs const &attrs) -> std::map<TensorSlotName, TensorShape> {
        TensorShape input_shape = incoming_shapes.at(TensorSlotName::INPUT);
        TensorShape projection_shape =
            incoming_shapes.at(TensorSlotName::WEIGHT);
        std::optional<TensorShape> bias_shape =
            try_at(incoming_shapes, TensorSlotName::BIAS);

        return {
            {
                TensorSlotName::OUTPUT,
                linear_get_output_shape(
                    attrs, input_shape, projection_shape, bias_shape),
            },
        };
      },
      [&](MultiHeadAttentionAttrs const &attrs)
          -> std::map<TensorSlotName, TensorShape> {
        TensorShape query = incoming_shapes.at(TensorSlotName::QUERY);
        TensorShape key = incoming_shapes.at(TensorSlotName::KEY);
        TensorShape value = incoming_shapes.at(TensorSlotName::VALUE);

        return {
            {
                TensorSlotName::OUTPUT,
                attention_get_output_shape(attrs, query, key, value),
            },
        };
      },
      [&](NoopAttrs const &attrs) -> std::map<TensorSlotName, TensorShape> {
        TensorShape input =
            require_only_key(incoming_shapes, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                noop_get_output_shape(attrs, input),
            },
        };
      },
      [&](Pool2DAttrs const &attrs) -> std::map<TensorSlotName, TensorShape> {
        TensorShape input =
            require_only_key(incoming_shapes, TensorSlotName::INPUT);

        return {
            {TensorSlotName::OUTPUT, pool2d_get_output_shape(attrs, input)},
        };
      },
      [&](ReduceAttrs const &attrs) -> std::map<TensorSlotName, TensorShape> {
        TensorShape input =
            require_only_key(incoming_shapes, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                reduce_get_output_shape(attrs, input),
            },
        };
      },
      [&](ReductionAttrs const &attrs)
          -> std::map<TensorSlotName, TensorShape> {
        TensorShape input_shape =
            require_only_key(incoming_shapes, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                input_shape,
            },
        };
      },
      [&](RepartitionAttrs const &attrs)
          -> std::map<TensorSlotName, TensorShape> {
        TensorShape input_shape =
            require_only_key(incoming_shapes, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                input_shape,
            },
        };
      },
      [&](ReplicateAttrs const &attrs)
          -> std::map<TensorSlotName, TensorShape> {
        TensorShape input_shape =
            require_only_key(incoming_shapes, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                input_shape,
            },
        };
      },
      [&](ReshapeAttrs const &attrs) -> std::map<TensorSlotName, TensorShape> {
        TensorShape input =
            require_only_key(incoming_shapes, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                reshape_get_output_shape(attrs, input),
            },
        };
      },
      [&](ReverseAttrs const &attrs) -> std::map<TensorSlotName, TensorShape> {
        TensorShape input =
            require_only_key(incoming_shapes, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                reverse_get_output_shape(attrs, input),
            },
        };
      },
      [&](SplitAttrs const &attrs) -> std::map<TensorSlotName, TensorShape> {
        TensorShape input =
            require_only_key(incoming_shapes, TensorSlotName::INPUT);

        std::vector<TensorShape> output_shapes =
            split_get_output_shapes(attrs, input);
        std::vector<TensorSlotName> output_slots = slice(
            get_variadic_outputs_slot_name_sequence(), 0, attrs.splits.size());

        return map_from_pairs(zip_strict(output_slots, output_shapes));
      },
      [&](SoftmaxAttrs const &attrs) -> std::map<TensorSlotName, TensorShape> {
        TensorShape input =
            require_only_key(incoming_shapes, TensorSlotName::INPUT);

        return {
            {TensorSlotName::OUTPUT, softmax_get_output_shape(attrs, input)},
        };
      },
      [&](TopKAttrs const &attrs) -> std::map<TensorSlotName, TensorShape> {
        TensorShape input =
            require_only_key(incoming_shapes, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                topk_get_output_shape(attrs, input),
            },
        };
      },
      [&](TransposeAttrs const &attrs)
          -> std::map<TensorSlotName, TensorShape> {
        TensorShape input =
            require_only_key(incoming_shapes, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                transpose_get_output_shape(attrs, input),
            },
        };
      },
      [&](UpsampleAttrs const &attrs) -> std::map<TensorSlotName, TensorShape> {
        TensorShape input =
            require_only_key(incoming_shapes, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                upsample_get_output_shape(attrs, input),
            },
        };
      },
      [&](WeightAttrs const &attrs) -> std::map<TensorSlotName, TensorShape> {
        ASSERT(incoming_shapes.size() == 0);

        return {
            {
                TensorSlotName::OUTPUT,
                weight_get_output_shape(attrs),
            },
        };
      },
  });
}

std::map<TensorSlotName, ParallelTensorShape> infer_output_parallel_shapes(
    PCGOperatorAttrs const &attrs,
    std::map<TensorSlotName, ParallelTensorShape> const &incoming_shapes) {
  std::map<TensorSlotName, TensorShape> incoming_reduced_shapes =
      map_values(incoming_shapes, get_reduced_shape);

  std::map<TensorSlotName, TensorShape> output_reduced_shapes =
      infer_output_shapes(attrs, incoming_reduced_shapes);

  std::map<TensorSlotName, IncomingTensorRole> incoming_tensor_roles =
      get_incoming_tensor_roles(attrs);

  std::map<TensorSlotName, ParallelTensorShape> input_shapes =
      filter_keys(incoming_shapes, [&](TensorSlotName slot_name) -> bool {
        return incoming_tensor_roles.at(slot_name) == IncomingTensorRole::INPUT;
      });

  std::map<TensorSlotName, ParallelTensorDimDegrees> input_degrees =
      map_values(input_shapes, get_parallel_degrees);

  std::map<TensorSlotName, ParallelTensorDimDegrees> output_degrees =
      infer_output_degrees(attrs, input_degrees);

  return zip_values_strict_with(
      output_degrees,
      output_reduced_shapes,
      parallel_tensor_shape_from_dim_degrees_and_reduced_shape);
}

} // namespace FlexFlow
