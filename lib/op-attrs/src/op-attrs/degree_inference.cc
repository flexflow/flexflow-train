#include "op-attrs/degree_inference.h"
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
#include "op-attrs/tensor_slot_name.h"
#include "utils/containers/require_only_key.h"
#include "utils/containers/require_three_keys.h"
#include "utils/containers/require_two_keys.h"
#include "utils/containers/slice.h"
#include "utils/containers/zip_strict.h"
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

std::map<TensorSlotName, ParallelTensorDimDegrees> infer_output_degrees(
    PCGOperatorAttrs const &op_attrs,
    std::map<TensorSlotName, ParallelTensorDimDegrees> const &input_degrees) {
  return op_attrs.visit<
      std::map<TensorSlotName, ParallelTensorDimDegrees>>(overload{
      [&](BatchMatmulAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        auto [lhs, rhs] = require_two_keys(input_degrees,
                                           TensorSlotName::LHS_INPUT,
                                           TensorSlotName::RHS_INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                batch_matmul_get_output_parallel_dim_degrees(attrs, lhs, rhs),
            },
        };
      },
      [&](BatchNormAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ParallelTensorDimDegrees input =
            require_only_key(input_degrees, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                batch_norm_get_output_parallel_dim_degrees(attrs, input),
            },
        };
      },
      [&](BroadcastAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ParallelTensorDimDegrees input =
            require_only_key(input_degrees, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                broadcast_get_output_parallel_dim_degrees(attrs, input),
            },
        };
      },
      [&](CastAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ParallelTensorDimDegrees input =
            require_only_key(input_degrees, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                cast_get_output_parallel_dim_degrees(attrs, input),
            },
        };
      },
      [&](CombineAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ParallelTensorDimDegrees input =
            require_only_key(input_degrees, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                combine_get_output_parallel_dim_degrees(attrs, input),
            },
        };
      },
      [&](ConcatAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        std::vector<ParallelTensorDimDegrees> inputs =
            require_only_slots_sequence(
                input_degrees, get_variadic_inputs_slot_name_sequence());

        return {
            {
                TensorSlotName::OUTPUT,
                concat_get_output_parallel_dim_degrees(attrs, inputs),
            },
        };
      },
      [&](Conv2DAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ParallelTensorDimDegrees input =
            require_only_key(input_degrees, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                conv2d_get_output_parallel_dim_degrees(attrs, input),
            },
        };
      },
      [&](DropoutAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ParallelTensorDimDegrees input =
            require_only_key(input_degrees, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                dropout_get_output_parallel_dim_degrees(attrs, input),
            },
        };
      },
      [&](ElementBinaryAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        auto [lhs, rhs] = require_two_keys(input_degrees,
                                           TensorSlotName::LHS_INPUT,
                                           TensorSlotName::RHS_INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                element_binary_get_output_parallel_dim_degrees(attrs, lhs, rhs),
            },
        };
      },
      [&](ElementUnaryAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ParallelTensorDimDegrees input =
            require_only_key(input_degrees, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                element_unary_get_output_parallel_dim_degrees(attrs, input),
            },
        };
      },
      [&](EmbeddingAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ParallelTensorDimDegrees input =
            require_only_key(input_degrees, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                embedding_get_output_parallel_dim_degrees(attrs, input),
            },
        };
      },
      [&](FlatAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ParallelTensorDimDegrees input =
            require_only_key(input_degrees, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                flat_get_output_parallel_dim_degrees(attrs, input),
            },
        };
      },
      [&](GatherAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        auto [input, index] = require_two_keys(
            input_degrees, TensorSlotName::INPUT, TensorSlotName::INDEX);

        return {
            {
                TensorSlotName::OUTPUT,
                gather_get_output_parallel_dim_degrees(attrs, input, index),
            },
        };
      },
      [&](InputAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ASSERT(input_degrees.size() == 0);

        return {
            {
                TensorSlotName::OUTPUT,
                input_get_output_parallel_dim_degrees(attrs),
            },
        };
      },
      [&](LayerNormAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ParallelTensorDimDegrees input =
            require_only_key(input_degrees, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                layer_norm_get_output_parallel_dim_degrees(attrs, input),
            },
        };
      },
      [&](LinearAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ParallelTensorDimDegrees input =
            require_only_key(input_degrees, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                linear_get_output_parallel_dim_degrees(attrs, input),
            },
        };
      },
      [&](MultiHeadAttentionAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        auto [query, key, value] = require_three_keys(input_degrees,
                                                      TensorSlotName::QUERY,
                                                      TensorSlotName::KEY,
                                                      TensorSlotName::VALUE);

        return {
            {
                TensorSlotName::OUTPUT,
                attention_get_output_parallel_dim_degrees(
                    attrs, query, key, value),
            },
        };
      },
      [&](NoopAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ParallelTensorDimDegrees input =
            require_only_key(input_degrees, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                noop_get_output_parallel_dim_degrees(attrs, input),
            },
        };
      },
      [&](Pool2DAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ParallelTensorDimDegrees input =
            require_only_key(input_degrees, TensorSlotName::INPUT);

        return {
            {TensorSlotName::OUTPUT,
             pool2d_get_output_parallel_dim_degrees(attrs, input)},
        };
      },
      [&](ReduceAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ParallelTensorDimDegrees input =
            require_only_key(input_degrees, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                reduce_get_output_parallel_dim_degrees(attrs, input),
            },
        };
      },
      [&](ReductionAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ParallelTensorDimDegrees input =
            require_only_key(input_degrees, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                reduction_get_output_parallel_dim_degrees(attrs, input),
            },
        };
      },
      [&](RepartitionAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ParallelTensorDimDegrees input =
            require_only_key(input_degrees, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                repartition_get_output_parallel_dim_degrees(attrs, input),
            },
        };
      },
      [&](ReplicateAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ParallelTensorDimDegrees input =
            require_only_key(input_degrees, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                replicate_get_output_parallel_dim_degrees(attrs, input),
            },
        };
      },
      [&](ReshapeAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ParallelTensorDimDegrees input =
            require_only_key(input_degrees, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                reshape_get_output_parallel_dim_degrees(attrs, input),
            },
        };
      },
      [&](ReverseAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ParallelTensorDimDegrees input =
            require_only_key(input_degrees, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                reverse_get_output_parallel_dim_degrees(attrs, input),
            },
        };
      },
      [&](SplitAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ParallelTensorDimDegrees input =
            require_only_key(input_degrees, TensorSlotName::INPUT);

        std::vector<ParallelTensorDimDegrees> output_degrees =
            split_get_output_parallel_dim_degrees(attrs, input);
        std::vector<TensorSlotName> output_slots = slice(
            get_variadic_outputs_slot_name_sequence(), 0, attrs.splits.size());

        return map_from_pairs(zip_strict(output_slots, output_degrees));
      },
      [&](SoftmaxAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ParallelTensorDimDegrees input =
            require_only_key(input_degrees, TensorSlotName::INPUT);

        return {
            {TensorSlotName::OUTPUT,
             softmax_get_output_parallel_dim_degrees(attrs, input)},
        };
      },
      [&](TopKAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ParallelTensorDimDegrees input =
            require_only_key(input_degrees, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                topk_get_output_parallel_dim_degrees(attrs, input),
            },
        };
      },
      [&](TransposeAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ParallelTensorDimDegrees input =
            require_only_key(input_degrees, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                transpose_get_output_parallel_dim_degrees(attrs, input),
            },
        };
      },
      [&](UpsampleAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ParallelTensorDimDegrees input =
            require_only_key(input_degrees, TensorSlotName::INPUT);

        return {
            {
                TensorSlotName::OUTPUT,
                upsample_get_output_parallel_dim_degrees(attrs, input),
            },
        };
      },
      [&](WeightAttrs const &attrs)
          -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
        ASSERT(input_degrees.size() == 0);

        return {
            {
                TensorSlotName::OUTPUT,
                weight_get_output_parallel_dim_degrees(attrs),
            },
        };
      },
  });
}

std::map<TensorSlotName, ParallelTensorDimDegrees> infer_weight_degrees(
    PCGOperatorAttrs const &op_attrs,
    std::map<TensorSlotName, ParallelTensorDimDegrees> const &input_degrees) {
  return op_attrs.visit<std::map<TensorSlotName, ParallelTensorDimDegrees>>(
      overload{
          [&](BatchMatmulAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            auto [lhs, rhs] = require_two_keys(input_degrees,
                                               TensorSlotName::LHS_INPUT,
                                               TensorSlotName::RHS_INPUT);

            return {};
          },
          [&](BatchNormAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ParallelTensorDimDegrees input =
                require_only_key(input_degrees, TensorSlotName::INPUT);

            return batch_norm_get_weight_parallel_dim_degrees(attrs, input);
          },
          [&](BroadcastAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ParallelTensorDimDegrees input =
                require_only_key(input_degrees, TensorSlotName::INPUT);

            return {};
          },
          [&](CastAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ParallelTensorDimDegrees input =
                require_only_key(input_degrees, TensorSlotName::INPUT);

            return {};
          },
          [&](CombineAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ParallelTensorDimDegrees input =
                require_only_key(input_degrees, TensorSlotName::INPUT);

            return {};
          },
          [&](ConcatAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            std::vector<ParallelTensorDimDegrees> inputs =
                require_only_slots_sequence(
                    input_degrees, get_variadic_inputs_slot_name_sequence());

            return {};
          },
          [&](Conv2DAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ParallelTensorDimDegrees input =
                require_only_key(input_degrees, TensorSlotName::INPUT);

            return conv2d_get_weights_parallel_dim_degrees(attrs, input);
          },
          [&](DropoutAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ParallelTensorDimDegrees input =
                require_only_key(input_degrees, TensorSlotName::INPUT);

            return {};
          },
          [&](ElementBinaryAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            auto [lhs, rhs] = require_two_keys(input_degrees,
                                               TensorSlotName::LHS_INPUT,
                                               TensorSlotName::RHS_INPUT);

            return {};
          },
          [&](ElementUnaryAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ParallelTensorDimDegrees input =
                require_only_key(input_degrees, TensorSlotName::INPUT);

            return {};
          },
          [&](EmbeddingAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ParallelTensorDimDegrees input =
                require_only_key(input_degrees, TensorSlotName::INPUT);

            return {
                {
                    TensorSlotName::WEIGHT,
                    embedding_get_weights_parallel_dim_degrees(attrs, input),
                },
            };
          },
          [&](FlatAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ParallelTensorDimDegrees input =
                require_only_key(input_degrees, TensorSlotName::INPUT);

            return {};
          },
          [&](GatherAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            auto [input, index] = require_two_keys(
                input_degrees, TensorSlotName::INPUT, TensorSlotName::INDEX);

            return {};
          },
          [&](InputAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ASSERT(input_degrees.size() == 0);

            return {};
          },
          [&](LayerNormAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ParallelTensorDimDegrees input =
                require_only_key(input_degrees, TensorSlotName::INPUT);

            return layer_norm_get_weight_parallel_dim_degrees(attrs, input);
          },
          [&](LinearAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ParallelTensorDimDegrees input =
                require_only_key(input_degrees, TensorSlotName::INPUT);

            return linear_get_weights_parallel_dim_degrees(attrs, input);
          },
          [&](MultiHeadAttentionAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            auto [query, key, value] =
                require_three_keys(input_degrees,
                                   TensorSlotName::QUERY,
                                   TensorSlotName::KEY,
                                   TensorSlotName::VALUE);

            return attention_get_weight_parallel_dim_degrees_map(
                attrs, query, key, value);
          },
          [&](NoopAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ParallelTensorDimDegrees input =
                require_only_key(input_degrees, TensorSlotName::INPUT);

            return {};
          },
          [&](Pool2DAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ParallelTensorDimDegrees input =
                require_only_key(input_degrees, TensorSlotName::INPUT);

            return {};
          },
          [&](ReduceAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ParallelTensorDimDegrees input =
                require_only_key(input_degrees, TensorSlotName::INPUT);

            return {};
          },
          [&](ReductionAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ParallelTensorDimDegrees input =
                require_only_key(input_degrees, TensorSlotName::INPUT);

            return {};
          },
          [&](RepartitionAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ParallelTensorDimDegrees input =
                require_only_key(input_degrees, TensorSlotName::INPUT);

            return {};
          },
          [&](ReplicateAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ParallelTensorDimDegrees input =
                require_only_key(input_degrees, TensorSlotName::INPUT);

            return {};
          },
          [&](ReshapeAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ParallelTensorDimDegrees input =
                require_only_key(input_degrees, TensorSlotName::INPUT);

            return {};
          },
          [&](ReverseAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ParallelTensorDimDegrees input =
                require_only_key(input_degrees, TensorSlotName::INPUT);

            return {};
          },
          [&](SplitAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ParallelTensorDimDegrees input =
                require_only_key(input_degrees, TensorSlotName::INPUT);

            return {};
          },
          [&](SoftmaxAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ParallelTensorDimDegrees input =
                require_only_key(input_degrees, TensorSlotName::INPUT);

            return {};
          },
          [&](TopKAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ParallelTensorDimDegrees input =
                require_only_key(input_degrees, TensorSlotName::INPUT);

            return {};
          },
          [&](TransposeAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ParallelTensorDimDegrees input =
                require_only_key(input_degrees, TensorSlotName::INPUT);

            return {};
          },
          [&](UpsampleAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ParallelTensorDimDegrees input =
                require_only_key(input_degrees, TensorSlotName::INPUT);

            return {};
          },
          [&](WeightAttrs const &attrs)
              -> std::map<TensorSlotName, ParallelTensorDimDegrees> {
            ASSERT(input_degrees.size() == 0);

            return {};
          },
      });
}

} // namespace FlexFlow
