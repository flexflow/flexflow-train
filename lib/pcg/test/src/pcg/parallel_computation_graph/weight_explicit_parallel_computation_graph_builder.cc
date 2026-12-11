#include "pcg/parallel_computation_graph/weight_explicit_parallel_computation_graph_builder.h"
#include "op-attrs/initializer_attrs.h"
#include "pcg/parallel_computation_graph/parallel_computation_graph.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("WeightExplicitParallelComputationGraphBuilder::conv2d") {
    WeightExplicitParallelComputationGraphBuilder b;

    TensorShape input_shape = TensorShape{
        TensorDims{
            FFOrdered<positive_int>{
                10_p,
                16_p,
            },
        },
        DataType::FLOAT,
    };

    positive_int outDim = 14_p;

    TensorShape projection_shape = TensorShape{
        TensorDims{
            FFOrdered<positive_int>{
                outDim,
                16_p,
            },
        },
        DataType::FLOAT,
    };

    TensorShape bias_shape = TensorShape{
        TensorDims{
            FFOrdered<positive_int>{
                outDim,
            },
        },
        DataType::FLOAT,
    };

    std::string input_name = "input";
    std::string projection_name = "projection";
    std::string bias_name = "bias";
    std::string linear_name = "linear";

    parallel_tensor_guid_t t_input =
        b.create_input_tensor(input_shape, input_name);
    parallel_tensor_guid_t t_projection = b.create_weight_tensor(
        projection_shape, make_zero_initializer(), projection_name);
    parallel_tensor_guid_t t_bias =
        b.create_weight_tensor(bias_shape, make_zero_initializer(), bias_name);
    parallel_tensor_guid_t t_output = b.dense(t_input,
                                              /*projector=*/t_projection,
                                              /*bias=*/t_bias,
                                              /*activation=*/Activation::RELU,
                                              /*data_type=*/DataType::FLOAT,
                                              /*name=*/linear_name);

    parallel_layer_guid_t layer = get_source_layer(b.pcg, t_output);

    SUBCASE("incoming") {
      std::map<TensorSlotName, parallel_tensor_guid_t> result =
          get_incoming_tensors(b.pcg, layer);

      std::map<TensorSlotName, parallel_tensor_guid_t> correct = {
          {
              TensorSlotName::INPUT,
              t_input,
          },
          {
              TensorSlotName::WEIGHT,
              t_projection,
          },
          {
              TensorSlotName::BIAS,
              t_bias,
          },
      };

      CHECK(result == correct);
    }

    SUBCASE("outputs") {
      std::map<TensorSlotName, parallel_tensor_guid_t> result =
          get_outgoing_tensors(b.pcg, layer);

      std::map<TensorSlotName, parallel_tensor_guid_t> correct = {
          {
              TensorSlotName::OUTPUT,
              t_output,
          },
      };

      CHECK(result == correct);
    }
  }
}
