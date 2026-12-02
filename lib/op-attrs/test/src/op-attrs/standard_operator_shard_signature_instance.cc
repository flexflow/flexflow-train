#include "op-attrs/standard_operator_shard_signature_instance.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

static ParallelTensorSpaceCoordinate make_1d_pt_coord(
    int sum_component, int discard_copy_component, int dim0_component) {
  return ParallelTensorSpaceCoordinate{
      /*sum_component=*/nonnegative_int{sum_component},
      /*discard_copy_component=*/nonnegative_int{discard_copy_component},
      /*shard_components=*/
      FFOrdered<nonnegative_int>{
          nonnegative_int{dim0_component},
      },
  };
}

static ParallelTensorSpaceCoordinate
    make_2d_pt_coord(int sum_component,
                     int discard_copy_component,
                     int dim0_component,
                     int dim1_component) {
  return ParallelTensorSpaceCoordinate{
      /*sum_component=*/nonnegative_int{sum_component},
      /*discard_copy_component=*/nonnegative_int{discard_copy_component},
      /*shard_components=*/
      FFOrdered<nonnegative_int>{
          nonnegative_int{dim0_component},
          nonnegative_int{dim1_component},
      },
  };
}

static ParallelTensorSpaceCoordinate
    make_3d_pt_coord(int sum_component,
                     int discard_copy_component,
                     int dim0_component,
                     int dim1_component,
                     int dim2_component) {
  return ParallelTensorSpaceCoordinate{
      /*sum_component=*/nonnegative_int{sum_component},
      /*discard_copy_component=*/nonnegative_int{discard_copy_component},
      /*shard_components=*/
      FFOrdered<nonnegative_int>{
          nonnegative_int{dim0_component},
          nonnegative_int{dim1_component},
          nonnegative_int{dim2_component},
      },
  };
}

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("StandardOperatorShardSignatureInstance::from_binding_set") {

    auto two_slot_binding =
        [&](ParallelTensorSpaceCoordinate const &input_coord,
            ParallelTensorSpaceCoordinate const &output_coord)
        -> GenericOperatorShardBinding {
      return GenericOperatorShardBinding{
          std::map<TensorSlotName, ParallelTensorSpaceCoordinate>{
              {
                  TensorSlotName::INPUT,
                  input_coord,
              },
              {
                  TensorSlotName::OUTPUT,
                  output_coord,
              },
          }};
    };

    auto four_slot_binding =
        [&](ParallelTensorSpaceCoordinate const &input_coord,
            ParallelTensorSpaceCoordinate const &input2_coord,
            ParallelTensorSpaceCoordinate const &output_coord,
            ParallelTensorSpaceCoordinate const &output2_coord)
        -> GenericOperatorShardBinding {
      return GenericOperatorShardBinding{
          std::map<TensorSlotName, ParallelTensorSpaceCoordinate>{
              {
                  TensorSlotName::INPUT,
                  input_coord,
              },
              {
                  TensorSlotName::WEIGHT,
                  input2_coord,
              },
              {
                  TensorSlotName::OUTPUT_01,
                  output_coord,
              },
              {
                  TensorSlotName::OUTPUT_02,
                  output2_coord,
              },
          }};
    };

    SUBCASE("input ptensor space is not orthotopic") {
      std::set<GenericOperatorShardBinding> input = {
          two_slot_binding(make_1d_pt_coord(0, 0, 0),
                           make_1d_pt_coord(0, 0, 0)),
          two_slot_binding(make_1d_pt_coord(0, 0, 1),
                           make_1d_pt_coord(0, 0, 0)),
          two_slot_binding(make_1d_pt_coord(0, 1, 0),
                           make_1d_pt_coord(0, 1, 0)),
      };

      CHECK_THROWS(
          StandardOperatorShardSignatureInstance::from_binding_set(input));
    }

    SUBCASE("output ptensor space is not orthotopic") {
      std::set<GenericOperatorShardBinding> input = {
          two_slot_binding(make_1d_pt_coord(0, 0, 0),
                           make_1d_pt_coord(0, 0, 0)),
          two_slot_binding(make_1d_pt_coord(0, 0, 0),
                           make_1d_pt_coord(0, 0, 1)),
          two_slot_binding(make_1d_pt_coord(0, 1, 0),
                           make_1d_pt_coord(0, 1, 0)),
      };

      CHECK_THROWS(
          StandardOperatorShardSignatureInstance::from_binding_set(input));
    }

    SUBCASE("coord relation is fully bi-unique") {
      std::set<GenericOperatorShardBinding> input = {
          four_slot_binding(make_1d_pt_coord(0, 0, 0),
                            make_2d_pt_coord(0, 0, 0, 0),
                            make_1d_pt_coord(0, 0, 0),
                            make_3d_pt_coord(0, 0, 0, 0, 0)),
          four_slot_binding(make_1d_pt_coord(0, 0, 1),
                            make_2d_pt_coord(0, 0, 0, 1),
                            make_1d_pt_coord(0, 0, 1),
                            make_3d_pt_coord(0, 0, 0, 1, 0)),
          four_slot_binding(make_1d_pt_coord(0, 0, 2),
                            make_2d_pt_coord(0, 1, 0, 0),
                            make_1d_pt_coord(0, 0, 2),
                            make_3d_pt_coord(0, 0, 0, 2, 0)),
          four_slot_binding(make_1d_pt_coord(0, 0, 3),
                            make_2d_pt_coord(0, 1, 0, 1),
                            make_1d_pt_coord(0, 0, 3),
                            make_3d_pt_coord(0, 0, 0, 3, 0)),
      };

      // check does not throw
      StandardOperatorShardSignatureInstance::from_binding_set(input);
    }

    SUBCASE("coord relation is like Repartition, i.e., one-to-many") {
      std::set<GenericOperatorShardBinding> input = {
          two_slot_binding(make_1d_pt_coord(0, 0, 0),
                           make_1d_pt_coord(0, 0, 0)),
          two_slot_binding(make_1d_pt_coord(0, 0, 0),
                           make_1d_pt_coord(0, 0, 1)),
          two_slot_binding(make_1d_pt_coord(0, 1, 0),
                           make_1d_pt_coord(0, 1, 0)),
          two_slot_binding(make_1d_pt_coord(0, 1, 0),
                           make_1d_pt_coord(0, 1, 1)),
      };

      CHECK_THROWS(
          StandardOperatorShardSignatureInstance::from_binding_set(input));
    }

    SUBCASE("coord relation is like Combine, i.e., many-to-one") {
      std::set<GenericOperatorShardBinding> input = {
          two_slot_binding(make_1d_pt_coord(0, 0, 0),
                           make_1d_pt_coord(0, 0, 0)),
          two_slot_binding(make_1d_pt_coord(0, 0, 1),
                           make_1d_pt_coord(0, 0, 0)),
          two_slot_binding(make_1d_pt_coord(0, 1, 0),
                           make_1d_pt_coord(0, 1, 0)),
          two_slot_binding(make_1d_pt_coord(0, 1, 1),
                           make_1d_pt_coord(0, 1, 0)),
      };

      // check does not throw
      CHECK_THROWS(
          StandardOperatorShardSignatureInstance::from_binding_set(input));
    }
  }
}
