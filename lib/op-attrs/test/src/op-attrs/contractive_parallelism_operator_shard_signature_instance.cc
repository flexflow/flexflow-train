#include "op-attrs/contractive_parallelism_operator_shard_signature_instance.h"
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
  TEST_CASE(
      "ContractiveParallelismOperatorTaskShardBinding::from_binding_set") {
    auto binding = [&](ParallelTensorSpaceCoordinate const &input_coord,
                       ParallelTensorSpaceCoordinate const &output_coord)
        -> ParallelismOperatorShardBinding {
      return ParallelismOperatorShardBinding{
          /*input_coord=*/input_coord,
          /*output_coord=*/output_coord,
      };
    };

    SUBCASE("input ptensor space is not orthotopic") {
      std::set<ParallelismOperatorShardBinding> input = {
          binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 0, 0)),
          binding(make_1d_pt_coord(0, 0, 1), make_1d_pt_coord(0, 0, 0)),
          binding(make_1d_pt_coord(0, 1, 0), make_1d_pt_coord(0, 1, 0)),
      };

      CHECK_THROWS(ContractiveParallelismOperatorShardSignatureInstance::
                       from_binding_set(input));
    }

    SUBCASE("output ptensor space is not orthotopic") {
      std::set<ParallelismOperatorShardBinding> input = {
          binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 0, 0)),
          binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 0, 1)),
          binding(make_1d_pt_coord(0, 1, 0), make_1d_pt_coord(0, 1, 0)),
      };

      CHECK_THROWS(ContractiveParallelismOperatorShardSignatureInstance::
                       from_binding_set(input));
    }

    SUBCASE("coord relation is fully bi-unique") {
      std::set<ParallelismOperatorShardBinding> input = {
          binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 0, 0)),
          binding(make_1d_pt_coord(0, 0, 1), make_1d_pt_coord(0, 0, 1)),
          binding(make_1d_pt_coord(0, 0, 2), make_1d_pt_coord(0, 0, 2)),
          binding(make_1d_pt_coord(0, 0, 3), make_1d_pt_coord(0, 0, 3)),
      };

      CHECK_THROWS(ContractiveParallelismOperatorShardSignatureInstance::
                       from_binding_set(input));
    }

    SUBCASE("coord relation input and output have different numbers of dims") {
      std::set<ParallelismOperatorShardBinding> input = {
          binding(make_1d_pt_coord(0, 0, 0), make_2d_pt_coord(0, 0, 0, 0)),
          binding(make_1d_pt_coord(0, 0, 0), make_2d_pt_coord(0, 0, 0, 1)),
          binding(make_1d_pt_coord(0, 0, 1), make_2d_pt_coord(0, 0, 0, 2)),
          binding(make_1d_pt_coord(0, 0, 1), make_2d_pt_coord(0, 0, 0, 3)),
      };

      CHECK_THROWS(ContractiveParallelismOperatorShardSignatureInstance::
                       from_binding_set(input));
    }

    SUBCASE("coord relation is like Repartition") {
      std::set<ParallelismOperatorShardBinding> input = {
          binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 0, 0)),
          binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 0, 1)),
          binding(make_1d_pt_coord(0, 1, 0), make_1d_pt_coord(0, 1, 0)),
          binding(make_1d_pt_coord(0, 1, 0), make_1d_pt_coord(0, 1, 1)),
      };

      CHECK_THROWS(ContractiveParallelismOperatorShardSignatureInstance::
                       from_binding_set(input));
    }

    SUBCASE("coord relation is like Combine") {
      std::set<ParallelismOperatorShardBinding> input = {
          binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 0, 0)),
          binding(make_1d_pt_coord(0, 0, 1), make_1d_pt_coord(0, 0, 0)),
          binding(make_1d_pt_coord(0, 1, 0), make_1d_pt_coord(0, 1, 0)),
          binding(make_1d_pt_coord(0, 1, 1), make_1d_pt_coord(0, 1, 0)),
      };

      // check does not throw
      ContractiveParallelismOperatorShardSignatureInstance::from_binding_set(
          input);
    }

    SUBCASE("coord relation is like Replicate") {
      std::set<ParallelismOperatorShardBinding> input = {
          binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 0, 0)),
          binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 1, 0)),
          binding(make_1d_pt_coord(0, 0, 1), make_1d_pt_coord(0, 0, 1)),
          binding(make_1d_pt_coord(0, 0, 1), make_1d_pt_coord(0, 1, 1)),
      };

      CHECK_THROWS(ContractiveParallelismOperatorShardSignatureInstance::
                       from_binding_set(input));
    }

    SUBCASE("coord relation is like Reduction") {
      std::set<ParallelismOperatorShardBinding> input = {
          binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 0, 0)),
          binding(make_1d_pt_coord(1, 0, 0), make_1d_pt_coord(0, 0, 0)),
          binding(make_1d_pt_coord(2, 0, 0), make_1d_pt_coord(1, 0, 0)),
          binding(make_1d_pt_coord(3, 0, 0), make_1d_pt_coord(1, 0, 0)),
      };

      // check does not throw
      ContractiveParallelismOperatorShardSignatureInstance::from_binding_set(
          input);
    }
  }
}
