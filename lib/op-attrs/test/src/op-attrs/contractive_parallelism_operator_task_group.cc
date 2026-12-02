#include "op-attrs/contractive_parallelism_operator_task_group.h"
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

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("ContractiveParallelismOperatorTaskGroup::from_binding_set") {
    auto binding =
        [&](std::vector<ParallelTensorSpaceCoordinate> const &input_coords,
            ParallelTensorSpaceCoordinate const &output_coord,
            TaskSpaceCoordinate const &task_coord)
        -> ContractiveParallelismOperatorTaskShardBinding {
      return ContractiveParallelismOperatorTaskShardBinding{
          /*input_coords=*/input_coords,
          /*output_coord=*/output_coord,
          /*task_coord=*/task_coord,
      };
    };

    auto task_coord = [&](int idx) -> TaskSpaceCoordinate {
      return TaskSpaceCoordinate{
          OrthotopeCoord{
              std::vector<nonnegative_int>{
                  nonnegative_int{idx},
                  0_n,
              },
          },
      };
    };

    SUBCASE("input ptensor space is not orthotopic") {
      std::set<ContractiveParallelismOperatorTaskShardBinding> input = {
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 0),
                  make_1d_pt_coord(1, 0, 0),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 0),
              /*task_coord=*/task_coord(0)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 1),
                  make_1d_pt_coord(1, 0, 1),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 1),
              /*task_coord=*/task_coord(2)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 1, 0),
                  make_1d_pt_coord(1, 1, 0),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 2),
              /*task_coord=*/task_coord(4)),
      };

      CHECK_THROWS(
          ContractiveParallelismOperatorTaskGroup::from_binding_set(input));
    }

    SUBCASE("output ptensor space is not orthotopic") {
      std::set<ContractiveParallelismOperatorTaskShardBinding> input = {
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 0),
                  make_1d_pt_coord(1, 0, 0),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 0),
              /*task_coord=*/task_coord(0)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 1),
                  make_1d_pt_coord(1, 0, 1),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 1),
              /*task_coord=*/task_coord(1)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 1, 0),
                  make_1d_pt_coord(1, 1, 0),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 2),
              /*task_coord=*/task_coord(2)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 1, 1),
                  make_1d_pt_coord(1, 1, 1),
              },
              /*output_coord=*/make_1d_pt_coord(0, 1, 0),
              /*task_coord=*/task_coord(3)),
      };

      CHECK_THROWS(
          ContractiveParallelismOperatorTaskGroup::from_binding_set(input));
    }

    SUBCASE("coord relation is fully bi-unique") {
      std::set<ContractiveParallelismOperatorTaskShardBinding> input = {
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 0),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 0),
              /*task_coord=*/task_coord(0)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 1),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 1),
              /*task_coord=*/task_coord(1)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 1, 0),
              },
              /*output_coord=*/make_1d_pt_coord(0, 1, 0),
              /*task_coord=*/task_coord(2)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 1, 1),
              },
              /*output_coord=*/make_1d_pt_coord(0, 1, 1),
              /*task_coord=*/task_coord(3)),
      };

      CHECK_THROWS(
          ContractiveParallelismOperatorTaskGroup::from_binding_set(input));
    }

    SUBCASE("coord relation input and output have different numbers of dims") {
      std::set<ContractiveParallelismOperatorTaskShardBinding> input = {
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 0),
                  make_1d_pt_coord(1, 0, 0),
              },
              /*output_coord=*/make_2d_pt_coord(0, 0, 0, 0),
              /*task_coord=*/task_coord(0)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 1),
                  make_1d_pt_coord(1, 0, 1),
              },
              /*output_coord=*/make_2d_pt_coord(0, 0, 0, 1),
              /*task_coord=*/task_coord(1)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 1, 0),
                  make_1d_pt_coord(1, 1, 0),
              },
              /*output_coord=*/make_2d_pt_coord(0, 0, 0, 2),
              /*task_coord=*/task_coord(2)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 1, 1),
                  make_1d_pt_coord(1, 1, 1),
              },
              /*output_coord=*/make_2d_pt_coord(0, 0, 0, 3),
              /*task_coord=*/task_coord(3)),
      };

      CHECK_THROWS(
          ContractiveParallelismOperatorTaskGroup::from_binding_set(input));
    }

    SUBCASE("task coords are not one-to-one") {
      std::set<ContractiveParallelismOperatorTaskShardBinding> input = {
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 0),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 0),
              /*task_coord=*/task_coord(0)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 0),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 1),
              /*task_coord=*/task_coord(1)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 1),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 2),
              /*task_coord=*/task_coord(1)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 1),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 3),
              /*task_coord=*/task_coord(2)),
      };

      CHECK_THROWS(
          ContractiveParallelismOperatorTaskGroup::from_binding_set(input));
    }

    SUBCASE("task coords are not orthotopic") {
      std::set<ContractiveParallelismOperatorTaskShardBinding> input = {
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 0),
                  make_1d_pt_coord(1, 0, 0),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 0),
              /*task_coord=*/task_coord(0)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 1),
                  make_1d_pt_coord(1, 0, 1),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 1),
              /*task_coord=*/task_coord(1)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 2),
                  make_1d_pt_coord(1, 0, 2),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 2),
              /*task_coord=*/task_coord(2)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 3),
                  make_1d_pt_coord(1, 0, 3),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 3),
              /*task_coord=*/task_coord(4)),
      };

      // check does not throw
      CHECK_THROWS(
          ContractiveParallelismOperatorTaskGroup::from_binding_set(input));
    }

    SUBCASE("coord relation is like Repartition") {
      std::set<ContractiveParallelismOperatorTaskShardBinding> input = {
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 0),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 0),
              /*task_coord=*/task_coord(0)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 0),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 1),
              /*task_coord=*/task_coord(1)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 1),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 2),
              /*task_coord=*/task_coord(2)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 1),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 3),
              /*task_coord=*/task_coord(3)),
      };

      CHECK_THROWS(
          ContractiveParallelismOperatorTaskGroup::from_binding_set(input));
    }

    SUBCASE("coord relation is like Combine") {
      std::set<ContractiveParallelismOperatorTaskShardBinding> input = {
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 0),
                  make_1d_pt_coord(0, 0, 1),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 0),
              /*task_coord=*/task_coord(0)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 2),
                  make_1d_pt_coord(0, 0, 3),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 1),
              /*task_coord=*/task_coord(1)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 1, 0),
                  make_1d_pt_coord(0, 1, 1),
              },
              /*output_coord=*/make_1d_pt_coord(0, 1, 0),
              /*task_coord=*/task_coord(2)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 1, 2),
                  make_1d_pt_coord(0, 1, 3),
              },
              /*output_coord=*/make_1d_pt_coord(0, 1, 1),
              /*task_coord=*/task_coord(3)),
      };

      // check does not throw
      ContractiveParallelismOperatorTaskGroup::from_binding_set(input);
    }

    SUBCASE("coord relation is like Replicate") {
      std::set<ContractiveParallelismOperatorTaskShardBinding> input = {
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 0),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 0),
              /*task_coord=*/task_coord(0)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 0),
              },
              /*output_coord=*/make_1d_pt_coord(0, 1, 0),
              /*task_coord=*/task_coord(1)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 1),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 1),
              /*task_coord=*/task_coord(2)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 1),
              },
              /*output_coord=*/make_1d_pt_coord(0, 1, 1),
              /*task_coord=*/task_coord(3)),
      };

      CHECK_THROWS(
          ContractiveParallelismOperatorTaskGroup::from_binding_set(input));
    }

    SUBCASE("coord relation is like Reduction") {
      std::set<ContractiveParallelismOperatorTaskShardBinding> input = {
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 0),
                  make_1d_pt_coord(1, 0, 0),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 0),
              /*task_coord=*/task_coord(0)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(2, 0, 0),
                  make_1d_pt_coord(3, 0, 0),
              },
              /*output_coord=*/make_1d_pt_coord(1, 0, 0),
              /*task_coord=*/task_coord(1)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(0, 0, 1),
                  make_1d_pt_coord(1, 0, 1),
              },
              /*output_coord=*/make_1d_pt_coord(0, 0, 1),
              /*task_coord=*/task_coord(2)),
          binding(
              /*input_coords=*/
              {
                  make_1d_pt_coord(2, 0, 1),
                  make_1d_pt_coord(3, 0, 1),
              },
              /*output_coord=*/make_1d_pt_coord(1, 0, 1),
              /*task_coord=*/task_coord(3)),
      };

      // check does not throw
      ContractiveParallelismOperatorTaskGroup::from_binding_set(input);
    }
  }
}
