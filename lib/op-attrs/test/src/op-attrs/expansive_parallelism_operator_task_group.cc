#include "op-attrs/expansive_parallelism_operator_task_group.h"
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
  TEST_CASE("ExpansiveParallelismOperatorTaskGroup::from_binding_set") {
    auto binding =
        [&](ParallelTensorSpaceCoordinate const &input_coord,
            std::vector<ParallelTensorSpaceCoordinate> const &output_coords,
            std::vector<TaskSpaceCoordinate> const &task_coords)
        -> ExpansiveParallelismOperatorTaskShardBinding {
      return ExpansiveParallelismOperatorTaskShardBinding{
          /*input_coord=*/input_coord,
          /*output_coords=*/output_coords,
          /*task_coords=*/task_coords,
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
      std::set<ExpansiveParallelismOperatorTaskShardBinding> input = {
          binding(
              /*input_coord=*/make_1d_pt_coord(0, 0, 0),
              /*output_coords=*/
              {
                  make_1d_pt_coord(0, 0, 0),
                  make_1d_pt_coord(0, 0, 1),
              },
              /*task_coords=*/
              {
                  task_coord(0),
                  task_coord(1),
              }),
          binding(
              /*input_coord=*/make_1d_pt_coord(0, 0, 1),
              /*output_coords=*/
              {
                  make_1d_pt_coord(0, 0, 2),
                  make_1d_pt_coord(0, 0, 3),
              },
              /*task_coords=*/
              {
                  task_coord(2),
                  task_coord(3),
              }),
          binding(
              /*input_coord=*/make_1d_pt_coord(0, 1, 0),
              /*output_coords=*/
              {
                  make_1d_pt_coord(0, 0, 4),
                  make_1d_pt_coord(0, 0, 5),
              },
              /*task_coords=*/
              {
                  task_coord(4),
                  task_coord(5),
              }),
      };

      CHECK_THROWS(
          ExpansiveParallelismOperatorTaskGroup::from_binding_set(input));
    }

    SUBCASE("output ptensor space is not orthotopic") {
      std::set<ExpansiveParallelismOperatorTaskShardBinding> input = {
          binding(
              /*input_coord=*/make_1d_pt_coord(0, 0, 0),
              /*output_coords=*/
              {
                  make_1d_pt_coord(0, 0, 0),
                  make_1d_pt_coord(1, 0, 0),
                  make_1d_pt_coord(1, 1, 0),
              },
              /*task_coords=*/
              {
                  task_coord(0),
                  task_coord(1),
                  task_coord(2),
              }),
          binding(
              /*input_coord=*/make_1d_pt_coord(0, 0, 1),
              /*output_coords=*/
              {
                  make_1d_pt_coord(0, 0, 1),
                  make_1d_pt_coord(1, 0, 1),
                  make_1d_pt_coord(1, 1, 1),
              },
              /*task_coords=*/
              {
                  task_coord(3),
                  task_coord(4),
                  task_coord(5),
              }),
      };

      CHECK_THROWS(
          ExpansiveParallelismOperatorTaskGroup::from_binding_set(input));
    }

    SUBCASE("task coords are not one-to-one") {
      std::set<ExpansiveParallelismOperatorTaskShardBinding> input = {
          binding(
              /*input_coord=*/make_1d_pt_coord(0, 0, 0),
              /*output_coords=*/
              {
                  make_1d_pt_coord(0, 0, 0),
                  make_1d_pt_coord(1, 0, 0),
              },
              /*task_coords=*/
              {
                  task_coord(0),
                  task_coord(1),
              }),
          binding(
              /*input_coord=*/make_1d_pt_coord(0, 0, 1),
              /*output_coords=*/
              {
                  make_1d_pt_coord(0, 0, 1),
                  make_1d_pt_coord(1, 0, 1),
              },
              /*task_coords=*/
              {
                  task_coord(1),
                  task_coord(2),
              }),
      };

      CHECK_THROWS(
          ExpansiveParallelismOperatorTaskGroup::from_binding_set(input));
    }

    SUBCASE("task coords are not orthotopic") {
      std::set<ExpansiveParallelismOperatorTaskShardBinding> input = {
          binding(
              /*input_coord=*/make_1d_pt_coord(0, 0, 0),
              /*output_coords=*/
              {
                  make_1d_pt_coord(0, 0, 0),
                  make_1d_pt_coord(1, 0, 0),
              },
              /*task_coords=*/
              {
                  task_coord(0),
                  task_coord(1),
              }),
          binding(
              /*input_coord=*/make_1d_pt_coord(0, 0, 1),
              /*output_coords=*/
              {
                  make_1d_pt_coord(0, 0, 1),
                  make_1d_pt_coord(1, 0, 1),
              },
              /*task_coords=*/
              {
                  task_coord(2),
                  task_coord(4),
              }),
      };

      // check does not throw
      CHECK_THROWS(
          ExpansiveParallelismOperatorTaskGroup::from_binding_set(input));
    }

    SUBCASE("coord relation is fully bi-unique") {
      std::set<ExpansiveParallelismOperatorTaskShardBinding> input = {
          binding(
              /*input_coord=*/make_1d_pt_coord(0, 0, 0),
              /*output_coords=*/
              {
                  make_1d_pt_coord(0, 0, 0),
              },
              /*task_coords=*/
              {
                  task_coord(0),
              }),
          binding(
              /*input_coord=*/make_1d_pt_coord(0, 0, 1),
              /*output_coords=*/
              {
                  make_1d_pt_coord(0, 0, 1),
              },
              /*task_coords=*/
              {
                  task_coord(1),
              }),
      };

      CHECK_THROWS(
          ExpansiveParallelismOperatorTaskGroup::from_binding_set(input));
    }

    SUBCASE("coord relation input and output have different numbers of dims") {
      std::set<ExpansiveParallelismOperatorTaskShardBinding> input = {
          binding(
              /*input_coord=*/make_1d_pt_coord(0, 0, 0),
              /*output_coords=*/
              {
                  make_2d_pt_coord(0, 0, 0, 0),
                  make_2d_pt_coord(1, 0, 0, 0),
              },
              /*task_coords=*/
              {
                  task_coord(0),
                  task_coord(1),
              }),
          binding(
              /*input_coord=*/make_1d_pt_coord(0, 0, 1),
              /*output_coords=*/
              {
                  make_2d_pt_coord(0, 0, 0, 1),
                  make_2d_pt_coord(1, 0, 0, 1),
              },
              /*task_coords=*/
              {
                  task_coord(2),
                  task_coord(3),
              }),
      };

      CHECK_THROWS(
          ExpansiveParallelismOperatorTaskGroup::from_binding_set(input));
    }

    SUBCASE("coord relation is like Repartition") {
      std::set<ExpansiveParallelismOperatorTaskShardBinding> input = {
          binding(
              /*input_coord=*/make_1d_pt_coord(0, 0, 0),
              /*output_coords=*/
              {
                  make_1d_pt_coord(0, 0, 0),
                  make_1d_pt_coord(0, 0, 1),
              },
              /*task_coords=*/
              {
                  task_coord(0),
                  task_coord(1),
              }),
          binding(
              /*input_coord=*/make_1d_pt_coord(0, 0, 1),
              /*output_coords=*/
              {
                  make_1d_pt_coord(0, 0, 2),
                  make_1d_pt_coord(0, 0, 3),
              },
              /*task_coords=*/
              {
                  task_coord(2),
                  task_coord(3),
              }),
      };

      // check does not throw
      ExpansiveParallelismOperatorTaskGroup::from_binding_set(input);
    }

    SUBCASE("coord relation is like Combine") {
      std::set<ExpansiveParallelismOperatorTaskShardBinding> input = {
          binding(
              /*input_coord=*/make_1d_pt_coord(0, 0, 0),
              /*output_coords=*/
              {
                  make_1d_pt_coord(0, 0, 0),
              },
              /*task_coords=*/
              {
                  task_coord(0),
              }),
          binding(
              /*input_coord=*/make_1d_pt_coord(0, 0, 1),
              /*output_coords=*/
              {
                  make_1d_pt_coord(0, 0, 0),
              },
              /*task_coords=*/
              {
                  task_coord(0),
              }),
          binding(
              /*input_coord=*/make_1d_pt_coord(0, 0, 2),
              /*output_coords=*/
              {
                  make_1d_pt_coord(0, 0, 1),
              },
              /*task_coords=*/
              {
                  task_coord(1),
              }),
          binding(
              /*input_coord=*/make_1d_pt_coord(0, 0, 3),
              /*output_coords=*/
              {
                  make_1d_pt_coord(0, 0, 1),
              },
              /*task_coords=*/
              {
                  task_coord(1),
              }),
      };

      CHECK_THROWS(
          ExpansiveParallelismOperatorTaskGroup::from_binding_set(input));
    }

    SUBCASE("coord relation is like Replicate") {
      std::set<ExpansiveParallelismOperatorTaskShardBinding> input = {
          binding(
              /*input_coord=*/make_1d_pt_coord(0, 0, 0),
              /*output_coords=*/
              {
                  make_1d_pt_coord(0, 0, 0),
                  make_1d_pt_coord(0, 1, 0),
              },
              /*task_coords=*/
              {
                  task_coord(0),
                  task_coord(1),
              }),
          binding(
              /*input_coord=*/make_1d_pt_coord(0, 0, 1),
              /*output_coords=*/
              {
                  make_1d_pt_coord(0, 0, 1),
                  make_1d_pt_coord(0, 1, 1),
              },
              /*task_coords=*/
              {
                  task_coord(2),
                  task_coord(3),
              }),
      };

      // check does not throw
      ExpansiveParallelismOperatorTaskGroup::from_binding_set(input);
    }

    SUBCASE("coord relation is like Reduction") {
      std::set<ExpansiveParallelismOperatorTaskShardBinding> input = {
          binding(
              /*input_coord=*/make_1d_pt_coord(0, 0, 0),
              /*output_coords=*/
              {
                  make_1d_pt_coord(0, 0, 0),
              },
              /*task_coords=*/
              {
                  task_coord(0),
              }),
          binding(
              /*input_coord=*/make_1d_pt_coord(1, 0, 0),
              /*output_coords=*/
              {
                  make_1d_pt_coord(0, 0, 0),
              },
              /*task_coords=*/
              {
                  task_coord(0),
              }),
          binding(
              /*input_coord=*/make_1d_pt_coord(0, 0, 1),
              /*output_coords=*/
              {
                  make_1d_pt_coord(0, 0, 1),
              },
              /*task_coords=*/
              {
                  task_coord(1),
              }),
          binding(
              /*input_coord=*/make_1d_pt_coord(1, 0, 1),
              /*output_coords=*/
              {
                  make_1d_pt_coord(0, 0, 1),
              },
              /*task_coords=*/
              {
                  task_coord(1),
              }),
      };

      CHECK_THROWS(
          ExpansiveParallelismOperatorTaskGroup::from_binding_set(input));
    }
  }
}
