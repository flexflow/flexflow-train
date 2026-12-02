#include "op-attrs/parallelism_operator_shard_signature_instance.h"
#include "test/utils/doctest/fmt/optional.h"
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

static ParallelismOperatorShardBinding
    two_slot_binding(ParallelTensorSpaceCoordinate const &input_coord,
                     ParallelTensorSpaceCoordinate const &output_coord) {
  return ParallelismOperatorShardBinding{
      /*input_coord=*/input_coord,
      /*output_coord=*/output_coord,
  };
};

static std::set<ParallelismOperatorShardBinding>
    example_input_ptensor_space_is_not_orthotopic() {
  std::set<ParallelismOperatorShardBinding> input = {
      two_slot_binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 0, 0)),
      two_slot_binding(make_1d_pt_coord(0, 0, 1), make_1d_pt_coord(0, 0, 0)),
      two_slot_binding(make_1d_pt_coord(0, 1, 0), make_1d_pt_coord(0, 1, 0)),
  };

  return input;
}

static std::set<ParallelismOperatorShardBinding>
    example_output_ptensor_space_is_not_orthotopic() {
  std::set<ParallelismOperatorShardBinding> input = {
      two_slot_binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 0, 0)),
      two_slot_binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 0, 1)),
      two_slot_binding(make_1d_pt_coord(0, 1, 0), make_1d_pt_coord(0, 1, 0)),
  };

  return input;
}

static std::set<ParallelismOperatorShardBinding>
    example_coord_relation_is_fully_bi_unique() {
  std::set<ParallelismOperatorShardBinding> input = {
      two_slot_binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 0, 0)),
      two_slot_binding(make_1d_pt_coord(0, 0, 1), make_1d_pt_coord(0, 0, 1)),
      two_slot_binding(make_1d_pt_coord(0, 0, 2), make_1d_pt_coord(0, 0, 2)),
      two_slot_binding(make_1d_pt_coord(0, 0, 3), make_1d_pt_coord(0, 0, 3)),
  };

  return input;
}

static std::set<ParallelismOperatorShardBinding>
    example_coord_relation_input_and_output_have_different_numbers_of_dims() {
  std::set<ParallelismOperatorShardBinding> input = {
      two_slot_binding(make_1d_pt_coord(0, 0, 0), make_2d_pt_coord(0, 0, 0, 0)),
      two_slot_binding(make_1d_pt_coord(0, 0, 0), make_2d_pt_coord(0, 0, 0, 1)),
      two_slot_binding(make_1d_pt_coord(0, 0, 1), make_2d_pt_coord(0, 0, 0, 2)),
      two_slot_binding(make_1d_pt_coord(0, 0, 1), make_2d_pt_coord(0, 0, 0, 3)),
  };

  return input;
}

static std::set<ParallelismOperatorShardBinding>
    example_relation_k_unique_for_k_gt_1_for_input() {
  std::set<ParallelismOperatorShardBinding> input = {
      two_slot_binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 0, 0)),
      two_slot_binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 0, 1)),
      two_slot_binding(make_1d_pt_coord(0, 0, 1), make_1d_pt_coord(0, 0, 2)),
      two_slot_binding(make_1d_pt_coord(0, 0, 1), make_1d_pt_coord(0, 0, 3)),
  };

  return input;
}

static std::set<ParallelismOperatorShardBinding>
    example_relation_k_unique_for_k_gt_1_for_output() {
  std::set<ParallelismOperatorShardBinding> input = {
      two_slot_binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 0, 0)),
      two_slot_binding(make_1d_pt_coord(0, 0, 1), make_1d_pt_coord(0, 0, 0)),
      two_slot_binding(make_1d_pt_coord(0, 0, 2), make_1d_pt_coord(0, 0, 0)),
      two_slot_binding(make_1d_pt_coord(0, 0, 3), make_1d_pt_coord(0, 0, 1)),
      two_slot_binding(make_1d_pt_coord(0, 0, 4), make_1d_pt_coord(0, 0, 1)),
      two_slot_binding(make_1d_pt_coord(0, 0, 5), make_1d_pt_coord(0, 0, 1)),
  };

  return input;
}

static std::set<ParallelismOperatorShardBinding>
    example_relation_k_unique_for_k_gt_1_and_there_are_multiple_output_dims() {
  std::set<ParallelismOperatorShardBinding> input = {
      two_slot_binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 0, 0)),
      two_slot_binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 0, 1)),
      two_slot_binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 1, 0)),
      two_slot_binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 1, 1)),
      two_slot_binding(make_1d_pt_coord(0, 0, 1), make_1d_pt_coord(0, 0, 0)),
      two_slot_binding(make_1d_pt_coord(0, 0, 1), make_1d_pt_coord(0, 0, 1)),
      two_slot_binding(make_1d_pt_coord(0, 0, 1), make_1d_pt_coord(0, 1, 0)),
      two_slot_binding(make_1d_pt_coord(0, 0, 1), make_1d_pt_coord(0, 1, 1)),
  };

  return input;
}

static std::set<ParallelismOperatorShardBinding>
    example_coord_relation_is_like_repartition() {
  std::set<ParallelismOperatorShardBinding> input = {
      two_slot_binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 0, 0)),
      two_slot_binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 0, 1)),
      two_slot_binding(make_1d_pt_coord(0, 1, 0), make_1d_pt_coord(0, 1, 0)),
      two_slot_binding(make_1d_pt_coord(0, 1, 0), make_1d_pt_coord(0, 1, 1)),
  };

  return input;
}

static std::set<ParallelismOperatorShardBinding>
    example_coord_relation_is_like_combine() {
  std::set<ParallelismOperatorShardBinding> input = {
      two_slot_binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 0, 0)),
      two_slot_binding(make_1d_pt_coord(0, 0, 1), make_1d_pt_coord(0, 0, 0)),
      two_slot_binding(make_1d_pt_coord(0, 1, 0), make_1d_pt_coord(0, 1, 0)),
      two_slot_binding(make_1d_pt_coord(0, 1, 1), make_1d_pt_coord(0, 1, 0)),
  };

  return input;
}

static std::set<ParallelismOperatorShardBinding>
    example_coord_relation_is_like_replicate() {
  std::set<ParallelismOperatorShardBinding> input = {
      two_slot_binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 0, 0)),
      two_slot_binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 1, 0)),
      two_slot_binding(make_1d_pt_coord(0, 0, 1), make_1d_pt_coord(0, 0, 1)),
      two_slot_binding(make_1d_pt_coord(0, 0, 1), make_1d_pt_coord(0, 1, 1)),
  };

  return input;
}

static std::set<ParallelismOperatorShardBinding>
    example_coord_relation_is_like_reduction() {
  std::set<ParallelismOperatorShardBinding> input = {
      two_slot_binding(make_1d_pt_coord(0, 0, 0), make_1d_pt_coord(0, 0, 0)),
      two_slot_binding(make_1d_pt_coord(1, 0, 0), make_1d_pt_coord(0, 0, 0)),
      two_slot_binding(make_1d_pt_coord(2, 0, 0), make_1d_pt_coord(1, 0, 0)),
      two_slot_binding(make_1d_pt_coord(3, 0, 0), make_1d_pt_coord(1, 0, 0)),
  };

  return input;
}

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("ParallelismOperatorShardSignatureInstance::from_binding_set") {

    SUBCASE("input ptensor space is not orthotopic") {
      std::set<ParallelismOperatorShardBinding> input =
          example_input_ptensor_space_is_not_orthotopic();

      CHECK_THROWS(
          ParallelismOperatorShardSignatureInstance::from_binding_set(input));
    }

    SUBCASE("output ptensor space is not orthotopic") {
      std::set<ParallelismOperatorShardBinding> input =
          example_output_ptensor_space_is_not_orthotopic();

      CHECK_THROWS(
          ParallelismOperatorShardSignatureInstance::from_binding_set(input));
    }

    SUBCASE("coord relation is fully bi-unique") {
      std::set<ParallelismOperatorShardBinding> input =
          example_coord_relation_is_fully_bi_unique();

      CHECK_THROWS(
          ParallelismOperatorShardSignatureInstance::from_binding_set(input));
    }

    SUBCASE("coord relation input and output have different numbers of dims") {
      std::set<ParallelismOperatorShardBinding> input =
          example_coord_relation_input_and_output_have_different_numbers_of_dims();

      CHECK_THROWS(
          ParallelismOperatorShardSignatureInstance::from_binding_set(input));
    }

    SUBCASE("relation k-unique for k > 1 for input") {
      std::set<ParallelismOperatorShardBinding> input =
          example_relation_k_unique_for_k_gt_1_for_input();

      // check does not throw
      ParallelismOperatorShardSignatureInstance::from_binding_set(input);
    }

    SUBCASE("relation k-unique for k > 1 for output") {
      std::set<ParallelismOperatorShardBinding> input =
          example_relation_k_unique_for_k_gt_1_for_output();

      // check does not throw
      ParallelismOperatorShardSignatureInstance::from_binding_set(input);
    }

    SUBCASE("relation k-unique for k > 1 and there are multiple output dims") {
      std::set<ParallelismOperatorShardBinding> input =
          example_relation_k_unique_for_k_gt_1_and_there_are_multiple_output_dims();

      CHECK_THROWS(
          ParallelismOperatorShardSignatureInstance::from_binding_set(input));
    }

    SUBCASE("coord relation is like Repartition") {
      std::set<ParallelismOperatorShardBinding> input =
          example_coord_relation_is_like_repartition();

      // check does not throw
      ParallelismOperatorShardSignatureInstance::from_binding_set(input);
    }

    SUBCASE("coord relation is like Combine") {
      std::set<ParallelismOperatorShardBinding> input =
          example_coord_relation_is_like_combine();

      // check does not throw
      ParallelismOperatorShardSignatureInstance::from_binding_set(input);
    }

    SUBCASE("coord relation is like Replicate") {
      std::set<ParallelismOperatorShardBinding> input =
          example_coord_relation_is_like_replicate();

      // check does not throw
      ParallelismOperatorShardSignatureInstance::from_binding_set(input);
    }

    SUBCASE("coord relation is like Reduction") {
      std::set<ParallelismOperatorShardBinding> input =
          example_coord_relation_is_like_reduction();

      // check does not throw
      ParallelismOperatorShardSignatureInstance::from_binding_set(input);
    }
  }

  TEST_CASE("ParallelismOperatorShardSignatureInstance::try_from_binding_set") {
    SUBCASE("input ptensor space is not orthotopic") {
      std::set<ParallelismOperatorShardBinding> input =
          example_input_ptensor_space_is_not_orthotopic();

      std::optional<ParallelismOperatorShardSignatureInstance> result =
          ParallelismOperatorShardSignatureInstance::try_from_binding_set(
              input);
      std::optional<ParallelismOperatorShardSignatureInstance> correct =
          std::nullopt;

      CHECK(result == correct);
    }

    SUBCASE("output ptensor space is not orthotopic") {
      std::set<ParallelismOperatorShardBinding> input =
          example_output_ptensor_space_is_not_orthotopic();

      std::optional<ParallelismOperatorShardSignatureInstance> result =
          ParallelismOperatorShardSignatureInstance::try_from_binding_set(
              input);
      std::optional<ParallelismOperatorShardSignatureInstance> correct =
          std::nullopt;

      CHECK(result == correct);
    }

    SUBCASE("coord relation is fully bi-unique") {
      std::set<ParallelismOperatorShardBinding> input =
          example_coord_relation_is_fully_bi_unique();

      std::optional<ParallelismOperatorShardSignatureInstance> result =
          ParallelismOperatorShardSignatureInstance::try_from_binding_set(
              input);
      std::optional<ParallelismOperatorShardSignatureInstance> correct =
          std::nullopt;

      CHECK(result == correct);
    }

    SUBCASE("coord relation input and output have different numbers of dims") {
      std::set<ParallelismOperatorShardBinding> input =
          example_coord_relation_input_and_output_have_different_numbers_of_dims();

      std::optional<ParallelismOperatorShardSignatureInstance> result =
          ParallelismOperatorShardSignatureInstance::try_from_binding_set(
              input);
      std::optional<ParallelismOperatorShardSignatureInstance> correct =
          std::nullopt;

      CHECK(result == correct);
    }

    SUBCASE("relation k-unique for k > 1 for input") {
      std::set<ParallelismOperatorShardBinding> input =
          example_relation_k_unique_for_k_gt_1_for_input();

      std::optional<ParallelismOperatorShardSignatureInstance> result =
          ParallelismOperatorShardSignatureInstance::try_from_binding_set(
              input);
      std::optional<ParallelismOperatorShardSignatureInstance> correct =
          ParallelismOperatorShardSignatureInstance::from_binding_set(input);

      CHECK(result == correct);
    }

    SUBCASE("relation k-unique for k > 1 for output") {
      std::set<ParallelismOperatorShardBinding> input =
          example_relation_k_unique_for_k_gt_1_for_output();

      std::optional<ParallelismOperatorShardSignatureInstance> result =
          ParallelismOperatorShardSignatureInstance::try_from_binding_set(
              input);
      std::optional<ParallelismOperatorShardSignatureInstance> correct =
          ParallelismOperatorShardSignatureInstance::from_binding_set(input);

      CHECK(result == correct);
    }

    SUBCASE("relation k-unique for k > 1 and there are multiple output dims") {
      std::set<ParallelismOperatorShardBinding> input =
          example_relation_k_unique_for_k_gt_1_and_there_are_multiple_output_dims();

      std::optional<ParallelismOperatorShardSignatureInstance> result =
          ParallelismOperatorShardSignatureInstance::try_from_binding_set(
              input);
      std::optional<ParallelismOperatorShardSignatureInstance> correct =
          std::nullopt;

      CHECK(result == correct);
    }

    SUBCASE("coord relation is like Repartition") {
      std::set<ParallelismOperatorShardBinding> input =
          example_coord_relation_is_like_repartition();

      std::optional<ParallelismOperatorShardSignatureInstance> result =
          ParallelismOperatorShardSignatureInstance::try_from_binding_set(
              input);
      std::optional<ParallelismOperatorShardSignatureInstance> correct =
          ParallelismOperatorShardSignatureInstance::from_binding_set(input);

      CHECK(result == correct);
    }

    SUBCASE("coord relation is like Combine") {
      std::set<ParallelismOperatorShardBinding> input =
          example_coord_relation_is_like_combine();

      std::optional<ParallelismOperatorShardSignatureInstance> result =
          ParallelismOperatorShardSignatureInstance::try_from_binding_set(
              input);
      std::optional<ParallelismOperatorShardSignatureInstance> correct =
          ParallelismOperatorShardSignatureInstance::from_binding_set(input);

      CHECK(result == correct);
    }

    SUBCASE("coord relation is like Replicate") {
      std::set<ParallelismOperatorShardBinding> input =
          example_coord_relation_is_like_replicate();

      std::optional<ParallelismOperatorShardSignatureInstance> result =
          ParallelismOperatorShardSignatureInstance::try_from_binding_set(
              input);
      std::optional<ParallelismOperatorShardSignatureInstance> correct =
          ParallelismOperatorShardSignatureInstance::from_binding_set(input);

      CHECK(result == correct);
    }

    SUBCASE("coord relation is like Reduction") {
      std::set<ParallelismOperatorShardBinding> input =
          example_coord_relation_is_like_reduction();

      std::optional<ParallelismOperatorShardSignatureInstance> result =
          ParallelismOperatorShardSignatureInstance::try_from_binding_set(
              input);
      std::optional<ParallelismOperatorShardSignatureInstance> correct =
          ParallelismOperatorShardSignatureInstance::from_binding_set(input);

      CHECK(result == correct);
    }
  }
}
