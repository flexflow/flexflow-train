#include "op-attrs/get_operator_space_to_parallel_tensor_space_mappings.h"
#include "test/utils/doctest/fmt/set.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("get_operator_to_ptensor_mappings_for_role") {

    SUBCASE("operator = Repartition") {
      PCGOperatorAttrs op_attrs = PCGOperatorAttrs{
          RepartitionAttrs{
              /*repartition_dim=*/ff_dim_t{1_n},
              /*repartition_degree=*/3_ge2,
          },
      };

      std::map<TensorSlotName, ParallelTensorDimDegrees> input_degrees = {
          {
              TensorSlotName::INPUT,
              ParallelTensorDimDegrees{
                  /*sum_degree=*/SumDegree{1_p},
                  /*discard_copy_degree=*/DiscardCopyDegree{1_p},
                  /*shard_degrees=*/
                  FFOrdered<positive_int>{
                      1_p,
                      1_p,
                      1_p,
                  },
              },
          },
      };

      SUBCASE("role = INPUT") {
        std::map<TensorSlotName, OperatorSpaceToParallelTensorSpaceMapping>
            result = get_operator_to_ptensor_mappings_for_role(
                op_attrs, input_degrees, TensorRole::INPUT);

        std::set<TensorSlotName> result_keys = keys(result);
        std::set<TensorSlotName> correct_keys = {TensorSlotName::INPUT};

        CHECK(result_keys == correct_keys);
      }

      SUBCASE("role = WEIGHT") {
        std::map<TensorSlotName, OperatorSpaceToParallelTensorSpaceMapping>
            result = get_operator_to_ptensor_mappings_for_role(
                op_attrs, input_degrees, TensorRole::WEIGHT);

        std::set<TensorSlotName> result_keys = keys(result);
        std::set<TensorSlotName> correct_keys = {};

        CHECK(result_keys == correct_keys);
      }

      SUBCASE("role = OUTPUT") {
        std::map<TensorSlotName, OperatorSpaceToParallelTensorSpaceMapping>
            result = get_operator_to_ptensor_mappings_for_role(
                op_attrs, input_degrees, TensorRole::OUTPUT);

        std::set<TensorSlotName> result_keys = keys(result);
        std::set<TensorSlotName> correct_keys = {TensorSlotName::OUTPUT};

        CHECK(result_keys == correct_keys);
      }
    }
  }
}
