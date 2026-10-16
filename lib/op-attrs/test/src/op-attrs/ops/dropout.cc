#include "op-attrs/ops/dropout.h"
#include "op-attrs/parallel_tensor_shape.h"
#include "test/utils/doctest/fmt/optional.h"
#include "utils/expected.h"
#include "utils/fmt/expected.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("dropout_get_output_shape") {
    DropoutAttrs attrs = DropoutAttrs{
        /*rate=*/0.5,
        /*seed=*/1,
    };

    TensorShape input = TensorShape{
        TensorDims{FFOrdered{
            12_p,
            14_p,
            16_p,
        }},
        DataType::FLOAT,
    };

    TensorShape result = dropout_get_output_shape(attrs, input);
    TensorShape correct = input;

    CHECK(result == correct);
  }

  TEST_CASE("dropout_get_output_parallel_dim_degrees") {
    DropoutAttrs attrs = DropoutAttrs{
        /*rate=*/0.5,
        /*seed=*/1,
    };

    auto mk_degrees = [&](int o_sum, int o_eq, int o0, int o1, int o2)
        -> ParallelTensorDimDegrees {
      return ParallelTensorDimDegrees{
          /*sum_degree=*/SumDegree{positive_int{o_sum}},
          /*discard_copy_degree=*/DiscardCopyDegree{positive_int{o_eq}},
          /*shard_degrees=*/
          FFOrdered<positive_int>{
              positive_int{o0},
              positive_int{o1},
              positive_int{o2},
          },
      };
    };

    SUBCASE("partition parallelism (allowed)") {
      ParallelTensorDimDegrees input = mk_degrees(1, 1, 2, 1, 4);

      ParallelTensorDimDegrees result =
          dropout_get_output_parallel_dim_degrees(attrs, input);

      ParallelTensorDimDegrees correct = mk_degrees(1, 1, 2, 1, 4);

      CHECK(result == correct);
    }

    SUBCASE("sum parallelism (not allowed)") {
      ParallelTensorDimDegrees input = mk_degrees(2, 1, 1, 1, 1);

      CHECK_THROWS(dropout_get_output_parallel_dim_degrees(attrs, input));
    }

    SUBCASE("discard copy parallelism (not allowed)") {
      ParallelTensorDimDegrees input = mk_degrees(1, 2, 1, 1, 1);

      CHECK_THROWS(dropout_get_output_parallel_dim_degrees(attrs, input));
    }
  }
}
