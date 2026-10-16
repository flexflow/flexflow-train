#include "pcg/parallel_computation_graph/generate_weight_transform.h"
#include "test/utils/doctest/fmt/set.h"
#include <doctest/doctest.h>

using namespace ::FlexFlow;

TEST_SUITE(FF_TEST_SUITE) {
  TEST_CASE("generate_weight_transform") {
    auto mk_degrees = [&](int sum_degree,
                          int discard_copy_degree,
                          int shard_degree1,
                          int shard_degree2,
                          int shard_degree3) -> ParallelTensorDimDegrees {
      return ParallelTensorDimDegrees{
          /*sum_degree=*/SumDegree{positive_int{sum_degree}},
          /*discard_copy_degree=*/
          DiscardCopyDegree{positive_int{discard_copy_degree}},
          /*shard_degrees=*/
          FFOrdered<positive_int>{
              positive_int{shard_degree1},
              positive_int{shard_degree2},
              positive_int{shard_degree3},
          },
      };
    };

    SUBCASE("identity transform") {
      ParallelTensorDimDegrees goal = mk_degrees(1, 1, 1, 1, 1);

      std::set<ParallelOpAttrs> result = generate_weight_transform(goal);
      std::set<ParallelOpAttrs> correct = {};

      CHECK(result == correct);
    }

    SUBCASE("shard degree") {
      ParallelTensorDimDegrees goal = mk_degrees(1, 1, 1, 4, 1);

      std::set<ParallelOpAttrs> result = generate_weight_transform(goal);
      std::set<ParallelOpAttrs> correct = {
          ParallelOpAttrs{
              RepartitionAttrs{
                  /*repartition_dim=*/ff_dim_t{1_n},
                  /*repartition_degree=*/4_ge2,
              },
          },
      };

      CHECK(result == correct);
    }

    SUBCASE("discard copy degree") {
      ParallelTensorDimDegrees goal = mk_degrees(1, 5, 1, 1, 1);

      std::set<ParallelOpAttrs> result = generate_weight_transform(goal);
      std::set<ParallelOpAttrs> correct = {
          ParallelOpAttrs{
              ReplicateAttrs{
                  /*replicate_degree=*/5_ge2,
              },
          },
      };

      CHECK(result == correct);
    }

    SUBCASE("sum degree") {
      ParallelTensorDimDegrees goal = mk_degrees(2, 1, 1, 1, 1);

      CHECK_THROWS(generate_weight_transform(goal));
    }

    SUBCASE("multiple degrees") {
      ParallelTensorDimDegrees goal = mk_degrees(1, 4, 2, 4, 3);

      std::set<ParallelOpAttrs> result = generate_weight_transform(goal);
      std::set<ParallelOpAttrs> correct = {
          ParallelOpAttrs{
              ReplicateAttrs{
                  /*replicate_degree=*/4_ge2,
              },
          },
          ParallelOpAttrs{
              RepartitionAttrs{
                  /*repartition_dim=*/ff_dim_t{0_n},
                  /*repartition_degree=*/2_ge2,
              },
          },
          ParallelOpAttrs{
              RepartitionAttrs{
                  /*repartition_dim=*/ff_dim_t{1_n},
                  /*repartition_degree=*/4_ge2,
              },
          },
          ParallelOpAttrs{
              RepartitionAttrs{
                  /*repartition_dim=*/ff_dim_t{2_n},
                  /*repartition_degree=*/3_ge2,
              },
          },
      };

      CHECK(result == correct);
    }
  }
}
