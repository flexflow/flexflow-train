#include "op-attrs/contractive_parallelism_operator_task_shard_binding.h"
#include "utils/containers/set_of.h"
#include "utils/containers/transform.h"

namespace FlexFlow {

std::set<ParallelismOperatorTaskShardBinding>
    task_shard_binding_set_for_contractive_shard_binding(
        ContractiveParallelismOperatorTaskShardBinding const &b) {
  return transform(set_of(b.input_coords),
                   [&](ParallelTensorSpaceCoordinate const &input_coord)
                       -> ParallelismOperatorTaskShardBinding {
                     return ParallelismOperatorTaskShardBinding{
                         /*input_coord=*/input_coord,
                         /*output_coord=*/b.output_coord,
                         /*task_coord=*/b.task_coord,
                     };
                   });
}

} // namespace FlexFlow
