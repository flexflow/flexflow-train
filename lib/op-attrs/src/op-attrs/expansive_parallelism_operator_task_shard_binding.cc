#include "op-attrs/expansive_parallelism_operator_task_shard_binding.h"
#include "utils/containers/require_no_duplicates.h"
#include "utils/containers/transform.h"
#include "utils/containers/zip_with_strict.h"

namespace FlexFlow {

std::set<ParallelismOperatorTaskShardBinding>
    task_shard_binding_set_for_expansive_shard_binding(
        ExpansiveParallelismOperatorTaskShardBinding const &b) {
  return require_no_duplicates(
      zip_with_strict(b.output_coords,
                      b.task_coords,
                      [&](ParallelTensorSpaceCoordinate const &output_coord,
                          TaskSpaceCoordinate const &task_space_coord)
                          -> ParallelismOperatorTaskShardBinding {
                        return ParallelismOperatorTaskShardBinding{
                            /*input_coord=*/b.input_coord,
                            /*output_coord=*/output_coord,
                            /*task_coord=*/task_space_coord,
                        };
                      }));
}

} // namespace FlexFlow
