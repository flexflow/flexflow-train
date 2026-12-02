#include "pcg/file_format/v1/v1_mapped_operator_task_group.h"

namespace FlexFlow {

V1MappedOperatorTaskGroup to_v1(GenericOperatorMappedTaskGroup const &g) {
  return V1MappedOperatorTaskGroup{g.get_shard_bindings()};
}

GenericOperatorMappedTaskGroup from_v1(V1MappedOperatorTaskGroup const &v1) {
  return GenericOperatorMappedTaskGroup{v1.shard_bindings};
}

} // namespace FlexFlow
