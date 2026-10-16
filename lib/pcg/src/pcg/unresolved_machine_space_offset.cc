#include "pcg/unresolved_machine_space_offset.h"
#include "pcg/machine_space_2d_offset.h"
#include "utils/overload.h"

namespace FlexFlow {

MachineSpaceCoordinate offset_machine_space_coordinate_by_unresolved(
    MachineComputeResourceSlice const &machine_space,
    MachineSpaceCoordinate const &coord,
    UnresolvedMachineSpaceOffset const &offset) {
  return offset.visit<MachineSpaceCoordinate>(overload{
      [&](MachineSpace2dOffset const &standard_offset)
          -> MachineSpaceCoordinate {
        return offset_machine_space_coordinate_by(coord, standard_offset);
      },
      [&](MachineSpace1dOffset const &flat_offset) -> MachineSpaceCoordinate {
        nonnegative_int flattened_coord =
            coord.node_idx * machine_space.num_gpus_per_node + coord.device_idx;

        nonnegative_int offset_flattened_coord = nonnegative_int{
            flattened_coord + flat_offset.offset,
        };

        return MachineSpaceCoordinate{
            /*node_idx=*/offset_flattened_coord /
                machine_space.num_gpus_per_node,
            /*device_idx=*/offset_flattened_coord %
                machine_space.num_gpus_per_node,
        };
      }});
}

} // namespace FlexFlow
