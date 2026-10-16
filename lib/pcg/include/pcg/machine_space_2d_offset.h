#ifndef _FLEXFLOW_LIB_PCG_INCLUDE_PCG_MACHINE_SPACE_2D_OFFSET_H
#define _FLEXFLOW_LIB_PCG_INCLUDE_PCG_MACHINE_SPACE_2D_OFFSET_H

#include "pcg/machine_space_2d_offset.dtg.h"
#include "pcg/machine_space_coordinate.dtg.h"

namespace FlexFlow {

MachineSpace2dOffset get_machine_space_2d_offset_from_coordinate(
    MachineSpaceCoordinate const &start, MachineSpaceCoordinate const &coord);

MachineSpaceCoordinate
    offset_machine_space_coordinate_by(MachineSpaceCoordinate const &start,
                                       MachineSpace2dOffset const &offset);

} // namespace FlexFlow

#endif
