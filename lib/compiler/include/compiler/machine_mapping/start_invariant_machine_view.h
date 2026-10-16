#ifndef _FLEXFLOW_LIB_COMPILER_INCLUDE_COMPILER_MACHINE_MAPPING_START_INVARIANT_MACHINE_VIEW_H
#define _FLEXFLOW_LIB_COMPILER_INCLUDE_COMPILER_MACHINE_MAPPING_START_INVARIANT_MACHINE_VIEW_H

#include "compiler/machine_mapping/machine_view.dtg.h"
#include "compiler/machine_mapping/start_invariant_machine_view.dtg.h"
#include "op-attrs/operator_task_space.dtg.h"
#include "op-attrs/task_space_coordinate.dtg.h"
#include "pcg/machine_compute_resource_slice.dtg.h"
#include "pcg/machine_compute_specification.dtg.h"
#include "pcg/machine_space_2d_offset.h"
#include "pcg/unresolved_machine_space_offset.dtg.h"
#include <optional>

namespace FlexFlow {

MachineView
    machine_view_from_start_invariant(StartInvariantMachineView const &mv,
                                      MachineSpaceCoordinate const &start);
StartInvariantMachineView
    start_invariant_from_machine_view(MachineView const &mv);

nonnegative_int
    get_expected_task_space_num_dims(StartInvariantMachineView const &);

std::vector<stride_t>
    start_invariant_mv_get_strides(StartInvariantMachineView const &mv);

StartInvariantMachineView
    start_invariant_machine_view_from_strides_and_machine_spec_dimensions(
        std::vector<stride_t> const &strides,
        std::vector<MachineSpecificationDimension> const &dims);

UnresolvedMachineSpaceOffset
    get_unresolved_machine_space_offset(OperatorTaskSpace const &task,
                                        StartInvariantMachineView const &mv,
                                        TaskSpaceCoordinate const &coordinates);

std::set<UnresolvedMachineSpaceOffset>
    get_unresolved_machine_space_offsets(OperatorTaskSpace const &task,
                                         StartInvariantMachineView const &mv);

} // namespace FlexFlow

#endif
