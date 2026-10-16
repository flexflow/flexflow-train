#ifndef _FLEXFLOW_LIB_COMPILER_INCLUDE_COMPILER_MACHINE_MAPPING_MACHINE_VIEW_H
#define _FLEXFLOW_LIB_COMPILER_INCLUDE_COMPILER_MACHINE_MAPPING_MACHINE_VIEW_H

#include "compiler/machine_mapping/machine_view.dtg.h"
#include "op-attrs/computation_graph_op_attrs.dtg.h"
#include "op-attrs/generic_operator_shard_binding.dtg.h"
#include "op-attrs/operator_task_space.dtg.h"
#include "op-attrs/parallel_tensor_dim_degrees.dtg.h"
#include "op-attrs/pcg_operator_attrs.dtg.h"
#include "op-attrs/task_space_coordinate.dtg.h"
#include "pcg/machine_compute_resource_slice.dtg.h"
#include "pcg/machine_compute_specification.dtg.h"
#include "pcg/mapped_parallel_computation_graph/generic_operator_mapped_task_group.h"
#include "pcg/operator_space_to_machine_space_mapping.dtg.h"
#include "utils/bidict/bidict.h"
#include <cstddef>
#include <optional>
#include <set>

namespace FlexFlow {

nonnegative_int mv_get_expected_task_space_num_dims(MachineView const &mv);

std::vector<stride_t> mv_get_strides(MachineView const &mv);

MachineView machine_view_2d_from_strides_and_machine_spec_dimensions(
    MachineSpaceCoordinate const &start,
    std::vector<stride_t> const &strides,
    std::vector<MachineSpecificationDimension> const &dims);

MachineSpaceCoordinate get_machine_space_coordinate(
    OperatorTaskSpace const &operator_task_space,
    MachineView const &machine_view,
    MachineComputeResourceSlice const &machine_space,
    TaskSpaceCoordinate const &task_space_coordinate);

TaskSpaceCoordinate mv_task_space_coord_for_machine_space_coord(
    MachineComputeResourceSlice const &machine_space,
    MachineView const &,
    OperatorTaskSpace const &,
    MachineSpaceCoordinate const &);

OperatorSpaceToMachineSpaceMapping get_coordinate_mapping_for_machine_view(
    OperatorTaskSpace const &operator_task_space,
    MachineComputeResourceSlice const &machine_space,
    MachineView const &machine_view);

std::set<MachineSpaceCoordinate> get_machine_space_coordinates(
    OperatorTaskSpace const &task,
    MachineComputeResourceSlice const &machine_space,
    MachineView const &mv);

MachineView make_1d_to_2d_machine_view(MachineSpaceCoordinate const &start,
                                       MachineSpecificationDimension const &dim,
                                       stride_t stride);

MachineView make_single_device_machine_view(MachineSpaceCoordinate const &);

GenericOperatorShardBinding
    generic_operator_mapped_shard_binding_from_machine_view(
        PCGOperatorAttrs const &op_attrs,
        std::map<TensorSlotName, ParallelTensorDimDegrees> const
            &inputs_dim_degrees,
        MachineView const &machine_view,
        MachineComputeResourceSlice const &machine_space,
        MachineSpaceCoordinate const &machine_space_coord);

GenericOperatorMappedTaskGroup
    generic_operator_mapped_task_group_from_machine_view(
        PCGOperatorAttrs const &,
        std::map<TensorSlotName, ParallelTensorDimDegrees> const &,
        MachineComputeResourceSlice const &machine_space,
        MachineView const &);

bidict<ParallelTensorSpaceCoordinate, MachineSpaceCoordinate>
    get_tensor_shard_to_device_coord_mapping(ComputationGraphOpAttrs const &,
                                             MachineView const &);

} // namespace FlexFlow

#endif
