#ifndef _FLEXFLOW_LIB_KERNELS_INCLUDE_KERNELS_EMULATED_PARALLEL_TENSOR_EMULATED_PARALLEL_TENSOR_H
#define _FLEXFLOW_LIB_KERNELS_INCLUDE_KERNELS_EMULATED_PARALLEL_TENSOR_EMULATED_PARALLEL_TENSOR_H

#include "kernels/allocation.h"
#include "op-attrs/parallel_tensor_dim_degrees.dtg.h"
#include "op-attrs/parallel_tensor_shape.dtg.h"
#include "op-attrs/parallel_tensor_space_coordinate.dtg.h"
#include "op-attrs/parallel_tensor_space_coordinate_interval.h"

namespace FlexFlow {

struct EmulatedParallelTensor {
public:
  EmulatedParallelTensor() = delete;

  static EmulatedParallelTensor from_piece_map(
      std::map<ParallelTensorSpaceCoordinate, GenericTensorAccessorR> const
          &piece_map);

  GenericTensorAccessorR const &at(ParallelTensorSpaceCoordinate const &) const;

  [[nodiscard]] ParallelTensorShape get_shape() const;

  [[nodiscard]] std::set<ParallelTensorSpaceCoordinate> get_coord_set() const;

  [[nodiscard]] std::map<ParallelTensorSpaceCoordinate,
                         GenericTensorAccessorR> const &
      get_piece_map() const;

  EmulatedParallelTensor
      restricted_to(ParallelTensorSpaceCoordinateInterval const &) const;

private:
  explicit EmulatedParallelTensor(
      std::map<ParallelTensorSpaceCoordinate, GenericTensorAccessorR> const
          &piece_map);

private:
  std::map<ParallelTensorSpaceCoordinate, GenericTensorAccessorR> piece_map;
};

EmulatedParallelTensor random_emulated_parallel_tensor_of_shape(
    ParallelTensorShape const &, Allocator &allocator, int seed);

ParallelTensorDimDegrees
    emulated_parallel_tensor_get_dim_degrees(EmulatedParallelTensor const &);

bool emulated_parallel_tensors_are_equal(EmulatedParallelTensor const &,
                                         EmulatedParallelTensor const &);

bool emulated_parallel_tensors_are_approximately_equal(
    EmulatedParallelTensor const &lhs,
    EmulatedParallelTensor const &rhs,
    std::optional<float> relative_error_allowed = std::nullopt);

std::string format_emulated_parallel_tensor(EmulatedParallelTensor const &);

} // namespace FlexFlow

#endif
