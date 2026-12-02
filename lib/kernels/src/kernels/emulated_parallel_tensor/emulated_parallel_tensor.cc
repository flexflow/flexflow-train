#include "kernels/emulated_parallel_tensor/emulated_parallel_tensor.h"
#include "kernels/accessors_are_approximately_equal.h"
#include "kernels/accessors_are_equal.h"
#include "kernels/create_random_filled_accessor.h"
#include "kernels/format_accessor_contents.h"
#include "op-attrs/parallel_tensor_dim_degrees.h"
#include "op-attrs/parallel_tensor_dims.h"
#include "op-attrs/parallel_tensor_shape.h"
#include "op-attrs/parallel_tensor_space_coordinate.h"
#include "utils/containers/all_of.h"
#include "utils/containers/filter_keys.h"
#include "utils/containers/generate_map.h"
#include "utils/containers/require_all_same1.h"
#include "utils/optional.h"

namespace FlexFlow {

EmulatedParallelTensor::EmulatedParallelTensor(
    std::map<ParallelTensorSpaceCoordinate, GenericTensorAccessorR> const &m)
    : piece_map(m) {
  std::set<ParallelTensorSpaceCoordinate> coords = keys(m);
  ASSERT(parallel_tensor_coord_set_is_orthotopic(coords),
         fmt::format("Coord set is not orthotopic: {}", coords));

  TensorShape piece_shape = require_all_same1(
      transform(values(m), [&](GenericTensorAccessorR const &t) -> TensorShape {
        return t.shape;
      }));

  num_tensor_dims_t piece_shape_num_dims = get_num_dims(piece_shape.dims);
  num_tensor_dims_t coords_num_dims =
      num_tensor_dims_from_num_ptensor_shard_dims(
          require_all_same1(transform(coords, ptensor_coord_num_shard_dims)));

  ASSERT(piece_shape_num_dims == coords_num_dims);
}

EmulatedParallelTensor EmulatedParallelTensor::from_piece_map(
    std::map<ParallelTensorSpaceCoordinate, GenericTensorAccessorR> const
        &piece_map) {
  return EmulatedParallelTensor{piece_map};
}

GenericTensorAccessorR const &
    EmulatedParallelTensor::at(ParallelTensorSpaceCoordinate const &c) const {
  return this->piece_map.at(c);
}

ParallelTensorShape EmulatedParallelTensor::get_shape() const {
  TensorShape piece_shape = require_all_same1(transform(
      values(this->piece_map),
      [&](GenericTensorAccessorR const &t) -> TensorShape { return t.shape; }));

  ParallelTensorDimDegrees dim_degrees = assert_unwrap(
      strict_parallel_tensor_dim_degrees_for_coord_set(keys(this->piece_map)));

  return parallel_tensor_shape_from_dim_degrees_and_piece_shape(dim_degrees,
                                                                piece_shape);
}

std::set<ParallelTensorSpaceCoordinate>
    EmulatedParallelTensor::get_coord_set() const {
  return keys(this->piece_map);
}

std::map<ParallelTensorSpaceCoordinate, GenericTensorAccessorR> const &
    EmulatedParallelTensor::get_piece_map() const {
  return this->piece_map;
}

EmulatedParallelTensor EmulatedParallelTensor::restricted_to(
    ParallelTensorSpaceCoordinateInterval const &interval) const {
  ParallelTensorSpaceCoordinateInterval my_interval =
      parallel_tensor_space_coordinate_interval_from_from_dim_degrees(
          get_parallel_degrees(this->get_shape()));

  return EmulatedParallelTensor::from_piece_map(
      filtermap_keys(this->piece_map,
                     [&](ParallelTensorSpaceCoordinate const &c)
                         -> std::optional<ParallelTensorSpaceCoordinate> {
                       if (interval.contains(c)) {
                         return c - interval.get_inclusive_lower_bound() +
                                my_interval.get_inclusive_lower_bound();
                       } else {
                         return std::nullopt;
                       }
                     }));
}

EmulatedParallelTensor random_emulated_parallel_tensor_of_shape(
    ParallelTensorShape const &pt_shape, Allocator &allocator, int seed) {
  std::mt19937 gen(seed);

  TensorShape shard_shape = get_piece_shape(pt_shape);

  auto without_discard_copy = [&](ParallelTensorSpaceCoordinate const &c)
      -> ParallelTensorSpaceCoordinate {
    ParallelTensorSpaceCoordinate result = c;
    result.discard_copy_component = 0_n;
    return result;
  };

  std::set<ParallelTensorSpaceCoordinate> points =
      get_parallel_tensor_space_coordinates(get_parallel_degrees(pt_shape));

  std::set<ParallelTensorSpaceCoordinate> core_points =
      transform(points, without_discard_copy);

  std::map<ParallelTensorSpaceCoordinate, GenericTensorAccessorR> core_shards =
      generate_map(core_points,
                   [&](ParallelTensorSpaceCoordinate const &c)
                       -> GenericTensorAccessorR {
                     return create_random_filled_accessor_r_with_gen(
                         /*shape=*/shard_shape,
                         /*allocator=*/allocator,
                         /*gen=*/gen);
                   });

  return EmulatedParallelTensor::from_piece_map(generate_map(
      points,
      [&](ParallelTensorSpaceCoordinate const &c) -> GenericTensorAccessorR {
        return core_shards.at(without_discard_copy(c));
      }));
}

ParallelTensorDimDegrees
    emulated_parallel_tensor_get_dim_degrees(EmulatedParallelTensor const &t) {
  return get_parallel_degrees(t.get_shape());
}

bool emulated_parallel_tensors_are_equal(EmulatedParallelTensor const &lhs,
                                         EmulatedParallelTensor const &rhs) {
  std::set<ParallelTensorSpaceCoordinate> lhs_coords = lhs.get_coord_set();
  std::set<ParallelTensorSpaceCoordinate> rhs_coords = rhs.get_coord_set();

  if (lhs_coords != rhs_coords) {
    return false;
  }

  return all_of(require_same(lhs_coords, rhs_coords),
                [&](ParallelTensorSpaceCoordinate const &c) -> bool {
                  return accessors_are_equal(lhs.at(c), rhs.at(c));
                });
}

bool emulated_parallel_tensors_are_approximately_equal(
    EmulatedParallelTensor const &lhs,
    EmulatedParallelTensor const &rhs,
    std::optional<float> relative_error_allowed) {
  std::set<ParallelTensorSpaceCoordinate> lhs_coords = lhs.get_coord_set();
  std::set<ParallelTensorSpaceCoordinate> rhs_coords = rhs.get_coord_set();

  if (lhs_coords != rhs_coords) {
    return false;
  }

  return all_of(require_same(lhs_coords, rhs_coords),
                [&](ParallelTensorSpaceCoordinate const &c) -> bool {
                  return accessors_are_approximately_equal(
                      lhs.at(c), rhs.at(c), relative_error_allowed);
                });
}

std::string format_emulated_parallel_tensor(EmulatedParallelTensor const &t) {
  std::ostringstream oss;
  for (auto const &[coord, tensor] : t.get_piece_map()) {
    oss << coord << std::endl
        << format_accessor_r_contents(tensor) << std::endl;
  }

  return oss.str();
}

} // namespace FlexFlow
