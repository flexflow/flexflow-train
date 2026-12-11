#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_BOUNDED_PARALLEL_TENSOR_SPACE_COORDINATE_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_BOUNDED_PARALLEL_TENSOR_SPACE_COORDINATE_H

#include "op-attrs/parallel_tensor_dim_degrees.dtg.h"
#include "op-attrs/parallel_tensor_space_coordinate.dtg.h"
#include "utils/orthotope/bounded_component.h"

namespace FlexFlow {

struct BoundedParallelTensorSpaceCoordinate {
public:
  BoundedParallelTensorSpaceCoordinate() = delete;
  explicit BoundedParallelTensorSpaceCoordinate(
      ParallelTensorSpaceCoordinate const &coord,
      ParallelTensorDimDegrees const &bound);

  [[nodiscard]] bool
      operator==(BoundedParallelTensorSpaceCoordinate const &) const;
  [[nodiscard]] bool
      operator!=(BoundedParallelTensorSpaceCoordinate const &) const;

  [[nodiscard]] bool
      operator<(BoundedParallelTensorSpaceCoordinate const &) const;
  [[nodiscard]] bool
      operator>(BoundedParallelTensorSpaceCoordinate const &) const;
  [[nodiscard]] bool
      operator<=(BoundedParallelTensorSpaceCoordinate const &) const;
  [[nodiscard]] bool
      operator>=(BoundedParallelTensorSpaceCoordinate const &) const;

  [[nodiscard]] ParallelTensorSpaceCoordinate const &get_coord() const;
  [[nodiscard]] ParallelTensorDimDegrees const &get_bound() const;

private:
  ParallelTensorSpaceCoordinate coord;
  ParallelTensorDimDegrees bound;

private:
  [[nodiscard]] std::tuple<decltype(coord) const &, decltype(bound) const &>
      tie() const;

  friend ::std::hash<::FlexFlow::BoundedParallelTensorSpaceCoordinate>;
};

nlohmann::json format_as(BoundedParallelTensorSpaceCoordinate const &);
std::ostream &operator<<(std::ostream &,
                         BoundedParallelTensorSpaceCoordinate const &);

BoundedParallelTensorSpaceCoordinate
    bounded_parallel_tensor_space_coordinate_remove_trailing_dims(
        BoundedParallelTensorSpaceCoordinate const &input,
        FFOrdered<BoundedComponent> const &trailing_dims);

BoundedParallelTensorSpaceCoordinate
    bounded_parallel_tensor_space_coordinate_append_trailing_dims(
        BoundedParallelTensorSpaceCoordinate const &input,
        FFOrdered<BoundedComponent> const &trailing_dims);

BoundedParallelTensorSpaceCoordinate
    make_bounded_parallel_tensor_space_coordinate_from_components(
        BoundedComponent const &sum_component,
        BoundedComponent const &discard_copy_component,
        FFOrdered<BoundedComponent> const &shard_components);

} // namespace FlexFlow

namespace std {

template <>
struct hash<::FlexFlow::BoundedParallelTensorSpaceCoordinate> {
  size_t operator()(
      ::FlexFlow::BoundedParallelTensorSpaceCoordinate const &) const;
};

} // namespace std

namespace nlohmann {

template <>
struct adl_serializer<::FlexFlow::BoundedParallelTensorSpaceCoordinate> {
  static ::FlexFlow::BoundedParallelTensorSpaceCoordinate
      from_json(json const &);
  static void to_json(json &,
                      ::FlexFlow::BoundedParallelTensorSpaceCoordinate const &);
};

} // namespace nlohmann

namespace rc {

template <>
struct Arbitrary<::FlexFlow::BoundedParallelTensorSpaceCoordinate> {
  static Gen<::FlexFlow::BoundedParallelTensorSpaceCoordinate> arbitrary();
};

} // namespace rc

#endif
