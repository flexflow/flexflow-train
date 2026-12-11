#include "op-attrs/bounded_parallel_tensor_space_coordinate.h"
#include "op-attrs/ff_ordered/ff_ordered_transform.h"
#include "op-attrs/parallel_tensor_dim_degrees.h"
#include "op-attrs/parallel_tensor_space_coordinate.h"
#include "utils/hash-utils.h"
#include "utils/hash/tuple.h"

namespace FlexFlow {

BoundedParallelTensorSpaceCoordinate::BoundedParallelTensorSpaceCoordinate(
    ParallelTensorSpaceCoordinate const &c, ParallelTensorDimDegrees const &b)
    : coord(c), bound(b) {
  ASSERT(parallel_tensor_space_contains_coord(this->bound, this->coord));
}

bool BoundedParallelTensorSpaceCoordinate::operator==(
    BoundedParallelTensorSpaceCoordinate const &other) const {
  return this->tie() == other.tie();
}

bool BoundedParallelTensorSpaceCoordinate::operator!=(
    BoundedParallelTensorSpaceCoordinate const &other) const {
  return this->tie() != other.tie();
}

bool BoundedParallelTensorSpaceCoordinate::operator<(
    BoundedParallelTensorSpaceCoordinate const &other) const {
  return this->tie() < other.tie();
}

bool BoundedParallelTensorSpaceCoordinate::operator>(
    BoundedParallelTensorSpaceCoordinate const &other) const {
  return this->tie() > other.tie();
}

bool BoundedParallelTensorSpaceCoordinate::operator<=(
    BoundedParallelTensorSpaceCoordinate const &other) const {
  return this->tie() <= other.tie();
}

bool BoundedParallelTensorSpaceCoordinate::operator>=(
    BoundedParallelTensorSpaceCoordinate const &other) const {
  return this->tie() >= other.tie();
}

ParallelTensorSpaceCoordinate const &
    BoundedParallelTensorSpaceCoordinate::get_coord() const {
  return this->coord;
}

ParallelTensorDimDegrees const &
    BoundedParallelTensorSpaceCoordinate::get_bound() const {
  return this->bound;
}

std::tuple<ParallelTensorSpaceCoordinate const &,
           ParallelTensorDimDegrees const &>
    BoundedParallelTensorSpaceCoordinate::tie() const {
  return std::tie(this->coord, this->bound);
}

nlohmann::json format_as(BoundedParallelTensorSpaceCoordinate const &c) {
  nlohmann::json j = c;
  return j;
}

std::ostream &operator<<(std::ostream &s,
                         BoundedParallelTensorSpaceCoordinate const &x) {
  return (s << fmt::to_string(x));
}

BoundedParallelTensorSpaceCoordinate
    bounded_parallel_tensor_space_coordinate_remove_trailing_dims(
        BoundedParallelTensorSpaceCoordinate const &input,
        FFOrdered<BoundedComponent> const &trailing_dims) {
  FFOrdered<nonnegative_int> trailing_dim_components = ff_ordered_transform(
      trailing_dims, [&](BoundedComponent const &d) -> nonnegative_int {
        return d.get_component();
      });

  FFOrdered<positive_int> trailing_dim_degrees = ff_ordered_transform(
      trailing_dims,
      [&](BoundedComponent const &d) -> positive_int { return d.get_bound(); });

  return BoundedParallelTensorSpaceCoordinate{
      /*coord=*/parallel_tensor_space_coordinate_remove_trailing_dims(
          input.get_coord(), trailing_dim_components),
      /*bound=*/
      parallel_tensor_dim_degrees_remove_trailing_dims(input.get_bound(),
                                                       trailing_dim_degrees),
  };
}

BoundedParallelTensorSpaceCoordinate
    bounded_parallel_tensor_space_coordinate_append_trailing_dims(
        BoundedParallelTensorSpaceCoordinate const &input,
        FFOrdered<BoundedComponent> const &trailing_dims) {
  FFOrdered<nonnegative_int> trailing_dim_components = ff_ordered_transform(
      trailing_dims, [&](BoundedComponent const &d) -> nonnegative_int {
        return d.get_component();
      });

  FFOrdered<positive_int> trailing_dim_degrees = ff_ordered_transform(
      trailing_dims,
      [&](BoundedComponent const &d) -> positive_int { return d.get_bound(); });

  return BoundedParallelTensorSpaceCoordinate{
      /*coord=*/parallel_tensor_space_coordinate_append_trailing_dims(
          input.get_coord(), trailing_dim_components),
      /*bound=*/
      parallel_tensor_dim_degrees_append_trailing_dims(input.get_bound(),
                                                       trailing_dim_degrees),
  };
}

BoundedParallelTensorSpaceCoordinate
    make_bounded_parallel_tensor_space_coordinate_from_components(
        BoundedComponent const &sum_component,
        BoundedComponent const &discard_copy_component,
        FFOrdered<BoundedComponent> const &shard_components) {
  auto get_component = [&](BoundedComponent const &x) -> nonnegative_int {
    return x.get_component();
  };

  auto get_bound = [&](BoundedComponent const &x) -> positive_int {
    return x.get_bound();
  };

  ParallelTensorSpaceCoordinate coord = ParallelTensorSpaceCoordinate{
      /*sum_component=*/get_component(sum_component),
      /*discard_copy_component=*/get_component(discard_copy_component),
      /*shard_components=*/
      ff_ordered_transform(shard_components, get_component),
  };

  ParallelTensorDimDegrees bound = ParallelTensorDimDegrees{
      /*sum_degree=*/SumDegree{get_bound(sum_component)},
      /*discard_copy_degree=*/
      DiscardCopyDegree{get_bound(discard_copy_component)},
      /*shard_degrees=*/ff_ordered_transform(shard_components, get_bound),
  };

  return BoundedParallelTensorSpaceCoordinate{
      /*coord=*/coord,
      /*bound=*/bound,
  };
}

} // namespace FlexFlow

namespace std {

size_t hash<::FlexFlow::BoundedParallelTensorSpaceCoordinate>::operator()(
    ::FlexFlow::BoundedParallelTensorSpaceCoordinate const &x) const {
  return ::FlexFlow::get_std_hash(x.tie());
}

} // namespace std

namespace nlohmann {

::FlexFlow::BoundedParallelTensorSpaceCoordinate
    adl_serializer<::FlexFlow::BoundedParallelTensorSpaceCoordinate>::from_json(
        json const &j) {

  return ::FlexFlow::BoundedParallelTensorSpaceCoordinate{
      /*coord=*/j.at("coord")
          .template get<::FlexFlow::ParallelTensorSpaceCoordinate>(),
      /*bound=*/
      j.at("bound").template get<::FlexFlow::ParallelTensorDimDegrees>(),
  };
}

void adl_serializer<::FlexFlow::BoundedParallelTensorSpaceCoordinate>::to_json(
    json &j, ::FlexFlow::BoundedParallelTensorSpaceCoordinate const &x) {
  j["__type"] = "BoundedParallelTensorSpaceCoordinate";
  j["coord"] = x.get_coord();
  j["bound"] = x.get_bound();
}

} // namespace nlohmann

namespace rc {

Gen<::FlexFlow::BoundedParallelTensorSpaceCoordinate>
    Arbitrary<::FlexFlow::BoundedParallelTensorSpaceCoordinate>::arbitrary() {
  using namespace FlexFlow;

  return gen::apply(
      make_bounded_parallel_tensor_space_coordinate_from_components,
      gen::arbitrary<BoundedComponent>(),
      gen::arbitrary<BoundedComponent>(),
      gen::arbitrary<FFOrdered<BoundedComponent>>());
}

} // namespace rc
