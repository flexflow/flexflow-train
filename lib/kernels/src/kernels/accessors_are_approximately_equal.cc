#include "kernels/accessors_are_approximately_equal.h"
#include "kernels/map_tensor_accessors.h"
#include "kernels/tensor_accessor_binary_ops.h"
#include "kernels/tensor_accessor_reductions.h"
#include "kernels/values_are_approximately_equal.h"

namespace FlexFlow {

template <DataType DT>
struct AccessorsAreApproximatelyEqual {
  bool operator()(GenericTensorAccessorR const &accessor_a,
                  GenericTensorAccessorR const &accessor_b,
                  std::optional<float> relative_error_allowed) {
    using T = real_type_t<DT>;

    TensorShape shape = require_same(accessor_a.shape, accessor_b.shape);

    for (TensorDimsCoord const &coord : get_tensor_dims_coord_set(shape.dims)) {
      T val_a = accessor_a.at<DT>(coord);
      T val_b = accessor_b.at<DT>(coord);
      if (!values_are_approximately_equal(
              val_a, val_b, relative_error_allowed)) {
        return false;
      }
    }

    return true;
  }
};

bool accessors_are_approximately_equal(
    GenericTensorAccessorR const &accessor_a,
    GenericTensorAccessorR const &accessor_b,
    std::optional<float> relative_error_allowed) {
  TensorShape shape = require_same(accessor_a.shape, accessor_b.shape);

  return DataTypeDispatch1<AccessorsAreApproximatelyEqual>{}(
      shape.data_type, accessor_a, accessor_b, relative_error_allowed);
}

} // namespace FlexFlow
