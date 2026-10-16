#include "kernels/reverse_kernels_cpu.h"
#include "kernels/datatype_dispatch.h"
#include <vector>

namespace FlexFlow {

template <DataType DT>
struct CPUReverseForwardKernel {
  void operator()(ReverseAttrs const &attrs,
                  GenericTensorAccessorR const &input,
                  GenericTensorAccessorW const &output) {
    positive_int reverse_axis_size = dim_at_idx(input.shape.dims, attrs.axis);

    for (TensorDimsCoord const &input_coord :
         get_tensor_dims_coord_set(input.shape.dims)) {
      nonnegative_int input_reverse_axis_coord =
          input_coord.ff_ordered.at(attrs.axis);

      TensorDimsCoord output_coord = input_coord;
      output_coord.ff_ordered.at(attrs.axis) =
          nonnegative_int{reverse_axis_size.int_from_positive_int() -
                          input_reverse_axis_coord.unwrap_nonnegative() - 1};

      output.at<DT>(output_coord) = input.at<DT>(input_coord);
    }
  }
};

void reverse_cpu_forward_kernel(ReverseAttrs const &attrs,
                                GenericTensorAccessorR const &input,
                                GenericTensorAccessorW const &output) {
  DataTypeDispatch1<CPUReverseForwardKernel>{}(
      input.shape.data_type, attrs, input, output);
}

void reverse_cpu_backward_kernel(ReverseAttrs const &attrs,
                                 GenericTensorAccessorR const &output_grad,
                                 GenericTensorAccessorW const &input_grad) {
  DataTypeDispatch1<CPUReverseForwardKernel>{}(
      output_grad.shape.data_type, attrs, output_grad, input_grad);
}

} // namespace FlexFlow
