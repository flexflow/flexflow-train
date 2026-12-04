#include "kernels/embedding_kernels_cpu.h"
#include "kernels/datatype_dispatch.h"
#include "kernels/fill_tensor_accessor.h"
#include "op-attrs/tensor_dims.h"
#include "op-attrs/tensor_dims_coord.h"
#include "utils/not_implemented.h"
#include "utils/optional.h"

namespace FlexFlow {

template <DataType I_DT, DataType O_DT, typename Enable = void>
struct CPUUnaggregatedEmbeddingForwardKernel {
  void operator()(GenericTensorAccessorR const &input,
                  GenericTensorAccessorR const &weights,
                  GenericTensorAccessorW const &output) {
    PANIC(fmt::format("Embedding does not support the pair of datatypes "
                      "(input, output) = ({}, {})",
                      I_DT,
                      O_DT));
  }
};

template <DataType I_DT, DataType O_DT>
struct CPUUnaggregatedEmbeddingForwardKernel<
    I_DT,
    O_DT,
    typename std::enable_if_t<
        (I_DT == DataType::INT32 || I_DT == DataType::INT64) &&
        (O_DT == DataType::HALF || O_DT == DataType::FLOAT ||
         O_DT == DataType::DOUBLE)>> {
  void operator()(GenericTensorAccessorR const &input,
                  GenericTensorAccessorR const &weights,
                  GenericTensorAccessorW const &output) {
    using I_T = real_type_t<I_DT>;
    using O_T = real_type_t<O_DT>;

    ASSERT(input.device_type == DeviceType::CPU);
    ASSERT(weights.device_type == DeviceType::CPU);
    ASSERT(output.device_type == DeviceType::CPU);

    ASSERT(input.shape.data_type == I_DT);
    ASSERT(weights.shape.data_type == O_DT);
    ASSERT(output.shape.data_type == O_DT);

    for (TensorDimsCoord const &output_coord :
         get_tensor_dims_coord_set(output.shape.dims)) {

      nonnegative_int channel_idx =
          assert_unwrap(tensor_dims_coord_last(output_coord));
      TensorDimsCoord input_coord =
          assert_unwrap(tensor_dims_coord_initial(output_coord));

      I_T input_value = input.at<I_DT>(input_coord);

      nonnegative_int checked_input_value = nonnegative_int{input_value};

      TensorDimsCoord weight_coord = TensorDimsCoord{
          FFOrdered<nonnegative_int>{
              checked_input_value,
              channel_idx,
          },
      };

      output.at<O_DT>(output_coord) = weights.at<O_DT>(weight_coord);
    }
  }
};

template <DataType I_DT, DataType O_DT, typename Enable = void>
struct CPUAggregatedEmbeddingForwardKernel {
  void operator()(GenericTensorAccessorR const &input,
                  GenericTensorAccessorR const &weights,
                  GenericTensorAccessorW const &output,
                  AggregateOp aggr) {
    PANIC(fmt::format("Embedding does not support the pair of datatypes "
                      "(input, output) = ({}, {})",
                      I_DT,
                      O_DT));
  }
};

template <DataType I_DT, DataType O_DT>
struct CPUAggregatedEmbeddingForwardKernel<
    I_DT,
    O_DT,
    typename std::enable_if_t<
        (I_DT == DataType::INT32 || I_DT == DataType::INT64) &&
        (O_DT == DataType::HALF || O_DT == DataType::FLOAT ||
         O_DT == DataType::DOUBLE)>> {
  void operator()(GenericTensorAccessorR const &input,
                  GenericTensorAccessorR const &weights,
                  GenericTensorAccessorW const &output,
                  AggregateOp aggr) {
    using I_T = real_type_t<I_DT>;
    using O_T = real_type_t<O_DT>;

    ASSERT(input.device_type == DeviceType::CPU);
    ASSERT(weights.device_type == DeviceType::CPU);
    ASSERT(output.device_type == DeviceType::CPU);

    ASSERT(input.shape.data_type == I_DT);
    ASSERT(weights.shape.data_type == O_DT);
    ASSERT(output.shape.data_type == O_DT);

    fill_with_zeros(output);

    positive_int num_channels =
        require_same(assert_unwrap(tensor_dims_last(weights.shape.dims)),
                     assert_unwrap(tensor_dims_last(output.shape.dims)));

    for (TensorDimsCoord const &input_coord :
         get_tensor_dims_coord_set(input.shape.dims)) {

      I_T input_value = input.at<I_DT>(input_coord);

      for (nonnegative_int channel_idx : nonnegative_range(num_channels)) {

        TensorDimsCoord weight_coord = TensorDimsCoord{
            FFOrdered<nonnegative_int>{
                nonnegative_int{input_value},
                channel_idx,
            },
        };

        O_T weight_value = weights.at<O_DT>(weight_coord);

        switch (aggr) {
          case AggregateOp::SUM:
            break;
          case AggregateOp::AVG:
            weight_value /= assert_unwrap(tensor_dims_last(input.shape.dims));
            break;
          default:
            PANIC(fmt::format("Unknown AggregateOp {}", aggr));
        };

        TensorDimsCoord output_coord = tensor_dims_coord_snoc(
            assert_unwrap(tensor_dims_coord_initial(input_coord)), channel_idx);

        output.at<O_DT>(output_coord) += weight_value;
      }
    }
  }
};

void embedding_cpu_forward_kernel(GenericTensorAccessorR const &input,
                                  GenericTensorAccessorW const &output,
                                  GenericTensorAccessorR const &weight,
                                  std::optional<AggregateOp> aggr) {
  if (aggr.has_value()) {
    DataTypeDispatch2<CPUAggregatedEmbeddingForwardKernel>{}(
        input.shape.data_type,
        output.shape.data_type,
        input,
        weight,
        output,
        assert_unwrap(aggr));
  } else {
    DataTypeDispatch2<CPUUnaggregatedEmbeddingForwardKernel>{}(
        input.shape.data_type, output.shape.data_type, input, weight, output);
  }
}

template <DataType I_DT, DataType O_DT, typename Enable = void>
struct CPUUnaggregatedEmbeddingBackwardKernel {
  void operator()(GenericTensorAccessorR const &input,
                  GenericTensorAccessorR const &weights,
                  GenericTensorAccessorW const &output) {
    PANIC(fmt::format("Embedding does not support the pair of datatypes "
                      "(input, output) = ({}, {})",
                      I_DT,
                      O_DT));
  }
};

template <DataType I_DT, DataType O_DT>
struct CPUUnaggregatedEmbeddingBackwardKernel<
    I_DT,
    O_DT,
    typename std::enable_if_t<
        (I_DT == DataType::INT32 || I_DT == DataType::INT64) &&
        (O_DT == DataType::HALF || O_DT == DataType::FLOAT ||
         O_DT == DataType::DOUBLE)>> {
  void operator()(GenericTensorAccessorR const &output_grad,
                  GenericTensorAccessorR const &input,
                  GenericTensorAccessorW const &weight_grad) {
    using I_T = real_type_t<I_DT>;
    using O_T = real_type_t<O_DT>;

    ASSERT(output_grad.device_type == DeviceType::CPU);
    ASSERT(input.device_type == DeviceType::CPU);
    ASSERT(weight_grad.device_type == DeviceType::CPU);

    ASSERT(output_grad.shape.data_type == O_DT);
    ASSERT(input.shape.data_type == I_DT);
    ASSERT(weight_grad.shape.data_type == O_DT);

    fill_with_zeros(weight_grad);

    for (TensorDimsCoord const &weight_grad_coord :
         get_tensor_dims_coord_set(weight_grad.shape.dims)) {
      for (TensorDimsCoord const &output_grad_coord :
           get_tensor_dims_coord_set(output_grad.shape.dims)) {

        ASSERT(tensor_dims_coord_get_num_dims(weight_grad_coord) == 2);
        nonnegative_int weight_grad_entry_idx =
            tensor_dims_coord_at_idx(weight_grad_coord, ff_dim_t{0_n});
        nonnegative_int weight_grad_output_channel_idx =
            tensor_dims_coord_at_idx(weight_grad_coord, ff_dim_t{1_n});

        TensorDimsCoord output_grad_leading_dims = tensor_dims_coord_slice(
            output_grad_coord, relative_ff_dim_t{0}, relative_ff_dim_t{-2});
        nonnegative_int output_grad_input_channel_idx =
            tensor_dims_coord_at_rel_idx(output_grad_coord,
                                         relative_ff_dim_t{-2});
        nonnegative_int output_grad_output_channel_idx =
            tensor_dims_coord_at_rel_idx(output_grad_coord,
                                         relative_ff_dim_t{-1});

        TensorDimsCoord input_coord = tensor_dims_coord_snoc(
            output_grad_leading_dims, output_grad_input_channel_idx);

        if (weight_grad_output_channel_idx != output_grad_output_channel_idx) {
          continue;
        }

        I_T input_val = input.at<I_DT>(input_coord);
        nonnegative_int checked_input_val = nonnegative_int{input_val};

        if (checked_input_val != weight_grad_entry_idx) {
          continue;
        }

        O_T output_grad_value = output_grad.at<O_DT>(output_grad_coord);

        weight_grad.at<O_DT>(weight_grad_coord) += output_grad_value;
      }
    }
  }
};

template <DataType I_DT, DataType O_DT, typename Enable = void>
struct CPUAggregatedEmbeddingBackwardKernel {
  void operator()(GenericTensorAccessorR const &input,
                  GenericTensorAccessorR const &weights,
                  GenericTensorAccessorW const &output,
                  AggregateOp aggr) {
    PANIC(fmt::format("Embedding does not support the pair of datatypes "
                      "(input, output) = ({}, {})",
                      I_DT,
                      O_DT));
  }
};

template <DataType I_DT, DataType O_DT>
struct CPUAggregatedEmbeddingBackwardKernel<
    I_DT,
    O_DT,
    typename std::enable_if_t<
        (I_DT == DataType::INT32 || I_DT == DataType::INT64) &&
        (O_DT == DataType::HALF || O_DT == DataType::FLOAT ||
         O_DT == DataType::DOUBLE)>> {
  void operator()(GenericTensorAccessorR const &output_grad,
                  GenericTensorAccessorR const &input,
                  GenericTensorAccessorW const &weight_grad,
                  AggregateOp aggr) {
    using I_T = real_type_t<I_DT>;
    using O_T = real_type_t<O_DT>;

    ASSERT(output_grad.device_type == DeviceType::CPU);
    ASSERT(input.device_type == DeviceType::CPU);
    ASSERT(weight_grad.device_type == DeviceType::CPU);

    ASSERT(output_grad.shape.data_type == O_DT);
    ASSERT(input.shape.data_type == I_DT);
    ASSERT(weight_grad.shape.data_type == O_DT);

    fill_with_zeros(weight_grad);

    for (TensorDimsCoord const &weight_grad_coord :
         get_tensor_dims_coord_set(weight_grad.shape.dims)) {
      for (TensorDimsCoord const &output_grad_coord :
           get_tensor_dims_coord_set(output_grad.shape.dims)) {
        for (TensorDimsCoord const &input_coord :
             get_tensor_dims_coord_set(input.shape.dims)) {

          ASSERT(tensor_dims_coord_get_num_dims(weight_grad_coord) == 2);
          nonnegative_int weight_grad_entry_idx =
              tensor_dims_coord_at_idx(weight_grad_coord, ff_dim_t{0_n});
          nonnegative_int weight_grad_output_channel_idx =
              tensor_dims_coord_at_idx(weight_grad_coord, ff_dim_t{1_n});

          TensorDimsCoord output_grad_leading_dims = tensor_dims_coord_slice(
              output_grad_coord, relative_ff_dim_t{0}, relative_ff_dim_t{-1});
          nonnegative_int output_grad_output_channel_idx =
              tensor_dims_coord_at_rel_idx(output_grad_coord,
                                           relative_ff_dim_t{-1});

          TensorDimsCoord input_leading_dims = tensor_dims_coord_slice(
              input_coord, relative_ff_dim_t{0}, relative_ff_dim_t{-1});
          nonnegative_int input_input_channel_idx =
              tensor_dims_coord_at_rel_idx(input_coord, relative_ff_dim_t{-1});

          if (weight_grad_output_channel_idx !=
              output_grad_output_channel_idx) {
            continue;
          }

          if (output_grad_leading_dims != input_leading_dims) {
            continue;
          }

          I_T input_val = input.at<I_DT>(input_coord);
          nonnegative_int checked_input_val = nonnegative_int{input_val};

          if (checked_input_val != weight_grad_entry_idx) {
            continue;
          }

          O_T output_grad_value = output_grad.at<O_DT>(output_grad_coord);

          O_T weight_grad_update = output_grad_value;

          switch (aggr) {
            case AggregateOp::SUM:
              break;
            case AggregateOp::AVG:
              weight_grad_update /=
                  assert_unwrap(tensor_dims_last(input.shape.dims));
              break;
            default:
              PANIC(fmt::format("Unknown AggregateOp {}", aggr));
          };

          weight_grad.at<O_DT>(weight_grad_coord) += weight_grad_update;
        }
      }
    }
  }
};

void embedding_cpu_backward_kernel(GenericTensorAccessorR const &output_grad,
                                   GenericTensorAccessorR const &input,
                                   GenericTensorAccessorW const &weight_grad,
                                   std::optional<AggregateOp> aggr) {
  if (aggr.has_value()) {
    DataTypeDispatch2<CPUAggregatedEmbeddingBackwardKernel>{}(
        input.shape.data_type,
        output_grad.shape.data_type,
        output_grad,
        input,
        weight_grad,
        assert_unwrap(aggr));
  } else {
    DataTypeDispatch2<CPUUnaggregatedEmbeddingBackwardKernel>{}(
        input.shape.data_type,
        output_grad.shape.data_type,
        output_grad,
        input,
        weight_grad);
  }
}

} // namespace FlexFlow
