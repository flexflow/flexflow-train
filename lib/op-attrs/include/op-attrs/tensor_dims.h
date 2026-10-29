#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_TENSOR_DIMS_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_TENSOR_DIMS_H

#include "op-attrs/num_tensor_dims_t.h"
#include "op-attrs/parallel_tensor_dims.dtg.h"
#include "op-attrs/tensor_dims.dtg.h"
#include "op-attrs/tensor_dims_coord.dtg.h"
#include "utils/bidict/bidict.h"

namespace FlexFlow {

FFOrdered<positive_int> const &ff_ordered(TensorDims const &);

bool tensor_dims_has_dim(TensorDims const &, ff_dim_t);

num_tensor_dims_t get_num_dims(TensorDims const &);

TensorDims lift_to_num_dims(TensorDims const &, num_tensor_dims_t);

positive_int dim_at_idx(TensorDims const &, relative_ff_dim_t);
positive_int &dim_at_idx(TensorDims &, relative_ff_dim_t);

positive_int dim_at_idx(TensorDims const &, ff_dim_t);
positive_int &dim_at_idx(TensorDims &, ff_dim_t);

std::optional<positive_int> try_dim_at_idx(TensorDims const &,
                                           relative_ff_dim_t);
std::optional<positive_int> try_dim_at_idx(TensorDims const &, ff_dim_t);

positive_int get_num_elements(TensorDims const &);

bool tensor_dims_is_broadcastable_to(TensorDims const &curr,
                                     TensorDims const &goal);

bool tensor_dims_contains_coord(TensorDims const &tensor_dims,
                                TensorDimsCoord const &coord);

TensorDimsCoord get_broadcast_src_coord(TensorDims const &input_dims,
                                        TensorDims const &output_dims,
                                        TensorDimsCoord const &dst_coord);

TensorDims tensor_dims_get_shared_leading_dims(std::set<TensorDims> const &);

TensorDims tensor_dims_remove_leading_dims(TensorDims const &,
                                           TensorDims const &leading_dims);

TensorDims tensor_dims_remove_trailing_dims(TensorDims const &,
                                            TensorDims const &trailing_dims);

std::set<TensorDimsCoord>
    get_tensor_dims_coord_set(TensorDims const &tensor_dims);

std::map<ff_dim_t, positive_int> map_for_tensor_dims(TensorDims const &);

TensorDims tensor_dims_from_map(std::map<ff_dim_t, positive_int> const &);

std::set<ff_dim_t> get_ff_dim_t_set(TensorDims const &);

std::optional<TensorDims>
    get_broadcast_target_dims(std::set<TensorDims> const &);

TensorDims
    tensor_dims_drop_dims(TensorDims const &dims,
                          std::function<bool(ff_dim_t)> const &should_drop_dim);

TensorDims concat_tensor_dims(TensorDims const &, TensorDims const &);

TensorDims slice_tensor_dims(TensorDims const &,
                             ff_dim_t const &start,
                             std::optional<ff_dim_t> const &stop);

TensorDims slice_tensor_dims(TensorDims const &,
                             relative_ff_dim_t const &start,
                             std::optional<relative_ff_dim_t> const &stop);

std::optional<positive_int> tensor_dims_head(TensorDims const &);
std::optional<TensorDims> tensor_dims_tail(TensorDims const &);
std::optional<TensorDims> tensor_dims_initial(TensorDims const &);
std::optional<positive_int> tensor_dims_last(TensorDims const &);

TensorDims tensor_dims_transform_with_idx(
    TensorDims const &,
    std::function<positive_int(ff_dim_t, positive_int)> const &);

} // namespace FlexFlow

#endif
