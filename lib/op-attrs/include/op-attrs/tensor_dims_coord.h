#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_TENSOR_DIMS_COORD_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_TENSOR_DIMS_COORD_H

#include "op-attrs/tensor_dims_coord.dtg.h"
#include <optional>

namespace FlexFlow {

nonnegative_int
    tensor_dims_coord_get_num_dims(TensorDimsCoord const &tensor_dims_coord);

nonnegative_int tensor_dims_coord_at_rel_idx(TensorDimsCoord const &,
                                             relative_ff_dim_t);
nonnegative_int &tensor_dims_coord_at_rel_idx(TensorDimsCoord &,
                                              relative_ff_dim_t);

nonnegative_int tensor_dims_coord_at_idx(TensorDimsCoord const &, ff_dim_t);
nonnegative_int &tensor_dims_coord_at_idx(TensorDimsCoord &, ff_dim_t);

TensorDimsCoord tensor_dims_coord_drop_dims(
    TensorDimsCoord const &coord,
    std::function<bool(ff_dim_t)> const &should_drop_dim);

TensorDimsCoord
    tensor_dims_coord_slice(TensorDimsCoord const &coord,
                            relative_ff_dim_t const &start,
                            std::optional<relative_ff_dim_t> const &stop);

std::optional<nonnegative_int> tensor_dims_coord_head(TensorDimsCoord const &);
std::optional<TensorDimsCoord> tensor_dims_coord_tail(TensorDimsCoord const &);
std::optional<TensorDimsCoord>
    tensor_dims_coord_initial(TensorDimsCoord const &);
std::optional<nonnegative_int> tensor_dims_coord_last(TensorDimsCoord const &);

TensorDimsCoord tensor_dims_coord_cons(nonnegative_int,
                                       TensorDimsCoord const &);
TensorDimsCoord tensor_dims_coord_snoc(TensorDimsCoord const &,
                                       nonnegative_int);

} // namespace FlexFlow

#endif
