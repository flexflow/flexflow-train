#ifndef _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_PARALLEL_TENSOR_SPACE_DELTA_H
#define _FLEXFLOW_LIB_OP_ATTRS_INCLUDE_OP_ATTRS_PARALLEL_TENSOR_SPACE_DELTA_H

#include "op-attrs/ff_ordered/ff_ordered.h"
#include "op-attrs/ff_ordered/ff_ordered_from_map.h"
#include "op-attrs/parallel_tensor_dim_idx_t.dtg.h"
#include "op-attrs/parallel_tensor_dim_idx_t.h"
#include "utils/containers/filtermap_keys.h"
#include "utils/containers/generate_map.h"
#include "utils/nonnegative_int/num_elements.h"
#include <map>
#include <set>

namespace FlexFlow {

template <typename T>
struct ParallelTensorSpaceDelta {
public:
  ParallelTensorSpaceDelta() = delete;

  T &at(parallel_tensor_dim_idx_t const &dim_idx) {
    if (dim_idx == sum_dim_idx()) {
      return this->sum_delta;
    } else if (dim_idx == discard_copy_dim_idx()) {
      return this->discard_copy_delta;
    } else {
      return this->shard_deltas.at(dim_idx.require_shard_dim());
    }
  }

  T at(parallel_tensor_dim_idx_t const &dim_idx) const {
    if (dim_idx == sum_dim_idx()) {
      return this->sum_delta;
    } else if (dim_idx == discard_copy_dim_idx()) {
      return this->discard_copy_delta;
    } else {
      return this->shard_deltas.at(dim_idx.require_shard_dim());
    }
  }

  [[nodiscard]] std::set<parallel_tensor_dim_idx_t> get_dim_idx_set() const {
    std::set<parallel_tensor_dim_idx_t> result = dim_idxs_for_num_shard_dims(
        num_ptensor_shard_dims_t{num_elements(this->shard_deltas)});
    result.insert(sum_dim_idx());
    result.insert(discard_copy_dim_idx());
    return result;
  }

  [[nodiscard]] std::map<parallel_tensor_dim_idx_t, T> as_map() const {
    return generate_map(this->get_dim_idx_set(),
                        [&](parallel_tensor_dim_idx_t dim_idx) -> T {
                          return this->at(dim_idx);
                        });
  }

private:
  ParallelTensorSpaceDelta(T sum_delta,
                           T discard_copy_delta,
                           FFOrdered<T> const &shard_deltas)
      : sum_delta(sum_delta), discard_copy_delta(discard_copy_delta),
        shard_deltas(shard_deltas) {}

public:
  [[nodiscard]] static ParallelTensorSpaceDelta from_sum_discard_and_shards(
      T sum_delta, T discard_copy_delta, FFOrdered<T> const &shard_deltas) {
    return ParallelTensorSpaceDelta<T>{
        sum_delta, discard_copy_delta, shard_deltas};
  }

  static ParallelTensorSpaceDelta
      from_map(std::map<parallel_tensor_dim_idx_t, T> const &m) {
    return ParallelTensorSpaceDelta<T>::from_sum_discard_and_shards(
        /*sum_delta=*/m.at(sum_dim_idx()),
        /*discard_copy_delta=*/m.at(discard_copy_dim_idx()),
        /*shard_dim_idxs=*/
        ff_ordered_from_map(filtermap_keys(
            m,
            [&](parallel_tensor_dim_idx_t dim_idx) -> std::optional<ff_dim_t> {
              return dim_idx.try_require_shard_dim();
            })));
  }

private:
  T sum_delta;
  T discard_copy_delta;
  FFOrdered<T> shard_deltas;
};

} // namespace FlexFlow

#endif
