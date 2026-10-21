#include "op-attrs/parallel_tensor_dim_degrees.h"
#include "op-attrs/ff_ordered/ff_ordered_concat.h"
#include "op-attrs/ff_ordered/ff_ordered_from_map.h"
#include "op-attrs/ff_ordered/ff_ordered_get_idxs.h"
#include "op-attrs/ff_ordered/ff_ordered_remove_suffix.h"
#include "op-attrs/ff_ordered/ff_ordered_restrict_dims_strict.h"
#include "op-attrs/ff_ordered/map_from_ff_ordered.h"
#include "op-attrs/num_tensor_dims_t.h"
#include "op-attrs/parallel_tensor_dim_idx_t.dtg.h"
#include "op-attrs/parallel_tensor_dim_idx_t.h"
#include "op-attrs/parallel_tensor_space_coordinate.h"
#include "op-attrs/relative_ff_dim_t.h"
#include "op-attrs/tensor_dims.h"
#include "utils/containers/binary_merge_disjoint_maps.h"
#include "utils/containers/filter.h"
#include "utils/containers/filter_keys.h"
#include "utils/containers/filtermap_keys.h"
#include "utils/containers/filtrans.h"
#include "utils/containers/generate_map.h"
#include "utils/containers/get_all_assignments.h"
#include "utils/containers/map_keys.h"
#include "utils/containers/map_values.h"
#include "utils/containers/product.h"
#include "utils/containers/range.h"
#include "utils/containers/repeat_element.h"
#include "utils/containers/set_of.h"
#include "utils/containers/set_union.h"
#include "utils/containers/transform.h"
#include "utils/nonnegative_int/nonnegative_range.h"
#include "utils/nonnegative_int/num_elements.h"
#include "utils/orthotope/dim_coord.h"
#include "utils/orthotope/dim_domain.h"
#include "utils/orthotope/minimal_dim_domain.h"

namespace FlexFlow {

bool parallel_tensor_dim_degrees_has_dim(
    ParallelTensorDimDegrees const &dim_degrees,
    parallel_tensor_dim_idx_t idx) {
  if (idx == sum_dim_idx() || idx == discard_copy_dim_idx()) {
    return true;
  } else {
    return dim_degrees.shard_degrees.idx_is_valid(idx.require_shard_dim());
  }
}

positive_int get_total_degree_of_ptensor_dim_degrees(
    ParallelTensorDimDegrees const &degrees) {
  return degrees.sum_degree.value * degrees.discard_copy_degree.value *
         product(degrees.shard_degrees);
}

num_ptensor_shard_dims_t get_ptensor_dim_degrees_num_shard_dims(
    ParallelTensorDimDegrees const &degrees) {
  return num_ptensor_shard_dims_t{
      num_elements(degrees.shard_degrees),
  };
}

num_tensor_dims_t get_ptensor_dim_degrees_num_tensor_dims(
    ParallelTensorDimDegrees const &degrees) {
  return num_tensor_dims_from_num_ptensor_shard_dims(
      get_ptensor_dim_degrees_num_shard_dims(degrees));
}

std::set<parallel_tensor_dim_idx_t>
    get_parallel_tensor_dim_indices(ParallelTensorDimDegrees const &degrees) {

  std::set<parallel_tensor_dim_idx_t> result =
      set_of(dim_idxs_for_num_shard_dims(
          get_ptensor_dim_degrees_num_shard_dims(degrees)));
  result.insert(sum_dim_idx());
  result.insert(discard_copy_dim_idx());
  return result;
}

std::set<parallel_tensor_dim_idx_t> get_nontrivial_parallel_tensor_dim_indices(
    ParallelTensorDimDegrees const &degrees) {
  std::set<parallel_tensor_dim_idx_t> nontrivial_replica_dims;

  if (degrees.sum_degree.value > 1) {
    nontrivial_replica_dims.insert(parallel_tensor_dim_idx_t{ReplicaType::SUM});
  }

  if (degrees.discard_copy_degree.value > 1) {
    nontrivial_replica_dims.insert(
        parallel_tensor_dim_idx_t{ReplicaType::DISCARD_COPY});
  }

  std::set<parallel_tensor_dim_idx_t> nontrivial_shard_dims = filtrans(
      ff_ordered_get_idxs(degrees.shard_degrees),
      [&](ff_dim_t const &dim) -> std::optional<parallel_tensor_dim_idx_t> {
        if (degrees.shard_degrees.at(dim) > 1) {
          return parallel_tensor_dim_idx_t{dim};
        } else {
          return std::nullopt;
        }
      });

  return set_union(nontrivial_replica_dims, nontrivial_shard_dims);
}

positive_int get_degree_for_parallel_tensor_dim_idx(
    ParallelTensorDimDegrees const &dim_degrees,
    parallel_tensor_dim_idx_t const &idx) {
  if (idx == sum_dim_idx()) {
    return dim_degrees.sum_degree.value;
  } else if (idx == discard_copy_dim_idx()) {
    return dim_degrees.discard_copy_degree.value;
  } else {
    return dim_degrees.shard_degrees.at(idx.require_shard_dim());
  }
}

positive_int &get_degree_for_parallel_tensor_dim_idx(
    ParallelTensorDimDegrees &dim_degrees,
    parallel_tensor_dim_idx_t const &idx) {
  if (idx == sum_dim_idx()) {
    return dim_degrees.sum_degree.value;
  } else if (idx == discard_copy_dim_idx()) {
    return dim_degrees.discard_copy_degree.value;
  } else {
    return dim_degrees.shard_degrees.at(idx.require_shard_dim());
  }
}

positive_int
    get_degree_for_relative_ff_dim_t(ParallelTensorDimDegrees const &degrees,
                                     relative_ff_dim_t const &dim) {
  num_tensor_dims_t num_dims = get_ptensor_dim_degrees_num_tensor_dims(degrees);

  return get_degree_for_parallel_tensor_dim_idx(
      degrees, shard_dim_idx(ff_dim_t_from_relative_ff_dim_t(dim, num_dims)));
}

std::map<parallel_tensor_dim_idx_t, positive_int>
    get_parallel_tensor_degree_map(ParallelTensorDimDegrees const &degrees) {

  std::map<parallel_tensor_dim_idx_t, positive_int> replica_dim_degrees = {
      {parallel_tensor_dim_idx_t{ReplicaType::SUM}, degrees.sum_degree.value},
      {parallel_tensor_dim_idx_t{ReplicaType::DISCARD_COPY},
       degrees.discard_copy_degree.value},
  };

  std::map<ff_dim_t, positive_int> shard_dim_degrees = generate_map(
      ff_ordered_get_idxs(degrees.shard_degrees),
      [&](ff_dim_t const &dim) { return degrees.shard_degrees.at(dim); });

  return binary_merge_disjoint_maps(
      /*lhs=*/replica_dim_degrees,
      /*rhs=*/map_keys(shard_dim_degrees, [](ff_dim_t const &dim) {
        return parallel_tensor_dim_idx_t{dim};
      }));
}

ParallelTensorDimDegrees parallel_tensor_dim_degrees_from_degree_map(
    std::map<parallel_tensor_dim_idx_t, positive_int> const &m) {
  return ParallelTensorDimDegrees{
      /*sum_degree=*/SumDegree{m.at(sum_dim_idx())},
      /*discard_copy_degree=*/DiscardCopyDegree{m.at(discard_copy_dim_idx())},
      /*shard_degrees=*/
      ff_ordered_from_map(filtermap_keys(
          m,
          [&](parallel_tensor_dim_idx_t dim_idx) -> std::optional<ff_dim_t> {
            return dim_idx.try_require_shard_dim();
          })),
  };
}

ParallelTensorDimDegrees parallel_dim_degrees_filter_shard_dims(
    ParallelTensorDimDegrees const &d, std::function<bool(ff_dim_t)> const &f) {

  std::set<ff_dim_t> result_dims =
      filter(ff_ordered_get_idxs(d.shard_degrees), f);

  return ParallelTensorDimDegrees{
      /*sum_degree=*/d.sum_degree,
      /*discard_copy_degree=*/d.discard_copy_degree,
      /*shard_degrees=*/
      ff_ordered_restrict_dims_strict(d.shard_degrees, result_dims),
  };
}

std::set<ParallelTensorSpaceCoordinate> get_parallel_tensor_space_coordinates(
    ParallelTensorDimDegrees const &degrees) {

  std::map<parallel_tensor_dim_idx_t, positive_int> degree_map =
      get_parallel_tensor_degree_map(degrees);

  std::map<parallel_tensor_dim_idx_t, std::set<nonnegative_int>>
      possible_per_dim_coords = map_values(degree_map, [](positive_int degree) {
        return set_of(nonnegative_range(degree));
      });

  return transform(
      get_all_assignments(possible_per_dim_coords),
      [](std::map<parallel_tensor_dim_idx_t, nonnegative_int> const &m) {
        return parallel_tensor_space_coord_from_map(m);
      });
}

bool parallel_tensor_space_contains_coord(
    ParallelTensorDimDegrees const &dim_degrees,
    ParallelTensorSpaceCoordinate const &coord) {
  return dim_domain_contains_coord(
      dim_domain_from_parallel_tensor_dim_degrees(dim_degrees),
      dim_coord_from_parallel_tensor_space_coord(coord));
}

ParallelTensorDimDegrees
    trivial_degrees_for_tensor_dims(TensorDims const &dims) {
  std::vector<positive_int> shard_degrees = repeat_element(
      /*num_times=*/get_num_dims(dims).nonnegative_int_from_num_tensor_dims(),
      /*element=*/1_p);

  return ParallelTensorDimDegrees{
      /*sum_degree=*/SumDegree{1_p},
      /*discard_copy_degree=*/DiscardCopyDegree{1_p},
      /*shard_degrees=*/ff_ordered_of(shard_degrees),
  };
}

DimDomain<parallel_tensor_dim_idx_t>
    dim_domain_from_parallel_tensor_dim_degrees(
        ParallelTensorDimDegrees const &dim_degrees) {

  return DimDomain<parallel_tensor_dim_idx_t>{
      generate_map(get_parallel_tensor_dim_indices(dim_degrees),
                   [&](parallel_tensor_dim_idx_t idx) {
                     return get_degree_for_parallel_tensor_dim_idx(dim_degrees,
                                                                   idx);
                   }),
  };
}

DimDomain<parallel_tensor_dim_idx_t> dim_domain_for_ptensor_dim_idxs(
    ParallelTensorDimDegrees const &dim_degrees,
    std::set<parallel_tensor_dim_idx_t> const &dim_idxs) {
  return restrict_domain_to_dims_strict(
      dim_domain_from_parallel_tensor_dim_degrees(dim_degrees), dim_idxs);
}

ParallelTensorDimDegrees parallel_tensor_dim_degrees_from_dim_domain(
    DimDomain<parallel_tensor_dim_idx_t> const &dim_domain) {

  std::map<ff_dim_t, positive_int> shard_dims =
      filtermap_keys(dim_domain.dims, [](parallel_tensor_dim_idx_t dim_idx) {
        return dim_idx.try_require_shard_dim();
      });

  return ParallelTensorDimDegrees{
      /*sum_degree=*/SumDegree{
          dim_domain.dims.at(sum_dim_idx()),
      },
      /*discard_copy_degree=*/
      DiscardCopyDegree{
          dim_domain.dims.at(discard_copy_dim_idx()),
      },
      /*shard_degres=*/ff_ordered_from_map(shard_dims),
  };
}

MinimalDimDomain<parallel_tensor_dim_idx_t>
    minimal_dim_domain_from_parallel_tensor_dim_degrees(
        ParallelTensorDimDegrees const &dim_degrees) {

  return minimal_dim_domain_from_dim_domain(
      dim_domain_from_parallel_tensor_dim_degrees(dim_degrees));
}

ParallelTensorDimDegrees
    parallel_tensor_dim_degrees_from_bounded_orthotope_components(
        BoundedComponent const &sum_component,
        BoundedComponent const &discard_copy_component,
        OrthotopeBoundedCoord const &shard_components) {
  return ParallelTensorDimDegrees{
      /*sum_degree=*/SumDegree{sum_component.get_bound()},
      /*discard_copy_degree=*/
      DiscardCopyDegree{discard_copy_component.get_bound()},
      /*shard_degrees=*/ff_ordered_of(shard_components.get_bounds().dims),
  };
}

ParallelTensorDimDegrees parallel_tensor_dim_degrees_remove_trailing_dims(
    ParallelTensorDimDegrees const &input,
    FFOrdered<positive_int> const &trailing_dims) {
  return ParallelTensorDimDegrees{
      /*sum_degree=*/input.sum_degree,
      /*discard_copy_degree=*/input.discard_copy_degree,
      /*shard_degrees=*/
      ff_ordered_remove_suffix(input.shard_degrees, trailing_dims),
  };
}

ParallelTensorDimDegrees parallel_tensor_dim_degrees_append_trailing_dims(
    ParallelTensorDimDegrees const &input,
    FFOrdered<positive_int> const &trailing_dims) {
  return ParallelTensorDimDegrees{
      /*sum_degree=*/input.sum_degree,
      /*discard_copy_degree=*/input.discard_copy_degree,
      /*shard_degrees=*/ff_ordered_concat(input.shard_degrees, trailing_dims),
  };
}

} // namespace FlexFlow
