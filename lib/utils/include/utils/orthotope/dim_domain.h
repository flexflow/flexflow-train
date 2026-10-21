#ifndef _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_ORTHOTOPE_DIM_DOMAIN_H
#define _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_ORTHOTOPE_DIM_DOMAIN_H

#include "utils/containers/binary_merge_disjoint_maps.h"
#include "utils/containers/filter.h"
#include "utils/containers/generate_map.h"
#include "utils/containers/is_subseteq_of.h"
#include "utils/containers/keys.h"
#include "utils/containers/map_from_keys_and_values.h"
#include "utils/containers/product.h"
#include "utils/containers/restrict_keys.h"
#include "utils/containers/restrict_keys_strict.h"
#include "utils/containers/set_minus.h"
#include "utils/containers/sorted_by.h"
#include "utils/containers/transform.h"
#include "utils/containers/values.h"
#include "utils/nonnegative_int/num_elements.h"
#include "utils/orthotope/dim_domain.dtg.h"
#include "utils/orthotope/dim_ordering.dtg.h"
#include "utils/orthotope/orthotope.dtg.h"

namespace FlexFlow {

template <typename T>
DimDomain<T> empty_dim_domain() {
  return DimDomain<T>{{}};
};

template <typename T>
positive_int dim_domain_get_volume(DimDomain<T> const &domain) {
  return product(values(domain.dims));
}

template <typename T>
nonnegative_int dim_domain_num_dims(DimDomain<T> const &domain) {
  return num_elements(domain.dims);
}

template <typename T>
std::set<T> get_domain_dims(DimDomain<T> const &domain) {
  return keys(domain.dims);
}

template <typename T>
std::set<T> get_trivial_domain_dims(DimDomain<T> const &domain) {
  return filter(get_domain_dims(domain),
                [&](T const &idx) { return domain.dims.at(idx) == 1; });
}

template <typename T>
std::set<T> get_nontrivial_domain_dims(DimDomain<T> const &domain) {
  return set_minus(get_domain_dims(domain), get_trivial_domain_dims(domain));
}

template <typename T>
DimDomain<T> restrict_domain_to_dims(DimDomain<T> const &domain,
                                     std::set<T> const &allowed) {
  return DimDomain<T>{
      restrict_keys(domain.dims, allowed),
  };
}

template <typename T>
DimDomain<T> restrict_domain_to_dims_strict(DimDomain<T> const &domain,
                                            std::set<T> const &allowed) {
  return DimDomain<T>{
      restrict_keys_strict(domain.dims, allowed),
  };
}

template <typename T>
DimDomain<T> lift_domain_to_dim_set(DimDomain<T> const &domain,
                                    std::set<T> const &target) {
  std::set<T> current = get_domain_dims(domain);
  ASSERT(is_subseteq_of(current, target));

  std::set<T> to_add = set_minus(target, current);

  return DimDomain<T>{
      binary_merge_disjoint_maps(
          domain.dims,
          generate_map(to_add, [](T const &) -> positive_int { return 1_p; })),
  };
}

template <typename T>
Orthotope orthotope_from_dim_domain(DimDomain<T> const &domain,
                                    DimOrdering<T> const &dim_ordering) {
  return Orthotope{
      transform(sorted_by(get_domain_dims(domain), dim_ordering.lt),
                [&](T const &t) { return domain.dims.at(t); }),
  };
}

template <typename T>
DimDomain<T> dim_domain_from_orthotope(Orthotope const &orthotope,
                                       std::set<T> const &dims,
                                       DimOrdering<T> const &dim_ordering) {
  return DimDomain<T>{
      map_from_keys_and_values(sorted_by(dims, dim_ordering.lt),
                               orthotope.dims),
  };
}

} // namespace FlexFlow

#endif
