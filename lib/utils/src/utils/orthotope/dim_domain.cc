#include "utils/orthotope/dim_domain.h"
#include "utils/archetypes/ordered_value_type.h"

namespace FlexFlow {

using T = ordered_value_type<0>;

template DimDomain<T> empty_dim_domain();

template positive_int dim_domain_get_volume(DimDomain<T> const &);

template nonnegative_int dim_domain_num_dims(DimDomain<T> const &);

template std::set<T> get_domain_dims(DimDomain<T> const &);

template std::set<T> get_trivial_domain_dims(DimDomain<T> const &);

template std::set<T> get_nontrivial_domain_dims(DimDomain<T> const &);

template DimDomain<T> restrict_domain_to_dims(DimDomain<T> const &,
                                              std::set<T> const &);

template DimDomain<T> restrict_domain_to_dims_strict(DimDomain<T> const &,
                                                     std::set<T> const &);

template DimDomain<T> lift_domain_to_dim_set(DimDomain<T> const &,
                                             std::set<T> const &);

template Orthotope orthotope_from_dim_domain(DimDomain<T> const &,
                                             DimOrdering<T> const &);

template DimDomain<T> dim_domain_from_orthotope(Orthotope const &,
                                                std::set<T> const &,
                                                DimOrdering<T> const &);

} // namespace FlexFlow
