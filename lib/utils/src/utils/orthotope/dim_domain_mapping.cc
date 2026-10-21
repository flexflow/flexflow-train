#include "utils/orthotope/dim_domain_mapping.h"
#include "utils/archetypes/jsonable_ordered_value_type.h"
#include "utils/archetypes/ordered_value_type.h"

namespace FlexFlow {

using L = ordered_value_type<0>;
using R = ordered_value_type<1>;

template struct DimDomainMapping<L, R>;

template std::string format_as(DimDomainMapping<L, R> const &);

template std::ostream &operator<<(std::ostream &,
                                  DimDomainMapping<L, R> const &);

template DimDomainMapping<L, R> empty_dim_domain_mapping();

template DimDomainMapping<L, R>
    dim_domain_mapping_identity_map(DimDomain<L> const &,
                                    DimDomain<R> const &,
                                    DimOrdering<L> const &,
                                    DimOrdering<R> const &);

template DimDomainMapping<R, L>
    invert_dim_domain_mapping(DimDomainMapping<L, R> const &);

using T1 = ordered_value_type<2>;
using T2 = ordered_value_type<3>;
using T3 = ordered_value_type<4>;

template DimDomainMapping<T1, T3>
    compose_dim_domain_mappings(DimDomainMapping<T1, T2> const &,
                                DimDomainMapping<T2, T3> const &);

template DimDomainMapping<L, R>
    dim_domain_mapping_from_projection(DimProjection<L, R> const &,
                                       DimDomain<L> const &,
                                       DimDomain<R> const &,
                                       DimOrdering<L> const &,
                                       DimOrdering<R> const &);

} // namespace FlexFlow

namespace nlohmann {

using L = ::FlexFlow::jsonable_ordered_value_type<0>;
using R = ::FlexFlow::jsonable_ordered_value_type<1>;

template struct adl_serializer<::FlexFlow::DimDomainMapping<L, R>>;

} // namespace nlohmann

namespace std {

using L = ::FlexFlow::ordered_value_type<0>;
using R = ::FlexFlow::ordered_value_type<1>;

template struct hash<::FlexFlow::DimDomainMapping<L, R>>;

} // namespace std
