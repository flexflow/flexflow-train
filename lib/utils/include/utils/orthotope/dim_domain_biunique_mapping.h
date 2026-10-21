#ifndef _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_ORTHOTOPE_DIM_DOMAIN_BIUNIQUE_MAPPING_H
#define _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_ORTHOTOPE_DIM_DOMAIN_BIUNIQUE_MAPPING_H

#include "utils/bidict/algorithms/bidict_exhaustive_relational_join.h"
#include "utils/bidict/algorithms/bidict_left_entries.h"
#include "utils/bidict/algorithms/bidict_right_entries.h"
#include "utils/bidict/algorithms/bidict_transform_keys.h"
#include "utils/bidict/algorithms/bidict_transform_values.h"
#include "utils/bidict/bidict.h"
#include "utils/bidict/generate_bidict.h"
#include "utils/hash/tuple.h"
#include "utils/orthotope/dim_coord.dtg.h"
#include "utils/orthotope/dim_coord.h"
#include "utils/orthotope/dim_domain.dtg.h"
#include "utils/orthotope/dim_ordering.dtg.h"
#include "utils/orthotope/dim_projection.h"
#include "utils/orthotope/minimal_dim_domain.dtg.h"

namespace FlexFlow {

template <typename L, typename R>
struct DimDomainBiuniqueMapping {
public:
  explicit DimDomainBiuniqueMapping(
      bidict<DimCoord<L>, DimCoord<R>> const &coord_mapping,
      DimDomain<L> const &l_domain,
      DimDomain<R> const &r_domain)
      : coord_mapping(coord_mapping), l_domain(l_domain), r_domain(r_domain) {
    ASSERT(get_coords_in_dim_domain(l_domain) ==
           bidict_left_entries(coord_mapping));
    ASSERT(get_coords_in_dim_domain(r_domain) ==
           bidict_right_entries(coord_mapping));
  }

  DimCoord<R> at_l(DimCoord<L> const &l_coord) const {
    ASSERT(dim_domain_contains_coord(this->l_domain, l_coord));

    return this->coord_mapping.at_l(l_coord);
  }

  DimCoord<L> at_r(DimCoord<R> const &r_coord) const {
    ASSERT(dim_domain_contains_coord(this->r_domain, r_coord));

    return this->coord_mapping.at_r(r_coord);
  }

  bool operator==(DimDomainBiuniqueMapping<L, R> const &other) const {
    return this->tie() == other.tie();
  }

  bool operator!=(DimDomainBiuniqueMapping<L, R> const &other) const {
    return this->tie() != other.tie();
  }

public:
  bidict<DimCoord<L>, DimCoord<R>> coord_mapping;
  DimDomain<L> l_domain;
  DimDomain<R> r_domain;

private:
  std::tuple<decltype(coord_mapping) const &,
             decltype(l_domain) const &,
             decltype(r_domain) const &>
      tie() const {
    return std::tie(this->coord_mapping, this->l_domain, this->r_domain);
  }

  friend struct ::std::hash<DimDomainBiuniqueMapping<L, R>>;
};

template <typename L, typename R>
std::string format_as(DimDomainBiuniqueMapping<L, R> const &m) {
  CHECK_FMTABLE(L);
  CHECK_FMTABLE(R);

  return fmt::format(
      "<DimDomainBiuniqueMapping l_domain={} r_domain={} coord_mapping={}>",
      m.l_domain,
      m.r_domain,
      m.coord_mapping);
}

template <typename L, typename R>
std::ostream &operator<<(std::ostream &s,
                         DimDomainBiuniqueMapping<L, R> const &m) {
  CHECK_FMTABLE(L);
  CHECK_FMTABLE(R);

  return (s << fmt::to_string(m));
}

/**
 * \brief Create an empty \ref DimDomainBiuniqueMapping.
 *
 * \relates DimDomainBiuniqueMapping
 */
template <typename L, typename R>
DimDomainBiuniqueMapping<L, R> empty_dim_domain_biunique_mapping() {
  return DimDomainBiuniqueMapping{
      /*coord_mapping=*/{
          {DimCoord<L>{{}}, DimCoord<R>{{}}},
      },
      /*l_domain=*/empty_dim_domain<L>(),
      /*r_domain=*/empty_dim_domain<R>(),
  };
}

template <typename L, typename R>
DimDomainBiuniqueMapping<L, R> dim_domain_biunique_mapping_lift_left_domain(
    DimDomainBiuniqueMapping<L, R> const &m, std::set<L> const &target_dims) {
  return DimDomainBiuniqueMapping<L, R>{
      /*coord_mapping=*/bidict_transform_keys(
          m.coord_mapping,
          [&](DimCoord<L> const &coord) -> DimCoord<L> {
            return lift_dim_coord(coord, target_dims);
          }),
      /*l_domain=*/lift_domain_to_dim_set(m.l_domain, target_dims),
      /*r_domain=*/m.r_domain,
  };
}

template <typename L, typename R>
DimDomainBiuniqueMapping<L, R> dim_domain_biunique_mapping_lift_right_domain(
    DimDomainBiuniqueMapping<L, R> const &m, std::set<R> const &target_dims) {
  return DimDomainBiuniqueMapping<L, R>{
      /*coord_mapping=*/bidict_transform_values(
          m.coord_mapping,
          [&](DimCoord<R> const &coord) -> DimCoord<R> {
            return lift_dim_coord(coord, target_dims);
          }),
      /*l_domain=*/m.l_domain,
      /*r_domain=*/lift_domain_to_dim_set(m.r_domain, target_dims),
  };
}

/**
 * \brief Create a \ref DimDomainBiuniqueMapping between two equi-dimensional \ref DimDomain ""s,
 *        that is simply a permutation of the dimension labels (i.e., the closest thing
 *        possible to an identity relation).
 *
 * \relates DimDomainBiuniqueMapping
 */
template <typename L, typename R>
DimDomainBiuniqueMapping<L, R> dim_domain_biunique_mapping_identity_map(
    DimDomain<L> const &l_domain,
    DimDomain<R> const &r_domain,
    DimOrdering<L> const &l_dim_ordering,
    DimOrdering<R> const &r_dim_ordering) {
  DimProjection<L, R> projection = dim_projection_identity_map(
      l_domain, r_domain, l_dim_ordering, r_dim_ordering);

  return dim_domain_biunique_mapping_from_projection(
      /*projection=*/projection,
      /*l_domain=*/l_domain,
      /*r_domain=*/r_domain,
      /*l_dim_ordering=*/l_dim_ordering,
      /*r_dim_ordering=*/r_dim_ordering);
}

/**
 * \brief Invert a \ref DimDomainBiuniqueMapping.
 *
 * \relates DimDomainBiuniqueMapping
 */
template <typename L, typename R>
DimDomainBiuniqueMapping<R, L> invert_dim_domain_biunique_mapping(
    DimDomainBiuniqueMapping<L, R> const &dim_domain_mapping) {

  return DimDomainBiuniqueMapping{
      /*coord_mapping=*/dim_domain_mapping.coord_mapping.reversed(),
      /*l_domain=*/dim_domain_mapping.r_domain,
      /*r_domain=*/dim_domain_mapping.l_domain,
  };
}

/**
 * \brief Compose two \ref DimDomainBiuniqueMapping ""s.
 *
 * \note The mappings must have their internal dimension in common, a la matrix multiplication.
 *
 * \relates DimDomainBiuniqueMapping
 */
template <typename T1, typename T2, typename T3>
DimDomainBiuniqueMapping<T1, T3> compose_dim_domain_biunique_mappings(
    DimDomainBiuniqueMapping<T1, T2> const &lhs,
    DimDomainBiuniqueMapping<T2, T3> const &rhs) {

  ASSERT(lhs.r_domain == rhs.l_domain);

  return DimDomainBiuniqueMapping{
      /*coord_mapping=*/bidict_exhaustive_relational_join(lhs.coord_mapping,
                                                          rhs.coord_mapping),
      /*l_domain=*/lhs.l_domain,
      /*r_domain=*/rhs.r_domain,
  };
}

/**
 * \brief Lower a \ref DimProjection to a \ref DimDomainBiuniqueMapping.
 *
 * \relates DimDomainBiuniqueMapping
 */
template <typename L, typename R>
DimDomainBiuniqueMapping<L, R> dim_domain_biunique_mapping_from_projection(
    DimProjection<L, R> const &projection,
    DimDomain<L> const &l_domain,
    DimDomain<R> const &r_domain,
    DimOrdering<L> const &l_dim_ordering,
    DimOrdering<R> const &r_dim_ordering) {

  return DimDomainBiuniqueMapping{
      /*coord_mapping=*/generate_bidict(
          get_coords_in_dim_domain(l_domain),
          [&](DimCoord<L> const &l_coord) {
            return compute_dim_projection(
                /*projection=*/projection,
                /*input_coord=*/l_coord,
                /*input_domain=*/l_domain,
                /*output_domain=*/r_domain,
                /*input_dim_ordering=*/l_dim_ordering,
                /*output_dim_ordering=*/r_dim_ordering);
          }),
      /*l_domain=*/l_domain,
      /*r_domain=*/r_domain,
  };
}

} // namespace FlexFlow

namespace nlohmann {

template <typename L, typename R>
struct adl_serializer<::FlexFlow::DimDomainBiuniqueMapping<L, R>> {
  static void to_json(json &j,
                      ::FlexFlow::DimDomainBiuniqueMapping<L, R> const &m) {
    j["__type"] = "DimDomainBiuniqueMapping";
    j["coord_mapping"] = m.coord_mapping;
    j["l_domain"] = m.l_domain;
    j["r_domain"] = m.r_domain;
  }

  static ::FlexFlow::DimDomainBiuniqueMapping<L, R> from_json(json const &j) {
    return ::FlexFlow::DimDomainBiuniqueMapping<L, R>{
        /*coord_mapping=*/j.at("coord_mapping")
            .template get<::FlexFlow::bidict<::FlexFlow::DimCoord<L>,
                                             ::FlexFlow::DimCoord<R>>>(),
        /*l_domain=*/j.at("l_domain").template get<::FlexFlow::DimDomain<L>>(),
        /*r_domain=*/j.at("r_domain").template get<::FlexFlow::DimDomain<R>>(),
    };
  }
};

} // namespace nlohmann

namespace std {

template <typename L, typename R>
struct hash<::FlexFlow::DimDomainBiuniqueMapping<L, R>> {
  size_t operator()(::FlexFlow::DimDomainBiuniqueMapping<L, R> const
                        &dim_domain_mapping) const {
    return get_std_hash(dim_domain_mapping.tie());
  }
};

} // namespace std

#endif
