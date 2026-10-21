#ifndef _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_ORTHOTOPE_DIM_DOMAIN_HEMIUNIQUE_MAPPING_H
#define _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_ORTHOTOPE_DIM_DOMAIN_HEMIUNIQUE_MAPPING_H

#include "utils/bidict/algorithms/filter_bidict.h"
#include "utils/bidict/algorithms/unstructured_relation_from_bidict.h"
#include "utils/bidict/bidict.h"
#include "utils/bidict/generate_bidict.h"
#include "utils/containers/get_only.h"
#include "utils/hash/tuple.h"
#include "utils/orthotope/dim_coord.dtg.h"
#include "utils/orthotope/dim_coord.h"
#include "utils/orthotope/dim_domain.dtg.h"
#include "utils/orthotope/dim_domain.h"
#include "utils/orthotope/dim_domain_biunique_mapping.h"
#include "utils/orthotope/dim_domain_hemiunique_mapping.h"
#include "utils/orthotope/dim_ordering.dtg.h"
#include "utils/orthotope/dim_projection.h"
#include "utils/orthotope/minimal_dim_domain.dtg.h"
#include "utils/relation/hemiunique_binary_relation.h"
#include "utils/relation/hemiunique_binrel_transform_l.h"
#include "utils/relation/hemiunique_binrel_transform_r.h"
#include "utils/relation/uniqueness.dtg.h"

namespace FlexFlow {

template <typename L, typename R>
struct DimDomainHemiuniqueMapping {
public:
  explicit DimDomainHemiuniqueMapping(
      HemiuniqueBinaryRelation<DimCoord<L>, DimCoord<R>> const &coord_mapping,
      DimDomain<L> const &l_domain,
      DimDomain<R> const &r_domain)
      : coord_mapping(coord_mapping), l_domain(l_domain), r_domain(r_domain) {

    // check that the mapping is left-total
    ASSERT(get_coords_in_dim_domain(l_domain) == coord_mapping.left_entries());

    // check that the mapping is right-total
    ASSERT(get_coords_in_dim_domain(r_domain) == coord_mapping.right_entries());
  }

  bool operator==(DimDomainHemiuniqueMapping<L, R> const &other) const {
    return this->tie() == other.tie();
  }

  bool operator!=(DimDomainHemiuniqueMapping<L, R> const &other) const {
    return this->tie() != other.tie();
  }

  Uniqueness get_uniqueness() const {
    return this->coord_mapping.get_uniqueness();
  }

  bidict<DimCoord<L>, DimCoord<R>> const &require_biunique() const {
    return this->coord_mapping.require_biunique();
  }

  OneToMany<DimCoord<L>, DimCoord<R>> require_weakly_left_unique() const {
    return this->coord_mapping.require_weakly_left_unique();
  }

  OneToMany<DimCoord<L>, DimCoord<R>> require_strictly_left_unique() const {
    return this->coord_mapping.require_strictly_left_unique();
  }

  ManyToOne<DimCoord<L>, DimCoord<R>> require_weakly_right_unique() const {
    return this->coord_mapping.require_weakly_right_unique();
  }

  ManyToOne<DimCoord<L>, DimCoord<R>> require_strictly_right_unique() const {
    return this->coord_mapping.require_strictly_right_unique();
  }

public:
  HemiuniqueBinaryRelation<DimCoord<L>, DimCoord<R>> coord_mapping;
  DimDomain<L> l_domain;
  DimDomain<R> r_domain;

private:
  std::tuple<decltype(coord_mapping) const &,
             decltype(l_domain) const &,
             decltype(r_domain) const &>
      tie() const {
    return std::tie(this->coord_mapping, this->l_domain, this->r_domain);
  }

  friend struct ::std::hash<DimDomainHemiuniqueMapping<L, R>>;
};

template <typename L, typename R>
std::string format_as(DimDomainHemiuniqueMapping<L, R> const &m) {
  CHECK_FMTABLE(L);
  CHECK_FMTABLE(R);

  return fmt::format(
      "<DimDomainHemiuniqueMapping l_domain={} r_domain={} coord_mapping={}>",
      m.l_domain,
      m.r_domain,
      m.coord_mapping);
}

template <typename L, typename R>
std::ostream &operator<<(std::ostream &s,
                         DimDomainHemiuniqueMapping<L, R> const &m) {
  CHECK_FMTABLE(L);
  CHECK_FMTABLE(R);

  return (s << fmt::to_string(m));
}

/**
 * \brief Create an \ref DimDomainHemiuniqueMapping between a pair of empty \ref DimDomain ""s.
 *
 * \relates DimDomainHemiuniqueMapping
 */
template <typename L, typename R>
DimDomainHemiuniqueMapping<L, R> empty_dim_domain_hemiunique_mapping() {
  return DimDomainHemiuniqueMapping<L, R>{
      /*coord_mapping=*/HemiuniqueBinaryRelation{
          bidict<DimCoord<L>, DimCoord<R>>{
              {
                  DimCoord<L>{{}},
                  DimCoord<R>{{}},
              },
          },
      },
      /*l_domain=*/empty_dim_domain<L>(),
      /*r_domain=*/empty_dim_domain<R>(),
  };
}

template <typename L, typename R>
DimDomainHemiuniqueMapping<L, R> hemiunique_from_biunique_dim_domain_mapping(
    DimDomainBiuniqueMapping<L, R> const &m) {
  return DimDomainHemiuniqueMapping<L, R>{
      /*coord_mapping=*/HemiuniqueBinaryRelation<DimCoord<L>, DimCoord<R>>{
          m.coord_mapping},
      /*l_domain=*/m.l_domain,
      /*r_domain=*/m.r_domain,
  };
}

template <typename L, typename R>
DimDomainHemiuniqueMapping<L, R> dim_domain_hemiunique_mapping_lift_left_domain(
    DimDomainHemiuniqueMapping<L, R> const &m, std::set<L> const &target_dims) {
  return DimDomainHemiuniqueMapping<L, R>{
      /*coord_mapping=*/hemiunique_binrel_transform_l(
          m.coord_mapping,
          [&](DimCoord<L> const &coord) -> DimCoord<L> {
            return lift_dim_coord(coord, target_dims);
          }),
      /*l_domain=*/lift_domain_to_dim_set(m.l_domain, target_dims),
      /*r_domain=*/m.r_domain,
  };
}

template <typename L, typename R>
DimDomainHemiuniqueMapping<L, R>
    dim_domain_hemiunique_mapping_lift_right_domain(
        DimDomainHemiuniqueMapping<L, R> const &m,
        std::set<R> const &target_dims) {
  return DimDomainHemiuniqueMapping<L, R>{
      /*coord_mapping=*/hemiunique_binrel_transform_r(
          m.coord_mapping,
          [&](DimCoord<R> const &coord) -> DimCoord<R> {
            return lift_dim_coord(coord, target_dims);
          }),
      /*l_domain=*/m.l_domain,
      /*r_domain=*/lift_domain_to_dim_set(m.r_domain, target_dims),
  };
}

/**
 * \brief Create a \ref DimDomainHemiuniqueMapping between two equi-dimensional \ref DimDomain ""s,
 *        that is simply a permutation of the dimension labels (i.e., the closest thing
 *        possible to an identity relation).
 *
 * \relates DimDomainHemiuniqueMapping
 */
template <typename L, typename R>
DimDomainHemiuniqueMapping<L, R> dim_domain_hemiunique_mapping_identity_map(
    DimDomain<L> const &l_domain,
    DimDomain<R> const &r_domain,
    DimOrdering<L> const &l_dim_ordering,
    DimOrdering<R> const &r_dim_ordering) {
  DimProjection<L, R> projection = dim_projection_identity_map(
      l_domain, r_domain, l_dim_ordering, r_dim_ordering);

  return dim_domain_hemiunique_mapping_from_projection(
      /*projection=*/projection,
      /*l_domain=*/l_domain,
      /*r_domain=*/r_domain,
      /*l_dim_ordering=*/l_dim_ordering,
      /*r_dim_ordering=*/r_dim_ordering);
}

/**
 * \brief Invert a \ref DimDomainHemiuniqueMapping.
 *
 * \relates DimDomainHemiuniqueMapping
 */
template <typename L, typename R>
DimDomainHemiuniqueMapping<R, L> invert_dim_domain_hemiunique_mapping(
    DimDomainHemiuniqueMapping<L, R> const &dim_domain_mapping) {

  return DimDomainHemiuniqueMapping{
      /*coord_mapping=*/dim_domain_mapping.coord_mapping.inverted(),
      /*l_domain=*/dim_domain_mapping.r_domain,
      /*r_domain=*/dim_domain_mapping.l_domain,
  };
}

/**
 * \brief Compose two \ref DimDomainHemiuniqueMapping ""s.
 *
 * \note The mappings must have their internal dimension in common, a la matrix multiplication.
 *
 * \relates DimDomainHemiuniqueMapping
 */
template <typename T1, typename T2, typename T3>
DimDomainHemiuniqueMapping<T1, T3> compose_dim_domain_hemiunique_mappings(
    DimDomainHemiuniqueMapping<T1, T2> const &lhs,
    DimDomainHemiuniqueMapping<T2, T3> const &rhs) {
  // TODO(@lockshaw)
  NOT_IMPLEMENTED();
}

/**
 * \brief Lower a \ref DimProjection to a \ref DimDomainHemiuniqueMapping.
 *
 * \relates DimDomainHemiuniqueMapping
 */
template <typename L, typename R>
DimDomainHemiuniqueMapping<L, R> dim_domain_hemiunique_mapping_from_projection(
    DimProjection<L, R> const &projection,
    DimDomain<L> const &l_domain,
    DimDomain<R> const &r_domain,
    DimOrdering<L> const &l_dim_ordering,
    DimOrdering<R> const &r_dim_ordering) {
  if (dim_domain_get_volume(l_domain) == dim_domain_get_volume(r_domain)) {
    DimDomainBiuniqueMapping<L, R> biunique =
        dim_domain_biunique_mapping_from_projection(
            projection, l_domain, r_domain, l_dim_ordering, r_dim_ordering);

    return hemiunique_from_biunique_dim_domain_mapping(biunique);
  } else if (projection.is_eq_proj()) {
    // TODO(@lockshaw)
    NOT_IMPLEMENTED();
  } else {
    PANIC("Not sure how to handle this case, but I don't think it should occur "
          "in practice. "
          "If you encounter this error, contact @lockshaw.");
  }
}

} // namespace FlexFlow

namespace nlohmann {

template <typename L, typename R>
struct adl_serializer<::FlexFlow::DimDomainHemiuniqueMapping<L, R>> {
  static void to_json(json &j,
                      ::FlexFlow::DimDomainHemiuniqueMapping<L, R> const &m) {
    j["__type"] = "DimDomainHemiuniqueMapping";
    j["coord_mapping"] = m.coord_mapping;
    j["l_domain"] = m.l_domain;
    j["r_domain"] = m.r_domain;
  }

  static ::FlexFlow::DimDomainHemiuniqueMapping<L, R> from_json(json const &j) {
    return ::FlexFlow::DimDomainHemiuniqueMapping<L, R>{
        /*coord_mapping=*/j.at("coord_mapping")
            .template get<::FlexFlow::HemiuniqueBinaryRelation<
                ::FlexFlow::DimCoord<L>,
                ::FlexFlow::DimCoord<R>>>(),
        /*l_domain=*/j.at("l_domain").template get<::FlexFlow::DimDomain<L>>(),
        /*r_domain=*/j.at("r_domain").template get<::FlexFlow::DimDomain<R>>(),
    };
  }
};

} // namespace nlohmann

namespace std {

template <typename L, typename R>
struct hash<::FlexFlow::DimDomainHemiuniqueMapping<L, R>> {
  size_t operator()(::FlexFlow::DimDomainHemiuniqueMapping<L, R> const
                        &dim_domain_mapping) const {
    return get_std_hash(dim_domain_mapping.tie());
  }
};

} // namespace std
#endif
