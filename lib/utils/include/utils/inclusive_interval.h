#ifndef _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_INCLUSIVE_INTERVAL_H
#define _FLEXFLOW_LIB_UTILS_INCLUDE_UTILS_INCLUSIVE_INTERVAL_H

#include "utils/containers/maximum.h"
#include "utils/containers/minimum.h"
#include "utils/hash-utils.h"
#include "utils/nonempty_set/nonempty_set.h"
#include "utils/nonnegative_int/nonnegative_int.h"
#include <fmt/format.h>
#include <libassert/assert.hpp>
#include <nlohmann/json.hpp>
#include <rapidcheck.h>
#include <set>

namespace FlexFlow {

template <typename T>
struct InclusiveInterval {
public:
  InclusiveInterval() = delete;

  [[nodiscard]] T const &get_lower_bound() const {
    return this->lower_bound;
  }

  [[nodiscard]] T const &get_upper_bound() const {
    return this->upper_bound;
  }

  [[nodiscard]] std::vector<T> get_points() const {
    std::vector<T> result;
    for (T i = lower_bound; i <= upper_bound; i++) {
      result.push_back(i);
    }
    return result;
  }

  [[nodiscard]] bool contains(T t) const {
    return t >= lower_bound && t <= upper_bound;
  }

  [[nodiscard]] nonnegative_int size() const {
    return nonnegative_int{upper_bound - lower_bound} + 1_n;
  }

private:
  explicit InclusiveInterval(T lower_bound, T upper_bound)
      : lower_bound(lower_bound), upper_bound(upper_bound) {
    ASSERT(lower_bound <= upper_bound);
  }

public:
  static InclusiveInterval<T> from_lower_to_upper(T lower_bound,
                                                  T upper_bound) {
    return InclusiveInterval<T>{lower_bound, upper_bound};
  }

  static InclusiveInterval<T> from_zero_to_upper(T upper_bound) {
    return InclusiveInterval<T>::from_lower_to_upper(T{0}, upper_bound);
  }

private:
  T lower_bound;
  T upper_bound;

private:
  [[nodiscard]] std::tuple<decltype(lower_bound) const &,
                           decltype(upper_bound) const &>
      tie() const {
    return std::tie(this->lower_bound, this->upper_bound);
  }

public:
  [[nodiscard]] bool operator==(InclusiveInterval<T> const &other) const {
    return this->tie() == other.tie();
  }

  [[nodiscard]] bool operator!=(InclusiveInterval<T> const &other) const {
    return this->tie() != other.tie();
  }

  [[nodiscard]] bool operator<(InclusiveInterval<T> const &other) const {
    return this->tie() < other.tie();
  }

  [[nodiscard]] bool operator>(InclusiveInterval<T> const &other) const {
    return this->tie() > other.tie();
  }

  [[nodiscard]] bool operator<=(InclusiveInterval<T> const &other) const {
    return this->tie() <= other.tie();
  }

  [[nodiscard]] bool operator>=(InclusiveInterval<T> const &other) const {
    return this->tie() >= other.tie();
  }

  friend struct ::std::hash<InclusiveInterval<T>>;
};

template <typename T>
nlohmann::json format_as(InclusiveInterval<T> const &i) {
  nlohmann::json j = i;
  return j;
}

template <typename T>
std::ostream &operator<<(std::ostream &s, InclusiveInterval<T> const &i) {
  return (s << fmt::to_string(i));
}

template <typename L,
          typename R,
          typename O = decltype(std::declval<L>() + std::declval<R>())>
InclusiveInterval<O> operator+(InclusiveInterval<L> const &lhs, R rhs) {
  O new_lower_bound = lhs.get_lower_bound() + rhs;
  O new_upper_bound = lhs.get_upper_bound() + rhs;
  return InclusiveInterval<O>::from_lower_to_upper(new_lower_bound,
                                                   new_upper_bound);
}

template <typename L,
          typename R,
          typename O = decltype(std::declval<L>() + std::declval<R>())>
InclusiveInterval<O> operator+(L lhs, InclusiveInterval<R> const &rhs) {
  O new_lower_bound = lhs + rhs.get_lower_bound();
  O new_upper_bound = lhs + rhs.get_upper_bound();
  return InclusiveInterval<O>::from_lower_to_upper(new_lower_bound,
                                                   new_upper_bound);
}

template <typename L,
          typename R,
          typename O = decltype(std::declval<L>() * std::declval<R>())>
InclusiveInterval<O> operator*(InclusiveInterval<L> const &lhs, R rhs) {
  O new_lower_bound = lhs.get_lower_bound() * rhs;
  O new_upper_bound = lhs.get_upper_bound() * rhs;
  return InclusiveInterval<O>::from_lower_to_upper(new_lower_bound,
                                                   new_upper_bound);
}

template <typename L,
          typename R,
          typename O = decltype(std::declval<L>() * std::declval<R>())>
InclusiveInterval<O> operator*(L lhs, InclusiveInterval<R> const &rhs) {
  O new_lower_bound = lhs * rhs.get_lower_bound();
  O new_upper_bound = lhs * rhs.get_upper_bound();
  return InclusiveInterval<O>::from_lower_to_upper(new_lower_bound,
                                                   new_upper_bound);
}

template <typename T>
InclusiveInterval<T> smallest_inclusive_interval_containing_nonempty_set(
    nonempty_set<T> const &s) {
  return InclusiveInterval<T>::from_lower_to_upper(
      /*lower_bound=*/minimum(s),
      /*upper_bound=*/maximum(s));
}

template <typename T>
std::optional<InclusiveInterval<T>>
    inclusive_interval_equivalent_to_nonempty_set(nonempty_set<T> const &s) {
  InclusiveInterval<T> smallest_containing =
      smallest_inclusive_interval_containing_nonempty_set(s);

  if (smallest_containing.size() != s.size()) {
    return std::nullopt;
  }

  return smallest_containing;
}

} // namespace FlexFlow

namespace std {

template <typename T>
struct hash<::FlexFlow::InclusiveInterval<T>> {
  size_t operator()(::FlexFlow::InclusiveInterval<T> const &x) const {
    return get_std_hash(x.tie());
  }
};

} // namespace std

namespace nlohmann {

template <typename T>
struct adl_serializer<::FlexFlow::InclusiveInterval<T>> {
  static ::FlexFlow::InclusiveInterval<T> from_json(json const &j) {
    return ::FlexFlow::InclusiveInterval<T>::from_lower_to_upper(
        j.at("inclusive_lower_bound").template get<T>(),
        j.at("inclusive_upper_bound").template get<T>());
  }

  static void to_json(json &j, ::FlexFlow::InclusiveInterval<T> const &t) {
    j["__type"] = "InclusiveInterval";
    j["inclusive_lower_bound"] = t.get_lower_bound();
    j["inclusive_upper_bound"] = t.get_upper_bound();
  }
};

} // namespace nlohmann

namespace rc {

template <typename T>
struct Arbitrary<::FlexFlow::InclusiveInterval<T>> {
  static Gen<::FlexFlow::InclusiveInterval<T>> arbitrary() {
    Gen<std::pair<T, T>> pair_gen =
        gen::suchThat<std::pair<T, T>>([&](std::pair<T, T> const &p) -> bool {
          T lower_bound = p.first;
          T upper_bound = p.second;

          return lower_bound <= upper_bound;
        });

    return gen::apply(
        [&](std::pair<T, T> const &p) -> ::FlexFlow::InclusiveInterval<T> {
          T lower_bound = p.first;
          T upper_bound = p.second;

          return ::FlexFlow::InclusiveInterval<T>::from_lower_to_upper(
              lower_bound, upper_bound);
        },
        pair_gen);
  }
};

} // namespace rc

#endif
