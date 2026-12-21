// Copyright 2019 The MediaPipe Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef MEDIAPIPE_FRAMEWORK_TOOL_TYPE_UTIL_H_
#define MEDIAPIPE_FRAMEWORK_TOOL_TYPE_UTIL_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ostream>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <utility>

#include "absl/base/attributes.h"  // from @com_google_absl
#include "mediapipe/framework/demangle.h"
#include "mediapipe/framework/port.h"

namespace mediapipe {

#if MEDIAPIPE_HAS_RTTI
namespace type_util_internal {

// Returns true if the Itanium C++ ABI mangled type name cannot be proven
// external-linkage (e.g., anonymous namespace, function-local, closure or
// unnamed type, internal-linkage template argument, or unsupported syntax).
#if defined(__APPLE__)
__attribute__((visibility("default")))
#endif
bool IsLocalTypeName(const char* name);

// Deterministic unseeded 64-bit FNV-1a hash of the mangled type name.
// Do not replace with absl::Hash: absl::Hash salts with per-image
// MixingHashState::kSeed, which differs across hidden-visibility dylibs
// linking separate Abseil copies and breaks TypeId::hash_code() lookups in
// PacketTypeIdToMediaPipeTypeData.
#if defined(__APPLE__)
__attribute__((visibility("default")))
#endif
size_t HashTypeName(const char* name);

}  // namespace type_util_internal
#endif  // MEDIAPIPE_HAS_RTTI

// An identifier for a type. This class is lightweight and is meant to be passed
// by value.
// To get the TypeId for SomeType, write kTypeId<SomeType>.
class TypeId {
 public:
  size_t hash_code() const { return impl_.hash_code(); }
  std::string name() const { return impl_.name(); }
  bool operator==(const TypeId& other) const { return impl_ == other.impl_; }
  bool operator<(const TypeId& other) const { return impl_ < other.impl_; }
  friend std::ostream& operator<<(std::ostream& stream, const TypeId& id) {
    return stream << id.name();
  }

  template <typename H>
  friend H AbslHashValue(H h, const TypeId& r) {
    return H::combine(std::move(h), r.hash_code());
  }

  template <class T>
  static constexpr inline TypeId Of() {
    return TypeId{Impl::Get<T>()};
  }

 private:
  // This implementation uses no RTTI. It distinguishes types, but does not
  // know their names.
  // TODO: record compile-time type string for (some or all) types.
  template <class T>
  struct TypeTag {
    static constexpr char dummy = 0;
  };
  struct NoRttiImpl {
    template <class T>
    static constexpr inline NoRttiImpl Get() {
      return {&TypeTag<T>::dummy};
    }
    size_t hash_code() const { return reinterpret_cast<uintptr_t>(tag_); }
    std::string name() const { return "<type name missing>"; }
    bool operator==(const NoRttiImpl& other) const {
      return tag_ == other.tag_;
    }
    bool operator<(const NoRttiImpl& other) const { return tag_ < other.tag_; }

    const void* tag_;
  };

#if MEDIAPIPE_HAS_RTTI
  template <class T>
  static const std::type_info& GetTypeInfo() {
    return typeid(T);
  }
  // This implementation uses RTTI, and delegates all operations to
  // std::type_info. In order to support constexpr construction, we don't store
  // a type_info directly (which is not constexpr), but a pointer to a function
  // returning it (which is). This implementation is a bit slower than the
  // others. The only potential advantage would be the ability to match types
  // across multiple dynamic libraries, but we don't support that setup anyway.
  // This is provided for completeness.
  struct FullRttiImpl {
    template <class T>
    static constexpr inline FullRttiImpl Get() {
      return {GetTypeInfo<T>};
    }
    size_t hash_code() const { return get_().hash_code(); }
    std::string name() const { return Demangle(get_().name()); }
    bool operator==(const FullRttiImpl& other) const {
      return get_ == other.get_ || get_() == other.get_();
    }
    bool operator<(const FullRttiImpl& other) const {
      return get_().before(other.get_());
    }

    decltype(&GetTypeInfo<void>) get_;
  };

  // This implementation also stores a pointer to a std::type_info getter
  // function, but it only invokes it to get the type's name. It's equivalent to
  // NoRttiImpl for most operations, but it allows getting the type's name.
  struct FastRttiImpl {
    template <class T>
    static constexpr inline FastRttiImpl Get() {
      return {GetTypeInfo<T>};
    }
    size_t hash_code() const { return reinterpret_cast<uintptr_t>(get_); }
    std::string name() const { return Demangle(get_().name()); }
    bool operator==(const FastRttiImpl& other) const {
      return get_ == other.get_;
    }
    bool operator<(const FastRttiImpl& other) const {
      return reinterpret_cast<uintptr_t>(get_) <
             reinterpret_cast<uintptr_t>(other.get_);
    }

    decltype(&GetTypeInfo<void>) get_;
  };

  // Cross-dylib safe RTTI implementation for Apple dynamic frameworks where
  // hidden visibility gives each dylib its own GetTypeMeta<T> / type_info
  // address. Caches per-type metadata once per specialization so hash_code()
  // and mismatched comparisons are O(1), falls back to mangled
  // type_info::name() comparison for external-linkage types, and restricts
  // internal-linkage / function-local types to pointer identity.
  struct CrossDylibRttiImpl {
    struct TypeMeta {
      const std::type_info* info;
      const char* name;
      size_t hash;
      bool is_local;
      uint8_t qualifiers;
    };

    static bool IsLocalTypeName(const char* name) {
      return type_util_internal::IsLocalTypeName(name);
    }

    static size_t HashTypeName(const char* name) {
      return type_util_internal::HashTypeName(name);
    }

    template <class T>
    static const TypeMeta& GetTypeMeta() {
      static const TypeMeta meta = []() {
        const std::type_info& info = typeid(T);
        const char* name = info.name();
        bool is_local = IsLocalTypeName(name);
        using NoRef = typename std::remove_reference<T>::type;
        uint8_t qualifiers = (std::is_const<NoRef>::value ? 1u : 0u) |
                             (std::is_volatile<NoRef>::value ? 2u : 0u) |
                             (std::is_lvalue_reference<T>::value ? 4u : 0u) |
                             (std::is_rvalue_reference<T>::value ? 8u : 0u);
        size_t hash =
            is_local ? reinterpret_cast<uintptr_t>(&info) : HashTypeName(name);
        if (qualifiers != 0) {
          constexpr uint64_t kFnvPrime = 1099511628211ULL;
          hash = static_cast<size_t>(
              (static_cast<uint64_t>(hash) ^ qualifiers) * kFnvPrime);
        }
        return TypeMeta{&info, name, hash, is_local, qualifiers};
      }();
      return meta;
    }

    template <class T>
    static constexpr CrossDylibRttiImpl Get() {
      return {&GetTypeMeta<T>};
    }

    size_t hash_code() const { return get().hash; }
    std::string name() const { return Demangle(get().name); }
    bool operator==(const CrossDylibRttiImpl& other) const {
      if (get == other.get) return true;
      const TypeMeta& lhs = get();
      const TypeMeta& rhs = other.get();
      if (lhs.qualifiers != rhs.qualifiers) return false;
      if (lhs.info == rhs.info) return true;
      if (lhs.is_local || rhs.is_local) return false;
      if (lhs.hash != rhs.hash) return false;
      return lhs.name == rhs.name || std::strcmp(lhs.name, rhs.name) == 0;
    }
    bool operator!=(const CrossDylibRttiImpl& other) const {
      return !(*this == other);
    }
    bool operator<(const CrossDylibRttiImpl& other) const {
      if (get == other.get) return false;
      const TypeMeta& lhs = get();
      const TypeMeta& rhs = other.get();
      if (lhs.qualifiers != rhs.qualifiers) {
        return lhs.qualifiers < rhs.qualifiers;
      }
      if (lhs.info == rhs.info) return false;
      if (lhs.name != rhs.name) {
        int cmp = std::strcmp(lhs.name, rhs.name);
        if (cmp != 0) return cmp < 0;
      }
      if (lhs.is_local || rhs.is_local) {
        return reinterpret_cast<uintptr_t>(lhs.info) <
               reinterpret_cast<uintptr_t>(rhs.info);
      }
      return false;
    }

    decltype(&GetTypeMeta<void>) get;
  };

#if defined(__APPLE__)
  using Impl = CrossDylibRttiImpl;
#else
  using Impl = FastRttiImpl;
#endif
#else
  using Impl = NoRttiImpl;
#endif  // MEDIAPIPE_HAS_RTTI
  friend struct TypeIdTestPeer;
  constexpr explicit TypeId(Impl impl) : impl_(impl) {}

  Impl impl_;
};

template <class T>
static constexpr TypeId kTypeId = TypeId::Of<T>();

namespace tool {

// Helper method that returns a hash code of the given type.
// Superseded by TypeId.
template <typename T>
ABSL_DEPRECATED("Use TypeId directly instead.")
size_t GetTypeHash() {
  return kTypeId<T>.hash_code();
}

}  // namespace tool
}  // namespace mediapipe

#endif  // MEDIAPIPE_FRAMEWORK_TOOL_TYPE_UTIL_H_
