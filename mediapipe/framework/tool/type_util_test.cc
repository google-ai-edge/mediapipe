// Copyright 2026 The MediaPipe Authors.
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

#include "mediapipe/framework/tool/type_util.h"

#include <array>
#include <cstddef>
#include <functional>
#include <map>
#include <string>
#include <tuple>
#include <type_traits>
#include <typeinfo>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/hash/hash.h"                // from @com_google_absl
#include "mediapipe/framework/port.h"
#include "mediapipe/framework/port/gtest.h"
#include "mediapipe/framework/tool/type_util_test_helper.h"

#if MEDIAPIPE_HAS_RTTI && !defined(_MSC_VER)
static constexpr int kGlobalStaticTemplateArg = 7;
#endif  // MEDIAPIPE_HAS_RTTI && !defined(_MSC_VER)

namespace mediapipe {

#if MEDIAPIPE_HAS_RTTI && !defined(_MSC_VER)
struct ExternalTestStruct {
  int value;
};

struct Zoo {
  int value;
};

struct FooZLib {
  int value;
};

enum class ExternalTestEnum {
  kValue = 5,
};

template <const ExternalTestStruct* Ptr>
struct PointerArgTemplate {};

template <const int* Ptr>
struct IntPointerArgTemplate {};

extern const ExternalTestStruct kExternalTemplateArg;
const ExternalTestStruct kExternalTemplateArg = {1};
// Kept as namespace-scope `static` (not unnamed namespace) so mangling emits
// `L_ZN...L...E` rather than `12_GLOBAL__N_1`.
static const ExternalTestStruct kNamespaceStaticTemplateArg = {2};
static auto kNamespaceStaticLambda = [](int x) { return x + 1; };
static struct {
  int value;
} kNamespaceUnnamedStruct = {3};
#endif  // MEDIAPIPE_HAS_RTTI && !defined(_MSC_VER)

namespace {

#if MEDIAPIPE_HAS_RTTI && !defined(_MSC_VER)
struct AnonPayload {
  double value;
};
#endif  // MEDIAPIPE_HAS_RTTI && !defined(_MSC_VER)

#if MEDIAPIPE_HAS_RTTI
struct SimTypeTagA {};
struct SimTypeTagB {};
struct SimTypeTagCollision {};

const TypeIdTestPeer::TypeMeta& GetSimulatedCrossDylibCopyA() {
  static constexpr char kName[] = "N9mediapipe17SimulatedExternalE";
  static const TypeIdTestPeer::TypeMeta meta = {
      &typeid(SimTypeTagA), kName, TypeIdTestPeer::HashTypeName(kName),
      /*is_local=*/false,
      /*qualifiers=*/0,
  };
  return meta;
}

const TypeIdTestPeer::TypeMeta& GetSimulatedCrossDylibCopyB() {
  static constexpr char kName[] = "N9mediapipe17SimulatedExternalE";
  static const TypeIdTestPeer::TypeMeta meta = {
      &typeid(SimTypeTagB), kName, TypeIdTestPeer::HashTypeName(kName),
      /*is_local=*/false,
      /*qualifiers=*/0,
  };
  return meta;
}

const TypeIdTestPeer::TypeMeta& GetSimulatedHashCollisionType() {
  static constexpr char kOtherName[] = "N9mediapipe21SimulatedCollisionTypeE";
  static const TypeIdTestPeer::TypeMeta meta = {
      &typeid(SimTypeTagCollision),
      kOtherName,
      // Deliberately reuse the same hash as SimulatedExternal to verify
      // operator== still falls back to strcmp and distinguishes different
      // names.
      TypeIdTestPeer::HashTypeName("N9mediapipe17SimulatedExternalE"),
      /*is_local=*/false,
      /*qualifiers=*/0,
  };
  return meta;
}
#endif  // MEDIAPIPE_HAS_RTTI

}  // namespace

#if MEDIAPIPE_HAS_RTTI && !defined(_MSC_VER)
// Intentionally declared `static` at namespace scope rather than inside an
// unnamed namespace so the mangled names exercise the Itanium `<local-name>`
// 'Z' scanner path without hitting the `12_GLOBAL__N_1` fast path.
static TypeIdTestPeer::CrossDylibRttiImpl MakeStaticLocal() {
  struct LocalPayload {
    double value;
  };
  return TypeIdTestPeer::GetCrossDylib<LocalPayload>();
}

static TypeIdTestPeer::CrossDylibRttiImpl MakeStaticLocalPtr() {
  struct LocalPayload {
    double value;
  };
  return TypeIdTestPeer::GetCrossDylib<const LocalPayload*>();
}

static TypeIdTestPeer::CrossDylibRttiImpl MakeStaticLocalVector() {
  struct LocalPayload {
    double value;
  };
  return TypeIdTestPeer::GetCrossDylib<std::vector<LocalPayload>>();
}

static TypeIdTestPeer::CrossDylibRttiImpl MakeStaticLocalArray() {
  struct LocalPayload {
    double value;
  };
  return TypeIdTestPeer::GetCrossDylib<LocalPayload[4]>();
}

static TypeIdTestPeer::CrossDylibRttiImpl MakeStaticLocalStdArray() {
  struct LocalPayload {
    double value;
  };
  return TypeIdTestPeer::GetCrossDylib<std::array<LocalPayload, 4>>();
}

static TypeIdTestPeer::CrossDylibRttiImpl MakeStaticLocalFnPtr() {
  struct LocalPayload {
    double value;
  };
  return TypeIdTestPeer::GetCrossDylib<void (*)(LocalPayload&)>();
}

static TypeIdTestPeer::CrossDylibRttiImpl MakeStaticLocalEnumTypeNttp() {
  struct LocalPayload {
    double value;
  };
  return TypeIdTestPeer::GetCrossDylib<
      EnumAndTypeWrapper<EnumHolder<int>::Kind::kTen, LocalPayload>>();
}

static TypeIdTestPeer::CrossDylibRttiImpl MakeStaticLocalEnumIntNttp() {
  struct LocalPayload {
    double value;
  };
  return TypeIdTestPeer::GetCrossDylib<
      EnumAndTypeWrapper<IntEnumHolder<42>::Kind::kOne, LocalPayload>>();
}

static TypeIdTestPeer::CrossDylibRttiImpl MakeStaticLocalEnumArrayNttp() {
  struct LocalPayload {
    double value;
  };
  return TypeIdTestPeer::GetCrossDylib<
      EnumAndTypeWrapper<ArrayEnumHolder<int[10]>::Kind::kOne, LocalPayload>>();
}
#endif  // MEDIAPIPE_HAS_RTTI && !defined(_MSC_VER)

namespace {

TEST(TypeIdTest, EqualityOrderingAndAbslHashConsistency) {
  constexpr TypeId kIntId = kTypeId<int>;
  constexpr TypeId kDoubleId = kTypeId<double>;
  constexpr TypeId kStringId = kTypeId<std::string>;

  EXPECT_EQ(kIntId, TypeId::Of<int>());
  EXPECT_FALSE(kIntId == kDoubleId);
  EXPECT_EQ(kIntId.hash_code(), TypeId::Of<int>().hash_code());
  EXPECT_EQ(absl::HashOf(kIntId), absl::HashOf(TypeId::Of<int>()));
  EXPECT_FALSE(kIntId < kIntId);
  EXPECT_NE(kIntId < kDoubleId, kDoubleId < kIntId);

  std::map<TypeId, int> ordered_map;
  ordered_map[kIntId] = 1;
  ordered_map[kDoubleId] = 2;
  ordered_map[kStringId] = 3;
  EXPECT_EQ(ordered_map[TypeId::Of<int>()], 1);
  EXPECT_EQ(ordered_map[TypeId::Of<double>()], 2);
  EXPECT_EQ(ordered_map[TypeId::Of<std::string>()], 3);

  absl::flat_hash_map<TypeId, int> hash_map;
  hash_map[kIntId] = 10;
  hash_map[kDoubleId] = 20;
  hash_map[kStringId] = 30;
  EXPECT_EQ(hash_map[TypeId::Of<int>()], 10);
  EXPECT_EQ(hash_map[TypeId::Of<double>()], 20);
  EXPECT_EQ(hash_map[TypeId::Of<std::string>()], 30);
}

#if MEDIAPIPE_HAS_RTTI
TEST(CrossDylibRttiTest, SimulatedCrossDylibCopiesMatchByMangledName) {
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kCopyA =
      TypeIdTestPeer::FromGetter(&GetSimulatedCrossDylibCopyA);
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kCopyB =
      TypeIdTestPeer::FromGetter(&GetSimulatedCrossDylibCopyB);
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kHashCollision =
      TypeIdTestPeer::FromGetter(&GetSimulatedHashCollisionType);

  ASSERT_NE(kCopyA.get().info, kCopyB.get().info);
  ASSERT_NE(kCopyA.get().name, kCopyB.get().name);
  EXPECT_EQ(kCopyA, kCopyB);
  EXPECT_FALSE(kCopyA != kCopyB);
  EXPECT_EQ(kCopyA.hash_code(), kCopyB.hash_code());
  EXPECT_FALSE(kCopyA < kCopyB);
  EXPECT_FALSE(kCopyB < kCopyA);

  ASSERT_EQ(kCopyA.hash_code(), kHashCollision.hash_code());
  EXPECT_NE(kCopyA, kHashCollision);
  EXPECT_NE(kCopyA < kHashCollision, kHashCollision < kCopyA);
}

TEST(CrossDylibRttiTest, ParserHandlesNestedEnumNttpsAndFailsClosed) {
  // Extended floating-point (`DF32_`) inside a templated enum NTTP stays
  // synchronized for both external and following local types.
  EXPECT_FALSE(TypeIdTestPeer::IsLocalTypeName(
      "7WrapperILN10EnumHolderIDF32_E1EE10E18ExternalTestStructE"));
  EXPECT_TRUE(TypeIdTestPeer::IsLocalTypeName(
      "7WrapperILN10EnumHolderIDF32_E1EE10EZ3foovE12LocalPayloadE"));
  // Negative enum literal followed by external vs local type.
  EXPECT_FALSE(TypeIdTestPeer::IsLocalTypeName(
      "7WrapperILN10EnumHolderIiE1EEn10E18ExternalTestStructE"));
  EXPECT_TRUE(TypeIdTestPeer::IsLocalTypeName(
      "7WrapperILN10EnumHolderIiE1EEn10EZ3foovE12LocalPayloadE"));
  // Vendor-extended qualifier (`U<source-name>`) stays external while closure
  // (`Ul...E`) and unnamed (`Ut..._`) types stay local.
  EXPECT_FALSE(TypeIdTestPeer::IsLocalTypeName("U8__strongP11objc_object"));
  EXPECT_TRUE(TypeIdTestPeer::IsLocalTypeName("UliE"));
  EXPECT_TRUE(TypeIdTestPeer::IsLocalTypeName("Ut0_"));
  // GCC unnamed aggregates (`._anon_<N>`, `._<N>`, `__anon_<N>`) and alternate
  // anonymous-namespace prefixes (`_GLOBAL_.N_`, `_GLOBAL_$N_`) must stay
  // local.
  EXPECT_TRUE(TypeIdTestPeer::IsLocalTypeName("N9mediapipe8._anon_0E"));
  EXPECT_TRUE(TypeIdTestPeer::IsLocalTypeName("N9mediapipe3._0E"));
  EXPECT_TRUE(TypeIdTestPeer::IsLocalTypeName("N9mediapipe8__anon_0E"));
  EXPECT_TRUE(TypeIdTestPeer::IsLocalTypeName("N12_GLOBAL_.N_13FooE"));
  EXPECT_TRUE(TypeIdTestPeer::IsLocalTypeName("N12_GLOBAL_$N_13FooE"));
  // Unsupported expressions, string/lambda primary literals, template params,
  // malformed/truncated inputs, trailing garbage, and excessive nesting must
  // fail closed (treated as local).
  EXPECT_TRUE(TypeIdTestPeer::IsLocalTypeName(nullptr));
  EXPECT_TRUE(TypeIdTestPeer::IsLocalTypeName(""));
  EXPECT_TRUE(TypeIdTestPeer::IsLocalTypeName("7WrapperILA4_cEE"));
  EXPECT_TRUE(TypeIdTestPeer::IsLocalTypeName("7WrapperILUliEEE"));
  EXPECT_TRUE(TypeIdTestPeer::IsLocalTypeName("T0_"));
  EXPECT_TRUE(TypeIdTestPeer::IsLocalTypeName(
      "7WrapperIXplLi1ELi2EE18ExternalTestStructE"));
  EXPECT_TRUE(TypeIdTestPeer::IsLocalTypeName("N9mediapipe3FooEtrailing"));
  EXPECT_TRUE(TypeIdTestPeer::IsLocalTypeName("N9mediapipe99Truncated"));
  // Deeply nested valid external templates (well beyond 12 levels) must remain
  // external, while excessive nesting (> kMaxParserDepth) fails closed.
  std::string nested_external;
  for (int i = 0; i < 20; ++i) nested_external += "N9mediapipe3BoxI";
  nested_external.push_back('i');
  for (int i = 0; i < 20; ++i) nested_external += "EE";
  EXPECT_FALSE(TypeIdTestPeer::IsLocalTypeName(nested_external.c_str()));

  std::string deep_pointers(300, 'P');
  deep_pointers.push_back('i');
  EXPECT_TRUE(TypeIdTestPeer::IsLocalTypeName(deep_pointers.c_str()));
}

TEST(CrossDylibRttiTest, PreservesTopLevelCvAndReferenceQualifiers) {
  const std::vector<TypeIdTestPeer::CrossDylibRttiImpl> variants = {
      TypeIdTestPeer::GetCrossDylib<int>(),
      TypeIdTestPeer::GetCrossDylib<const int>(),
      TypeIdTestPeer::GetCrossDylib<volatile int>(),
      TypeIdTestPeer::GetCrossDylib<const volatile int>(),
      TypeIdTestPeer::GetCrossDylib<int&>(),
      TypeIdTestPeer::GetCrossDylib<const int&>(),
      TypeIdTestPeer::GetCrossDylib<int&&>(),
      TypeIdTestPeer::GetCrossDylib<const int&&>(),
  };

  for (size_t i = 0; i < variants.size(); ++i) {
    EXPECT_EQ(variants[i], variants[i]);
    EXPECT_FALSE(variants[i] < variants[i]);
    for (size_t j = i + 1; j < variants.size(); ++j) {
      EXPECT_NE(variants[i], variants[j]);
      EXPECT_NE(variants[i].hash_code(), variants[j].hash_code());
      EXPECT_NE(variants[i] < variants[j], variants[j] < variants[i]);
    }
  }
}

#if !defined(_MSC_VER)
// The tests below inspect compiler-generated `typeid(T).name()` strings under
// the Itanium C++ ABI, which MSVC does not use.
TEST(CrossDylibRttiTest, ConstexprAndDeterministicHash) {
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kIntA =
      TypeIdTestPeer::GetCrossDylib<int>();
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kIntB =
      TypeIdTestPeer::GetCrossDylib<int>();
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kDouble =
      TypeIdTestPeer::GetCrossDylib<double>();
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kExternal =
      TypeIdTestPeer::GetCrossDylib<ExternalTestStruct>();

  EXPECT_EQ(kIntA, kIntB);
  EXPECT_NE(kIntA, kDouble);
  EXPECT_NE(kIntA, kExternal);
  EXPECT_EQ(kIntA.hash_code(), kIntB.hash_code());
  EXPECT_EQ(kIntA.hash_code(),
            TypeIdTestPeer::HashTypeName(typeid(int).name()));
  EXPECT_EQ(kExternal.hash_code(),
            TypeIdTestPeer::HashTypeName(typeid(ExternalTestStruct).name()));
  EXPECT_FALSE(kExternal.get().is_local);
  EXPECT_FALSE(kExternal.name().empty());
}

TEST(CrossDylibRttiTest, ExternalTypesWithZInNameAreNotLocal) {
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kZoo =
      TypeIdTestPeer::GetCrossDylib<Zoo>();
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kFooZLib =
      TypeIdTestPeer::GetCrossDylib<FooZLib>();
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kZooPtr =
      TypeIdTestPeer::GetCrossDylib<const Zoo*>();
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kZooArray =
      TypeIdTestPeer::GetCrossDylib<std::array<Zoo, 4>>();
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kIntConstant =
      TypeIdTestPeer::GetCrossDylib<std::integral_constant<int, 42>>();
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kEnumConstant =
      TypeIdTestPeer::GetCrossDylib<
          std::integral_constant<ExternalTestEnum, ExternalTestEnum::kValue>>();
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kPtrArgTemplate =
      TypeIdTestPeer::GetCrossDylib<
          PointerArgTemplate<&kExternalTemplateArg>>();
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kNegativeIntConstant =
      TypeIdTestPeer::GetCrossDylib<std::integral_constant<int, -5>>();
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kEnumTypeNttpExternal =
      TypeIdTestPeer::GetCrossDylib<EnumAndTypeWrapper<
          EnumHolder<int>::Kind::kTen, ExternalTestStruct>>();
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kEnumIntNttpExternal =
      TypeIdTestPeer::GetCrossDylib<EnumAndTypeWrapper<
          IntEnumHolder<42>::Kind::kOne, ExternalTestStruct>>();
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kEnumArrayNttpExternal =
      TypeIdTestPeer::GetCrossDylib<EnumAndTypeWrapper<
          ArrayEnumHolder<int[10]>::Kind::kOne, ExternalTestStruct>>();
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kComplexAbslMap =
      TypeIdTestPeer::GetCrossDylib<
          absl::flat_hash_map<std::string, std::vector<int>>>();
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kStdFunction =
      TypeIdTestPeer::GetCrossDylib<
          std::function<void(const std::string&, int)>>();
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kEmptyTuple =
      TypeIdTestPeer::GetCrossDylib<std::tuple<>>();
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kTuple =
      TypeIdTestPeer::GetCrossDylib<
          std::tuple<int, double, ExternalTestStruct>>();

  EXPECT_FALSE(kZoo.get().is_local);
  EXPECT_FALSE(kFooZLib.get().is_local);
  EXPECT_FALSE(kZooPtr.get().is_local);
  EXPECT_FALSE(kZooArray.get().is_local);
  EXPECT_FALSE(kIntConstant.get().is_local);
  EXPECT_FALSE(kEnumConstant.get().is_local);
  EXPECT_FALSE(kPtrArgTemplate.get().is_local);
  EXPECT_FALSE(kNegativeIntConstant.get().is_local);
  EXPECT_FALSE(kEnumTypeNttpExternal.get().is_local);
  EXPECT_FALSE(kEnumIntNttpExternal.get().is_local);
  EXPECT_FALSE(kEnumArrayNttpExternal.get().is_local);
  EXPECT_FALSE(kComplexAbslMap.get().is_local);
  EXPECT_FALSE(kStdFunction.get().is_local);
  EXPECT_FALSE(kEmptyTuple.get().is_local);
  EXPECT_FALSE(kTuple.get().is_local);

  // Internal-linkage non-type template arguments (both global `L_ZL...` and
  // namespace-scoped `L_ZN...L...`) must be treated as local.
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kGlobalStaticPtrArg =
      TypeIdTestPeer::GetCrossDylib<
          IntPointerArgTemplate<&kGlobalStaticTemplateArg>>();
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kNamespaceStaticPtrArg =
      TypeIdTestPeer::GetCrossDylib<
          PointerArgTemplate<&kNamespaceStaticTemplateArg>>();
  EXPECT_TRUE(kGlobalStaticPtrArg.get().is_local);
  EXPECT_TRUE(kNamespaceStaticPtrArg.get().is_local);

  // Closure (`Ul...E`) and unnamed (`Ut..._`) types at namespace scope must
  // also stay isolated by pointer identity.
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kClosureType =
      TypeIdTestPeer::GetCrossDylib<decltype(kNamespaceStaticLambda)>();
  constexpr TypeIdTestPeer::CrossDylibRttiImpl kUnnamedStructType =
      TypeIdTestPeer::GetCrossDylib<decltype(kNamespaceUnnamedStruct)>();
  EXPECT_TRUE(kClosureType.get().is_local);
  EXPECT_TRUE(kUnnamedStructType.get().is_local);
}

TEST(CrossDylibRttiTest, DistinctAnonymousNamespaceTypesAcrossTusDoNotCollide) {
  TypeIdTestPeer::CrossDylibRttiImpl local_anon =
      TypeIdTestPeer::GetCrossDylib<AnonPayload>();
  TypeIdTestPeer::CrossDylibRttiImpl helper_anon =
      GetHelperAnonStructCrossDylibRtti();

  ASSERT_STREQ(local_anon.get().name, helper_anon.get().name);
  EXPECT_TRUE(local_anon.get().is_local);
  EXPECT_TRUE(helper_anon.get().is_local);
  EXPECT_EQ(local_anon, TypeIdTestPeer::GetCrossDylib<AnonPayload>());
  EXPECT_NE(local_anon, helper_anon);
  EXPECT_FALSE(local_anon == helper_anon);
  EXPECT_NE(local_anon.hash_code(), helper_anon.hash_code());
  EXPECT_NE(local_anon < helper_anon, helper_anon < local_anon);

  // Templates parameterized on anonymous-namespace types must also stay
  // distinct across translation units.
  TypeIdTestPeer::CrossDylibRttiImpl local_anon_vec =
      TypeIdTestPeer::GetCrossDylib<std::vector<AnonPayload>>();
  TypeIdTestPeer::CrossDylibRttiImpl helper_anon_vec =
      GetHelperAnonVectorCrossDylibRtti();
  ASSERT_STREQ(local_anon_vec.get().name, helper_anon_vec.get().name);
  EXPECT_TRUE(local_anon_vec.get().is_local);
  EXPECT_TRUE(helper_anon_vec.get().is_local);
  EXPECT_NE(local_anon_vec, helper_anon_vec);
  EXPECT_NE(local_anon_vec.hash_code(), helper_anon_vec.hash_code());
  EXPECT_NE(local_anon_vec < helper_anon_vec, helper_anon_vec < local_anon_vec);
}

TEST(CrossDylibRttiTest, DistinctFunctionLocalTypesAcrossTusDoNotCollide) {
  TypeIdTestPeer::CrossDylibRttiImpl local_type = MakeStaticLocal();
  TypeIdTestPeer::CrossDylibRttiImpl helper_type =
      GetHelperStaticFuncLocalCrossDylibRtti();

  ASSERT_STREQ(local_type.get().name, helper_type.get().name);
  EXPECT_TRUE(local_type.get().is_local);
  EXPECT_TRUE(helper_type.get().is_local);
  EXPECT_EQ(local_type, MakeStaticLocal());
  EXPECT_NE(local_type, helper_type);
  EXPECT_NE(local_type.hash_code(), helper_type.hash_code());
  EXPECT_NE(local_type < helper_type, helper_type < local_type);

  TypeIdTestPeer::CrossDylibRttiImpl local_ptr = MakeStaticLocalPtr();
  TypeIdTestPeer::CrossDylibRttiImpl helper_ptr =
      GetHelperStaticFuncLocalPtrCrossDylibRtti();
  ASSERT_STREQ(local_ptr.get().name, helper_ptr.get().name);
  EXPECT_TRUE(local_ptr.get().is_local);
  EXPECT_TRUE(helper_ptr.get().is_local);
  EXPECT_NE(local_ptr, helper_ptr);
  EXPECT_NE(local_ptr.hash_code(), helper_ptr.hash_code());
  EXPECT_NE(local_ptr < helper_ptr, helper_ptr < local_ptr);

  // Compound types wrapping function-local types (templates, arrays, function
  // pointers with references) must also stay distinct across translation units.
  TypeIdTestPeer::CrossDylibRttiImpl local_vec = MakeStaticLocalVector();
  TypeIdTestPeer::CrossDylibRttiImpl helper_vec =
      GetHelperStaticFuncLocalVectorCrossDylibRtti();
  ASSERT_STREQ(local_vec.get().name, helper_vec.get().name);
  EXPECT_TRUE(local_vec.get().is_local);
  EXPECT_TRUE(helper_vec.get().is_local);
  EXPECT_NE(local_vec, helper_vec);
  EXPECT_NE(local_vec.hash_code(), helper_vec.hash_code());
  EXPECT_NE(local_vec < helper_vec, helper_vec < local_vec);

  TypeIdTestPeer::CrossDylibRttiImpl local_arr = MakeStaticLocalArray();
  TypeIdTestPeer::CrossDylibRttiImpl helper_arr =
      GetHelperStaticFuncLocalArrayCrossDylibRtti();
  ASSERT_STREQ(local_arr.get().name, helper_arr.get().name);
  EXPECT_TRUE(local_arr.get().is_local);
  EXPECT_TRUE(helper_arr.get().is_local);
  EXPECT_NE(local_arr, helper_arr);
  EXPECT_NE(local_arr.hash_code(), helper_arr.hash_code());
  EXPECT_NE(local_arr < helper_arr, helper_arr < local_arr);

  TypeIdTestPeer::CrossDylibRttiImpl local_std_arr = MakeStaticLocalStdArray();
  TypeIdTestPeer::CrossDylibRttiImpl helper_std_arr =
      GetHelperStaticFuncLocalStdArrayCrossDylibRtti();
  ASSERT_STREQ(local_std_arr.get().name, helper_std_arr.get().name);
  EXPECT_TRUE(local_std_arr.get().is_local);
  EXPECT_TRUE(helper_std_arr.get().is_local);
  EXPECT_NE(local_std_arr, helper_std_arr);
  EXPECT_NE(local_std_arr.hash_code(), helper_std_arr.hash_code());
  EXPECT_NE(local_std_arr < helper_std_arr, helper_std_arr < local_std_arr);

  TypeIdTestPeer::CrossDylibRttiImpl local_fn = MakeStaticLocalFnPtr();
  TypeIdTestPeer::CrossDylibRttiImpl helper_fn =
      GetHelperStaticFuncLocalFnPtrCrossDylibRtti();
  ASSERT_STREQ(local_fn.get().name, helper_fn.get().name);
  EXPECT_TRUE(local_fn.get().is_local);
  EXPECT_TRUE(helper_fn.get().is_local);
  EXPECT_NE(local_fn, helper_fn);
  EXPECT_NE(local_fn.hash_code(), helper_fn.hash_code());
  EXPECT_NE(local_fn < helper_fn, helper_fn < local_fn);

  // Templated enum NTTPs (`LN...I...E...E<val>E`, including nested integer
  // literal `Li42E` and array `A10_i` arguments) followed by a function-local
  // type must remain synchronized and isolate distinct TUs.
  TypeIdTestPeer::CrossDylibRttiImpl local_enum_type =
      MakeStaticLocalEnumTypeNttp();
  TypeIdTestPeer::CrossDylibRttiImpl helper_enum_type =
      GetHelperStaticFuncLocalEnumTypeNttpCrossDylibRtti();
  ASSERT_STREQ(local_enum_type.get().name, helper_enum_type.get().name);
  EXPECT_TRUE(local_enum_type.get().is_local);
  EXPECT_TRUE(helper_enum_type.get().is_local);
  EXPECT_NE(local_enum_type, helper_enum_type);
  EXPECT_NE(local_enum_type.hash_code(), helper_enum_type.hash_code());
  EXPECT_NE(local_enum_type < helper_enum_type,
            helper_enum_type < local_enum_type);

  TypeIdTestPeer::CrossDylibRttiImpl local_enum_int =
      MakeStaticLocalEnumIntNttp();
  TypeIdTestPeer::CrossDylibRttiImpl helper_enum_int =
      GetHelperStaticFuncLocalEnumIntNttpCrossDylibRtti();
  ASSERT_STREQ(local_enum_int.get().name, helper_enum_int.get().name);
  EXPECT_TRUE(local_enum_int.get().is_local);
  EXPECT_TRUE(helper_enum_int.get().is_local);
  EXPECT_NE(local_enum_int, helper_enum_int);
  EXPECT_NE(local_enum_int.hash_code(), helper_enum_int.hash_code());
  EXPECT_NE(local_enum_int < helper_enum_int, helper_enum_int < local_enum_int);

  TypeIdTestPeer::CrossDylibRttiImpl local_enum_arr =
      MakeStaticLocalEnumArrayNttp();
  TypeIdTestPeer::CrossDylibRttiImpl helper_enum_arr =
      GetHelperStaticFuncLocalEnumArrayNttpCrossDylibRtti();
  ASSERT_STREQ(local_enum_arr.get().name, helper_enum_arr.get().name);
  EXPECT_TRUE(local_enum_arr.get().is_local);
  EXPECT_TRUE(helper_enum_arr.get().is_local);
  EXPECT_NE(local_enum_arr, helper_enum_arr);
  EXPECT_NE(local_enum_arr.hash_code(), helper_enum_arr.hash_code());
  EXPECT_NE(local_enum_arr < helper_enum_arr, helper_enum_arr < local_enum_arr);
}

TEST(CrossDylibRttiTest, StrictWeakOrderingAndHashConsistency) {
  const std::vector<TypeIdTestPeer::CrossDylibRttiImpl> items = {
      TypeIdTestPeer::GetCrossDylib<int>(),
      TypeIdTestPeer::GetCrossDylib<int>(),
      TypeIdTestPeer::GetCrossDylib<const int>(),
      TypeIdTestPeer::GetCrossDylib<int&>(),
      TypeIdTestPeer::GetCrossDylib<const int&>(),
      TypeIdTestPeer::GetCrossDylib<double>(),
      TypeIdTestPeer::GetCrossDylib<std::string>(),
      TypeIdTestPeer::GetCrossDylib<ExternalTestStruct>(),
      TypeIdTestPeer::FromGetter(&GetSimulatedCrossDylibCopyA),
      TypeIdTestPeer::FromGetter(&GetSimulatedCrossDylibCopyB),
      TypeIdTestPeer::FromGetter(&GetSimulatedHashCollisionType),
      TypeIdTestPeer::GetCrossDylib<AnonPayload>(),
      GetHelperAnonStructCrossDylibRtti(),
      MakeStaticLocal(),
      GetHelperStaticFuncLocalCrossDylibRtti(),
  };

  for (size_t i = 0; i < items.size(); ++i) {
    EXPECT_FALSE(items[i] < items[i]);
    EXPECT_TRUE(items[i] == items[i]);
    for (size_t j = 0; j < items.size(); ++j) {
      bool eq_ij = (items[i] == items[j]);
      bool eq_ji = (items[j] == items[i]);
      EXPECT_EQ(eq_ij, eq_ji);
      EXPECT_EQ(!eq_ij, items[i] != items[j]);

      bool lt_ij = (items[i] < items[j]);
      bool lt_ji = (items[j] < items[i]);
      if (lt_ij) {
        EXPECT_FALSE(lt_ji);
      }
      // Equivalence induced by operator< must match operator==.
      EXPECT_EQ(!lt_ij && !lt_ji, eq_ij);
      if (eq_ij) {
        EXPECT_EQ(items[i].hash_code(), items[j].hash_code());
      }
      for (size_t k = 0; k < items.size(); ++k) {
        if (lt_ij && (items[j] < items[k])) {
          EXPECT_TRUE(items[i] < items[k]);
        }
      }
    }
  }
}
#endif  // !defined(_MSC_VER)
#endif  // MEDIAPIPE_HAS_RTTI

}  // namespace
}  // namespace mediapipe
