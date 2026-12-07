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

#ifndef MEDIAPIPE_FRAMEWORK_TOOL_TYPE_UTIL_TEST_HELPER_H_
#define MEDIAPIPE_FRAMEWORK_TOOL_TYPE_UTIL_TEST_HELPER_H_

#include <cstddef>

#include "mediapipe/framework/port.h"
#include "mediapipe/framework/tool/type_util.h"

namespace mediapipe {

struct TypeIdTestPeer {
#if MEDIAPIPE_HAS_RTTI
  using CrossDylibRttiImpl = TypeId::CrossDylibRttiImpl;
  using TypeMeta = TypeId::CrossDylibRttiImpl::TypeMeta;

  template <typename T>
  static constexpr CrossDylibRttiImpl GetCrossDylib() {
    return CrossDylibRttiImpl::Get<T>();
  }

  static constexpr CrossDylibRttiImpl FromGetter(const TypeMeta& (*getter)()) {
    return CrossDylibRttiImpl{getter};
  }

  static size_t HashTypeName(const char* name) {
    return CrossDylibRttiImpl::HashTypeName(name);
  }

  static bool IsLocalTypeName(const char* name) {
    return CrossDylibRttiImpl::IsLocalTypeName(name);
  }
#endif  // MEDIAPIPE_HAS_RTTI
};

#if MEDIAPIPE_HAS_RTTI && !defined(_MSC_VER)
template <typename T>
struct EnumHolder {
  enum class Kind { kTen = 10 };
};

template <int N>
struct IntEnumHolder {
  enum class Kind { kOne = 1 };
};

template <typename T>
struct ArrayEnumHolder {
  enum class Kind { kOne = 1 };
};

template <auto EnumVal, typename Payload>
struct EnumAndTypeWrapper {};

// Returns CrossDylibRttiImpl instances for internal-linkage and function-local
// types defined in a separate translation unit with the same names as types in
// type_util_test.cc.
TypeIdTestPeer::CrossDylibRttiImpl GetHelperAnonStructCrossDylibRtti();
TypeIdTestPeer::CrossDylibRttiImpl GetHelperAnonVectorCrossDylibRtti();
TypeIdTestPeer::CrossDylibRttiImpl GetHelperStaticFuncLocalCrossDylibRtti();
TypeIdTestPeer::CrossDylibRttiImpl GetHelperStaticFuncLocalPtrCrossDylibRtti();
TypeIdTestPeer::CrossDylibRttiImpl
GetHelperStaticFuncLocalVectorCrossDylibRtti();
TypeIdTestPeer::CrossDylibRttiImpl
GetHelperStaticFuncLocalArrayCrossDylibRtti();
TypeIdTestPeer::CrossDylibRttiImpl
GetHelperStaticFuncLocalStdArrayCrossDylibRtti();
TypeIdTestPeer::CrossDylibRttiImpl
GetHelperStaticFuncLocalFnPtrCrossDylibRtti();
TypeIdTestPeer::CrossDylibRttiImpl
GetHelperStaticFuncLocalEnumTypeNttpCrossDylibRtti();
TypeIdTestPeer::CrossDylibRttiImpl
GetHelperStaticFuncLocalEnumIntNttpCrossDylibRtti();
TypeIdTestPeer::CrossDylibRttiImpl
GetHelperStaticFuncLocalEnumArrayNttpCrossDylibRtti();
#endif  // MEDIAPIPE_HAS_RTTI && !defined(_MSC_VER)

}  // namespace mediapipe

#endif  // MEDIAPIPE_FRAMEWORK_TOOL_TYPE_UTIL_TEST_HELPER_H_
