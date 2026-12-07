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

#include "mediapipe/framework/tool/type_util_test_helper.h"

#include <array>
#include <vector>

#include "mediapipe/framework/port.h"

namespace mediapipe {
#if MEDIAPIPE_HAS_RTTI && !defined(_MSC_VER)
namespace {

struct AnonPayload {
  int value;
};

}  // namespace

// Intentionally declared `static` at namespace scope rather than inside an
// unnamed namespace so the mangled names match `type_util_test.cc` without
// containing `12_GLOBAL__N_1`, exercising the Itanium `<local-name>` scanner.
static TypeIdTestPeer::CrossDylibRttiImpl MakeStaticLocal() {
  struct LocalPayload {
    int value;
  };
  return TypeIdTestPeer::GetCrossDylib<LocalPayload>();
}

static TypeIdTestPeer::CrossDylibRttiImpl MakeStaticLocalPtr() {
  struct LocalPayload {
    int value;
  };
  return TypeIdTestPeer::GetCrossDylib<const LocalPayload*>();
}

static TypeIdTestPeer::CrossDylibRttiImpl MakeStaticLocalVector() {
  struct LocalPayload {
    int value;
  };
  return TypeIdTestPeer::GetCrossDylib<std::vector<LocalPayload>>();
}

static TypeIdTestPeer::CrossDylibRttiImpl MakeStaticLocalArray() {
  struct LocalPayload {
    int value;
  };
  return TypeIdTestPeer::GetCrossDylib<LocalPayload[4]>();
}

static TypeIdTestPeer::CrossDylibRttiImpl MakeStaticLocalStdArray() {
  struct LocalPayload {
    int value;
  };
  return TypeIdTestPeer::GetCrossDylib<std::array<LocalPayload, 4>>();
}

static TypeIdTestPeer::CrossDylibRttiImpl MakeStaticLocalFnPtr() {
  struct LocalPayload {
    int value;
  };
  return TypeIdTestPeer::GetCrossDylib<void (*)(LocalPayload&)>();
}

static TypeIdTestPeer::CrossDylibRttiImpl MakeStaticLocalEnumTypeNttp() {
  struct LocalPayload {
    int value;
  };
  return TypeIdTestPeer::GetCrossDylib<
      EnumAndTypeWrapper<EnumHolder<int>::Kind::kTen, LocalPayload>>();
}

static TypeIdTestPeer::CrossDylibRttiImpl MakeStaticLocalEnumIntNttp() {
  struct LocalPayload {
    int value;
  };
  return TypeIdTestPeer::GetCrossDylib<
      EnumAndTypeWrapper<IntEnumHolder<42>::Kind::kOne, LocalPayload>>();
}

static TypeIdTestPeer::CrossDylibRttiImpl MakeStaticLocalEnumArrayNttp() {
  struct LocalPayload {
    int value;
  };
  return TypeIdTestPeer::GetCrossDylib<
      EnumAndTypeWrapper<ArrayEnumHolder<int[10]>::Kind::kOne, LocalPayload>>();
}

TypeIdTestPeer::CrossDylibRttiImpl GetHelperAnonStructCrossDylibRtti() {
  return TypeIdTestPeer::GetCrossDylib<AnonPayload>();
}

TypeIdTestPeer::CrossDylibRttiImpl GetHelperAnonVectorCrossDylibRtti() {
  return TypeIdTestPeer::GetCrossDylib<std::vector<AnonPayload>>();
}

TypeIdTestPeer::CrossDylibRttiImpl GetHelperStaticFuncLocalCrossDylibRtti() {
  return MakeStaticLocal();
}

TypeIdTestPeer::CrossDylibRttiImpl GetHelperStaticFuncLocalPtrCrossDylibRtti() {
  return MakeStaticLocalPtr();
}

TypeIdTestPeer::CrossDylibRttiImpl
GetHelperStaticFuncLocalVectorCrossDylibRtti() {
  return MakeStaticLocalVector();
}

TypeIdTestPeer::CrossDylibRttiImpl
GetHelperStaticFuncLocalArrayCrossDylibRtti() {
  return MakeStaticLocalArray();
}

TypeIdTestPeer::CrossDylibRttiImpl
GetHelperStaticFuncLocalStdArrayCrossDylibRtti() {
  return MakeStaticLocalStdArray();
}

TypeIdTestPeer::CrossDylibRttiImpl
GetHelperStaticFuncLocalFnPtrCrossDylibRtti() {
  return MakeStaticLocalFnPtr();
}

TypeIdTestPeer::CrossDylibRttiImpl
GetHelperStaticFuncLocalEnumTypeNttpCrossDylibRtti() {
  return MakeStaticLocalEnumTypeNttp();
}

TypeIdTestPeer::CrossDylibRttiImpl
GetHelperStaticFuncLocalEnumIntNttpCrossDylibRtti() {
  return MakeStaticLocalEnumIntNttp();
}

TypeIdTestPeer::CrossDylibRttiImpl
GetHelperStaticFuncLocalEnumArrayNttpCrossDylibRtti() {
  return MakeStaticLocalEnumArrayNttp();
}
#endif  // MEDIAPIPE_HAS_RTTI && !defined(_MSC_VER)
}  // namespace mediapipe
