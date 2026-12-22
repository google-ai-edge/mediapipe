/* Copyright 2022 The MediaPipe Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef MEDIAPIPE_TASKS_CC_CORE_MEDIAPIPE_BUILTIN_OP_RESOLVER_H_
#define MEDIAPIPE_TASKS_CC_CORE_MEDIAPIPE_BUILTIN_OP_RESOLVER_H_

#if defined(LITERT_DYNAMIC_RUNTIME)
#include "tflite/mutable_op_resolver.h"  // from @litert
#else
#include "tflite/kernels/register.h"  // from @litert
#endif                                // defined(LITERT_DYNAMIC_RUNTIME)

namespace mediapipe {
namespace tasks {
namespace core {
// Under dynamic LiteRT linking, builtin operators are provided by
// `libLiteRt.so` via `CApiOpResolver` fallback, so `MediaPipeBuiltinOpResolver`
// only registers MediaPipe's ABI-stable custom ops to avoid linking duplicate
// TFLite kernels and XNNPACK.
class MediaPipeBuiltinOpResolver
#if defined(LITERT_DYNAMIC_RUNTIME)
    : public tflite::MutableOpResolver {
#else
    : public tflite::ops::builtin::BuiltinOpResolver {
#endif  // defined(LITERT_DYNAMIC_RUNTIME)
 public:
  MediaPipeBuiltinOpResolver();
  MediaPipeBuiltinOpResolver(const MediaPipeBuiltinOpResolver& r) = delete;
};

}  // namespace core
}  // namespace tasks
}  // namespace mediapipe

#endif  // MEDIAPIPE_TASKS_CC_CORE_MEDIAPIPE_BUILTIN_OP_RESOLVER_H_
