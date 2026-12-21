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

#include "mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers/jni/matrix_jni.h"

#include <jni.h>

#include <cstddef>
#include <cstdint>
#include <limits>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/types/span.h"     // from @com_google_absl
#include "mediapipe/java/com/google/mediapipe/framework/jni/jni_util.h"
#include "mediapipe/tasks/c/components/containers/matrix.h"

namespace mediapipe::tasks::java::jni {

jfloatArray CreateJavaMatrixData(JNIEnv* env, const MpMatrix& m) {
  if (env->ExceptionCheck()) {
    return nullptr;
  }
  const uint64_t total = static_cast<uint64_t>(m.rows) * m.cols;
  if (total == 0) {
    return ::mediapipe::android::NewJavaFloatArray(env, {});
  }
  if (m.data == nullptr) {
    ::mediapipe::android::ThrowIfError(
        env, absl::InvalidArgumentError(
                 "Matrix data must not be null when rows * cols > 0."));
    return nullptr;
  }
  if (total > static_cast<uint64_t>(std::numeric_limits<jsize>::max())) {
    ::mediapipe::android::ThrowIfError(
        env, absl::InvalidArgumentError(
                 "Matrix size exceeds maximum Java array length."));
    return nullptr;
  }
  return ::mediapipe::android::NewJavaFloatArray(
      env, absl::MakeSpan(m.data, static_cast<size_t>(total)));
}

}  // namespace mediapipe::tasks::java::jni
