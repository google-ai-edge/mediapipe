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

#ifndef MEDIAPIPE_TASKS_JAVA_COM_GOOGLE_MEDIAPIPE_TASKS_CORE_JNI_JNI_UTILS_H_
#define MEDIAPIPE_TASKS_JAVA_COM_GOOGLE_MEDIAPIPE_TASKS_CORE_JNI_JNI_UTILS_H_

#include <jni.h>

#include <cstdint>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "mediapipe/java/com/google/mediapipe/framework/jni/jni_util.h"
#include "mediapipe/tasks/c/core/mp_status.h"

namespace mediapipe::tasks::java::jni {

// Re-export the `absl::Status` overload so callers using
// `mediapipe::tasks::java::jni::ThrowIfError` can handle both `absl::Status`
// and C API `(MpStatus, char*)` errors through one overload set.
using ::mediapipe::android::ThrowIfError;

// Unconditionally frees `error_msg` with `MpErrorFree()` if non-null. When
// `status` is not `kMpOk`, throws a `MediaPipeException` via
// `mediapipe::android::ThrowIfError` and returns true; otherwise returns false.
bool ThrowIfError(JNIEnv* env, MpStatus status,
                  char* /*absl_nullable - not yet supported*/ error_msg);

// Holds a global reference to a Java
// `com.google.mediapipe.tasks.core.NativeResultCallback` and invokes its
// `onResult` and `onError` methods from a C API `result_callback`.
//
// Store an instance in the heap-allocated native handle of the task and pass
// its address (or the handle's address) as `result_callback_user_data`:
//
//   if (result_callback != nullptr) {
//     if (!handle->callback.Init(env, result_callback)) {
//       return 0;
//     }
//     options.result_callback = &OnResult;
//     options.result_callback_user_data = &handle->callback;
//   }
//
// Close the C task (which waits for any in-flight callbacks to finish) before
// calling `Reset(env)` or destroying the handle.
class ResultCallback {
 public:
  ResultCallback() = default;
  ResultCallback(const ResultCallback&) = delete;
  ResultCallback& operator=(const ResultCallback&) = delete;
  ~ResultCallback();

  // Retains a global reference to `callback` and looks up its `onResult` and
  // `onError` methods. On failure, throws a Java exception and returns false.
  bool Init(JNIEnv* env,
            jobject /*absl_nullable - not yet supported*/ callback);

  // Releases the global reference to the Java callback, if any. The C task
  // that delivers to this callback must already be closed (or have failed to be
  // created), so that no callback call is in progress.
  void Reset(JNIEnv* /*absl_nullable - not yet supported*/ env);

  // Calls `onResult(native_result, native_image, timestamp_ms)` on the Java
  // callback. Safe to call from any thread; attaches an unattached native
  // thread to the Java VM until thread exit. The pointers only need to remain
  // valid during the call. Pass null for `native_image` and 0 for
  // `timestamp_ms` if the C callback has none.
  void InvokeResult(
      const void* /*absl_nullable - not yet supported*/ native_result,
      const void* /*absl_nullable - not yet supported*/ native_image,
      int64_t timestamp_ms) const;

  // Calls `onError(status, message)` on the Java callback. Safe to call from
  // any thread, like `InvokeResult()`.
  void InvokeError(
      MpStatus status,
      const char* /*absl_nullable - not yet supported*/ message) const;

 private:
  jobject callback_ = nullptr;
  jmethodID on_result_ = nullptr;
  jmethodID on_error_ = nullptr;
};

}  // namespace mediapipe::tasks::java::jni

#endif  // MEDIAPIPE_TASKS_JAVA_COM_GOOGLE_MEDIAPIPE_TASKS_CORE_JNI_JNI_UTILS_H_
