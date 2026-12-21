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

#ifndef MEDIAPIPE_TASKS_JAVA_COM_GOOGLE_MEDIAPIPE_TASKS_CORE_JNI_BASE_OPTIONS_JNI_H_
#define MEDIAPIPE_TASKS_JAVA_COM_GOOGLE_MEDIAPIPE_TASKS_CORE_JNI_BASE_OPTIONS_JNI_H_

#include <jni.h>

#include <cstdint>
#include <string>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "mediapipe/tasks/c/core/base_options.h"

namespace mediapipe::tasks::java::jni {

// An MpBaseOptions that owns the strings and retains a JNI global reference to
// `model_buffer` (when non-null) so all pointers in `options_` remain valid for
// its lifetime. The constructor arguments correspond to the fields of
// MpBaseOptions: `model_buffer` is a non-empty direct ByteBuffer or null
// (honoring its current `position()` and `remaining()`), `model_path`,
// `app_id`, `app_version`, and `npu_dispatch_library_dir` may be null, and
// `delegate`, `host_environment`, and `host_system` are values of MpDelegate,
// MpHostEnvironment, and MpHostSystem.
//
// On invalid input or JNI failure, throws a Java exception and stops
// initializing; callers constructing ScopedBaseOptions directly should check
// `env->ExceptionCheck()` before reading `get()`.
class ScopedBaseOptions {
 public:
  ScopedBaseOptions(JNIEnv* env, jint model_fd,
                    jstring /*absl_nullable - not yet supported*/ model_path,
                    jobject /*absl_nullable - not yet supported*/ model_buffer,
                    jint delegate,
                    jstring /*absl_nullable - not yet supported*/ app_id,
                    jstring /*absl_nullable - not yet supported*/ app_version,
                    jint host_environment, jint host_system,
                    jstring /*absl_nullable - not yet supported*/
                        npu_dispatch_library_dir = nullptr);

  ScopedBaseOptions(const ScopedBaseOptions&) = delete;
  ScopedBaseOptions& operator=(const ScopedBaseOptions&) = delete;
  ~ScopedBaseOptions();

  void SetDelegateAndRuntimeOptions(
      JNIEnv* env, jint cpu_num_threads, jboolean cpu_use_xnnpack,
      jstring /*absl_nullable - not yet supported*/ gpu_cached_kernel_path,
      jstring /*absl_nullable - not yet supported*/ gpu_serialized_model_dir,
      jstring /*absl_nullable - not yet supported*/ gpu_model_token,
      jint gpu_backend, jlong litert_runtime_handle = 0,
      jlong litert_gpu_accelerator_handle = 0,
      jlong litert_runtime_context = 0);

  const MpBaseOptions* get() const { return &options_; }
  const MpBaseOptions* operator->() const { return &options_; }
  const MpBaseOptions& operator*() const { return options_; }

 private:
  MpBaseOptions options_ = {};
  std::string model_asset_path_str_;
  std::string app_id_str_;
  std::string app_version_str_;
  std::string npu_dispatch_library_dir_str_;
  std::string gpu_cached_kernel_path_str_;
  std::string gpu_serialized_model_dir_str_;
  std::string gpu_model_token_str_;
  jobject /*absl_nullable - not yet supported*/ model_buffer_ref_ = nullptr;
};

// Initializes the per-library AssetManager singleton at most once so MediaPipe
// can open models given as paths to app assets. Each domain JNI library calls
// this from its own domain JNI entry point so its own singleton is initialized.
// Returns JNI_FALSE if `context` is null, a JNI exception is pending, or
// initialization fails; returns JNI_TRUE once initialized.
jboolean InitializeAssetManager(
    JNIEnv* env, jobject /*absl_nullable - not yet supported*/ context,
    jstring /*absl_nullable - not yet supported*/ cache_dir_path);

// Allocates and populates a heap-allocated ScopedBaseOptions from flat JNI
// primitives. Returns 0 with a pending Java exception on failure. Must be freed
// with DestroyBaseOptions().
jlong CreateBaseOptions(
    JNIEnv* env, jint model_fd,
    jstring /*absl_nullable - not yet supported*/ model_path,
    jobject /*absl_nullable - not yet supported*/ model_buffer, jint delegate,
    jstring /*absl_nullable - not yet supported*/ app_id,
    jstring /*absl_nullable - not yet supported*/ app_version,
    jint host_environment, jint host_system,
    jstring /*absl_nullable - not yet supported*/ npu_dispatch_library_dir,
    jint cpu_num_threads, jboolean cpu_use_xnnpack,
    jstring /*absl_nullable - not yet supported*/ gpu_cached_kernel_path,
    jstring /*absl_nullable - not yet supported*/ gpu_serialized_model_dir,
    jstring /*absl_nullable - not yet supported*/ gpu_model_token,
    jint gpu_backend, jlong litert_runtime_handle,
    jlong litert_gpu_accelerator_handle, jlong litert_runtime_context);

// Frees a ScopedBaseOptions handle created by CreateBaseOptions().
void DestroyBaseOptions(jlong native_base_options);

// Returns the MpBaseOptions pointer owned by a native ScopedBaseOptions handle
// created with CreateBaseOptions(), or nullptr if `native_base_options` is 0.
inline const MpBaseOptions* /*absl_nullable - not yet supported*/ ToBaseOptions(
    jlong native_base_options) {
  return native_base_options != 0
             ? reinterpret_cast<const ScopedBaseOptions*>(
                   static_cast<uintptr_t>(native_base_options))
                   ->get()
             : nullptr;
}

}  // namespace mediapipe::tasks::java::jni

#endif  // MEDIAPIPE_TASKS_JAVA_COM_GOOGLE_MEDIAPIPE_TASKS_CORE_JNI_BASE_OPTIONS_JNI_H_
