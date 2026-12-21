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

#include "mediapipe/tasks/java/com/google/mediapipe/tasks/core/jni/base_options_jni.h"

#include <jni.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/status/status.h"     // from @com_google_absl
#include "absl/status/statusor.h"   // from @com_google_absl
#include "absl/strings/str_cat.h"   // from @com_google_absl
#include "mediapipe/java/com/google/mediapipe/framework/jni/jni_util.h"
#include "mediapipe/tasks/c/core/base_options.h"
#include "mediapipe/tasks/c/core/base_options_converter.h"

#ifdef __ANDROID__
#include "absl/base/attributes.h"        // from @com_google_absl
#include "absl/base/const_init.h"        // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "mediapipe/framework/port/singleton.h"
#include "mediapipe/util/android/asset_manager_util.h"
#endif  // __ANDROID__

namespace mediapipe::tasks::java::jni {

namespace {

using ::mediapipe::android::JStringToStdString;
using ::mediapipe::android::ThrowIfError;

// RAII owner for a JNI local reference. Safe to destroy with a pending Java
// exception (`DeleteLocalRef` is allowed while an exception is pending).
template <typename T>
class ScopedLocalRef {
 public:
  ScopedLocalRef(JNIEnv* env, T ref) : env_(env), ref_(ref) {}
  ScopedLocalRef(const ScopedLocalRef&) = delete;
  ScopedLocalRef& operator=(const ScopedLocalRef&) = delete;
  ~ScopedLocalRef() {
    if (ref_ != nullptr) {
      env_->DeleteLocalRef(ref_);
    }
  }

  T get() const { return ref_; }
  explicit operator bool() const { return ref_ != nullptr; }

 private:
  JNIEnv* env_;
  T ref_;
};

// Copies `jstr` into `out` and returns true on success. Clears `out` if `jstr`
// is null. Returns false if a JNI exception is pending before or after the
// conversion.
bool CopyJavaString(JNIEnv* env,
                    jstring /*absl_nullable - not yet supported*/ jstr,
                    std::string& out) {
  if (env->ExceptionCheck()) {
    return false;
  }
  if (jstr == nullptr) {
    out.clear();
    return true;
  }
  out = JStringToStdString(env, jstr);
  return !env->ExceptionCheck();
}

absl::StatusOr<MpDelegate> ToMpDelegate(jint delegate) {
  switch (delegate) {
    case MP_DELEGATE_DEFAULT:
      return MP_DELEGATE_DEFAULT;
    case MP_DELEGATE_CPU:
      return MP_DELEGATE_CPU;
    case MP_DELEGATE_GPU:
      return MP_DELEGATE_GPU;
    case MP_DELEGATE_EDGETPU_NNAPI:
      return MP_DELEGATE_EDGETPU_NNAPI;
    case MP_DELEGATE_NPU:
      return MP_DELEGATE_NPU;
    default:
      return absl::InvalidArgumentError(
          absl::StrCat("Invalid delegate value: ", delegate));
  }
}

absl::StatusOr<MpGpuBackend> ToMpGpuBackend(jint gpu_backend) {
  switch (gpu_backend) {
    case MP_GPU_BACKEND_DEFAULT:
      return MP_GPU_BACKEND_DEFAULT;
    case MP_GPU_BACKEND_OPENGL:
      return MP_GPU_BACKEND_OPENGL;
    case MP_GPU_BACKEND_OPENCL:
      return MP_GPU_BACKEND_OPENCL;
    case MP_GPU_BACKEND_WEBGPU:
      return MP_GPU_BACKEND_WEBGPU;
    default:
      return absl::InvalidArgumentError(
          absl::StrCat("Invalid GPU backend value: ", gpu_backend));
  }
}

}  // namespace

ScopedBaseOptions::ScopedBaseOptions(
    JNIEnv* env, jint model_fd,
    jstring /*absl_nullable - not yet supported*/ model_path,
    jobject /*absl_nullable - not yet supported*/ model_buffer, jint delegate,
    jstring /*absl_nullable - not yet supported*/ app_id,
    jstring /*absl_nullable - not yet supported*/ app_version,
    jint host_environment, jint host_system,
    jstring /*absl_nullable - not yet supported*/ npu_dispatch_library_dir) {
  if (env->ExceptionCheck()) {
    return;
  }

  options_.file_descriptor = model_fd;

  if (!CopyJavaString(env, model_path, model_asset_path_str_)) {
    return;
  }
  if (!model_asset_path_str_.empty()) {
    options_.model_asset_path = model_asset_path_str_.c_str();
  }

  if (model_buffer != nullptr) {
    ScopedLocalRef<jclass> byte_buffer_cls(
        env, env->FindClass("java/nio/ByteBuffer"));
    if (!byte_buffer_cls || env->ExceptionCheck()) {
      return;
    }
    if (!env->IsInstanceOf(model_buffer, byte_buffer_cls.get())) {
      if (!env->ExceptionCheck()) {
        ThrowIfError(env, absl::InvalidArgumentError(
                              "Model asset buffer must be a ByteBuffer."));
      }
      return;
    }

    void* buf_addr = env->GetDirectBufferAddress(model_buffer);
    if (env->ExceptionCheck()) {
      return;
    }
    const jlong buf_capacity = env->GetDirectBufferCapacity(model_buffer);
    if (env->ExceptionCheck()) {
      return;
    }
    if (buf_capacity < 0) {
      ThrowIfError(env, absl::InvalidArgumentError(
                            "Model asset buffer must be a direct ByteBuffer."));
      return;
    }
    if (buf_capacity == 0) {
      ThrowIfError(env, absl::InvalidArgumentError(
                            "Model asset buffer must not be empty."));
      return;
    }
    if (buf_addr == nullptr) {
      ThrowIfError(env, absl::InvalidArgumentError(
                            "Model asset buffer must be a direct ByteBuffer."));
      return;
    }

    jmethodID position_method =
        env->GetMethodID(byte_buffer_cls.get(), "position", "()I");
    if (position_method == nullptr || env->ExceptionCheck()) {
      return;
    }
    jmethodID remaining_method =
        env->GetMethodID(byte_buffer_cls.get(), "remaining", "()I");
    if (remaining_method == nullptr || env->ExceptionCheck()) {
      return;
    }

    const jint position = env->CallIntMethod(model_buffer, position_method);
    if (env->ExceptionCheck()) {
      return;
    }
    const jint remaining = env->CallIntMethod(model_buffer, remaining_method);
    if (env->ExceptionCheck()) {
      return;
    }
    if (remaining <= 0) {
      ThrowIfError(env, absl::InvalidArgumentError(
                            "Model asset buffer must not be empty."));
      return;
    }

    if (position < 0) {
      ThrowIfError(
          env, absl::InvalidArgumentError(
                   "Model asset buffer position and remaining size are out of "
                   "bounds."));
      return;
    }

    constexpr uint64_t kMaxBufferSize =
        std::min<uint64_t>(std::numeric_limits<unsigned int>::max(),
                           std::numeric_limits<size_t>::max());
    const uint64_t pos = static_cast<uint64_t>(position);
    const uint64_t len = static_cast<uint64_t>(remaining);
    const uint64_t cap = static_cast<uint64_t>(buf_capacity);
    if (pos > cap || len > cap - pos || pos > kMaxBufferSize ||
        len > kMaxBufferSize) {
      ThrowIfError(
          env, absl::InvalidArgumentError(
                   "Model asset buffer position and remaining size are out of "
                   "bounds."));
      return;
    }

    if (!mediapipe::java::SetJavaVM(env)) {
      ThrowIfError(env, absl::InternalError("Failed to initialize Java VM."));
      return;
    }
    jobject global_ref = env->NewGlobalRef(model_buffer);
    if (global_ref == nullptr) {
      if (!env->ExceptionCheck()) {
        ThrowIfError(
            env, absl::InternalError(
                     "Failed to create global reference for model buffer."));
      }
      return;
    }
    model_buffer_ref_ = global_ref;
    options_.model_asset_buffer =
        static_cast<const char*>(buf_addr) + static_cast<size_t>(pos);
    options_.model_asset_buffer_count = static_cast<unsigned int>(len);
  }

  absl::StatusOr<MpDelegate> mp_delegate = ToMpDelegate(delegate);
  if (!mp_delegate.ok()) {
    ThrowIfError(env, mp_delegate.status());
    return;
  }
  options_.delegate = *mp_delegate;
  options_.host_environment =
      mediapipe::tasks::c::core::ToMpHostEnvironment(host_environment);
  options_.host_system = mediapipe::tasks::c::core::ToMpHostSystem(host_system);

  if (!CopyJavaString(env, app_id, app_id_str_)) {
    return;
  }
  if (app_id != nullptr) {
    options_.app_id = app_id_str_.c_str();
  }

  if (!CopyJavaString(env, app_version, app_version_str_)) {
    return;
  }
  if (app_version != nullptr) {
    options_.app_version = app_version_str_.c_str();
  }

  if (!CopyJavaString(env, npu_dispatch_library_dir,
                      npu_dispatch_library_dir_str_)) {
    return;
  }
  if (!npu_dispatch_library_dir_str_.empty()) {
    options_.npu_dispatch_library_dir = npu_dispatch_library_dir_str_.c_str();
  }
}

ScopedBaseOptions::~ScopedBaseOptions() {
  if (model_buffer_ref_ != nullptr) {
    if (JNIEnv* env = mediapipe::java::GetJNIEnv(); env != nullptr) {
      env->DeleteGlobalRef(model_buffer_ref_);
    }
    model_buffer_ref_ = nullptr;
  }
}

void ScopedBaseOptions::SetDelegateAndRuntimeOptions(
    JNIEnv* env, jint cpu_num_threads, jboolean cpu_use_xnnpack,
    jstring /*absl_nullable - not yet supported*/ gpu_cached_kernel_path,
    jstring /*absl_nullable - not yet supported*/ gpu_serialized_model_dir,
    jstring /*absl_nullable - not yet supported*/ gpu_model_token,
    jint gpu_backend, jlong litert_runtime_handle,
    jlong litert_gpu_accelerator_handle, jlong litert_runtime_context) {
  if (env->ExceptionCheck()) {
    return;
  }

  options_.cpu_num_threads = cpu_num_threads;
  options_.cpu_use_xnnpack = cpu_use_xnnpack == JNI_TRUE;

  if (!CopyJavaString(env, gpu_cached_kernel_path,
                      gpu_cached_kernel_path_str_)) {
    return;
  }
  options_.gpu_cached_kernel_path = !gpu_cached_kernel_path_str_.empty()
                                        ? gpu_cached_kernel_path_str_.c_str()
                                        : nullptr;

  if (!CopyJavaString(env, gpu_serialized_model_dir,
                      gpu_serialized_model_dir_str_)) {
    return;
  }
  options_.gpu_serialized_model_dir =
      !gpu_serialized_model_dir_str_.empty()
          ? gpu_serialized_model_dir_str_.c_str()
          : nullptr;

  if (!CopyJavaString(env, gpu_model_token, gpu_model_token_str_)) {
    return;
  }
  options_.gpu_model_token =
      !gpu_model_token_str_.empty() ? gpu_model_token_str_.c_str() : nullptr;

  absl::StatusOr<MpGpuBackend> mp_gpu_backend = ToMpGpuBackend(gpu_backend);
  if (!mp_gpu_backend.ok()) {
    ThrowIfError(env, mp_gpu_backend.status());
    return;
  }
  options_.gpu_backend = *mp_gpu_backend;

  options_.litert_runtime_handle =
      static_cast<uintptr_t>(litert_runtime_handle);
  options_.litert_gpu_accelerator_handle =
      static_cast<uintptr_t>(litert_gpu_accelerator_handle);
  options_.litert_runtime_context = reinterpret_cast<const void*>(
      static_cast<uintptr_t>(litert_runtime_context));
}

jboolean InitializeAssetManager(
    JNIEnv* env, jobject /*absl_nullable - not yet supported*/ context,
    jstring /*absl_nullable - not yet supported*/ cache_dir_path) {
#ifdef __ANDROID__
  if (context == nullptr || env->ExceptionCheck()) {
    return JNI_FALSE;
  }
  ABSL_CONST_INIT static absl::Mutex asset_manager_mutex(absl::kConstInit);
  absl::MutexLock lock(asset_manager_mutex);
  mediapipe::AssetManager* asset_manager =
      Singleton<mediapipe::AssetManager>::get();
  if (asset_manager->GetAssetManager() != nullptr) {
    return JNI_TRUE;
  }
  std::string cache_dir = JStringToStdString(env, cache_dir_path);
  if (env->ExceptionCheck()) {
    return JNI_FALSE;
  }
  return asset_manager->InitializeFromContext(env, context, cache_dir)
             ? JNI_TRUE
             : JNI_FALSE;
#else
  return JNI_FALSE;
#endif  // __ANDROID__
}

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
    jlong litert_gpu_accelerator_handle, jlong litert_runtime_context) {
  auto base_options = std::make_unique<ScopedBaseOptions>(
      env, model_fd, model_path, model_buffer, delegate, app_id, app_version,
      host_environment, host_system, npu_dispatch_library_dir);
  if (env->ExceptionCheck()) {
    return 0;
  }
  base_options->SetDelegateAndRuntimeOptions(
      env, cpu_num_threads, cpu_use_xnnpack, gpu_cached_kernel_path,
      gpu_serialized_model_dir, gpu_model_token, gpu_backend,
      litert_runtime_handle, litert_gpu_accelerator_handle,
      litert_runtime_context);
  if (env->ExceptionCheck()) {
    return 0;
  }
  return static_cast<jlong>(
      reinterpret_cast<uintptr_t>(base_options.release()));
}

void DestroyBaseOptions(jlong native_base_options) {
  delete reinterpret_cast<ScopedBaseOptions*>(
      static_cast<uintptr_t>(native_base_options));
}

}  // namespace mediapipe::tasks::java::jni
