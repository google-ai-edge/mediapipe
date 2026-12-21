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

#include <jni.h>

#include <cstdint>
#include <type_traits>

#include "absl/types/span.h"  // from @com_google_absl
#include "mediapipe/java/com/google/mediapipe/framework/jni/jni_util.h"
#include "mediapipe/tasks/c/core/base_options.h"
#include "mediapipe/tasks/c/core/base_options_converter.h"
#include "mediapipe/tasks/cc/core/base_options.h"
#include "mediapipe/tasks/java/com/google/mediapipe/tasks/core/jni/base_options_jni.h"

namespace {

using ::mediapipe::android::NewJavaByteArray;
using ::mediapipe::android::NewJavaString;
using ::mediapipe::tasks::java::jni::CreateBaseOptions;
using ::mediapipe::tasks::java::jni::DestroyBaseOptions;
using ::mediapipe::tasks::java::jni::GetLiteRtSystemRuntimeHandles;
using ::mediapipe::tasks::java::jni::InitializeAssetManager;
using ::mediapipe::tasks::java::jni::ScopedBaseOptions;
using ::mediapipe::tasks::java::jni::ToBaseOptions;

static_assert(!std::is_copy_constructible_v<ScopedBaseOptions>);
static_assert(!std::is_copy_assignable_v<ScopedBaseOptions>);
static_assert(!std::is_move_constructible_v<ScopedBaseOptions>);
static_assert(!std::is_move_assignable_v<ScopedBaseOptions>);

jstring OptionalCStringToJava(JNIEnv* env, const char* value) {
  if (value == nullptr) {
    return nullptr;
  }
  return NewJavaString(env, value);
}

void ThrowAssertionError(JNIEnv* env, const char* message) {
  jclass cls = env->FindClass("java/lang/AssertionError");
  if (cls != nullptr) {
    env->ThrowNew(cls, message);
    env->DeleteLocalRef(cls);
  }
}

void ThrowIllegalStateException(JNIEnv* env, const char* message) {
  jclass cls = env->FindClass("java/lang/IllegalStateException");
  if (cls != nullptr) {
    env->ThrowNew(cls, message);
    env->DeleteLocalRef(cls);
  }
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeCreateBaseOptions(
    JNIEnv* env, jclass, jint model_fd, jstring model_path,
    jobject model_buffer, jint delegate, jstring app_id, jstring app_version,
    jint host_environment, jint host_system, jstring npu_dispatch_library_dir,
    jint cpu_num_threads, jboolean cpu_use_xnnpack,
    jstring gpu_cached_kernel_path, jstring gpu_serialized_model_dir,
    jstring gpu_model_token, jint gpu_backend, jlong litert_runtime_handle,
    jlong litert_gpu_accelerator_handle, jlong litert_runtime_context) {
  jlong handle = CreateBaseOptions(
      env, model_fd, model_path, model_buffer, delegate, app_id, app_version,
      host_environment, host_system, npu_dispatch_library_dir, cpu_num_threads,
      cpu_use_xnnpack, gpu_cached_kernel_path, gpu_serialized_model_dir,
      gpu_model_token, gpu_backend, litert_runtime_handle,
      litert_gpu_accelerator_handle, litert_runtime_context);
  if (env->ExceptionCheck() && handle != 0) {
    DestroyBaseOptions(handle);
    env->ExceptionClear();
    ThrowAssertionError(
        env, "CreateBaseOptions returned non-zero handle on pending exception");
    return 0;
  }
  return handle;
}

JNIEXPORT jlong JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeCreateBaseOptionsWithPendingException(
    JNIEnv* env, jclass, jstring model_path, jobject model_buffer,
    jstring gpu_model_token) {
  ThrowIllegalStateException(env, "pre-existing exception");
  jlong handle = CreateBaseOptions(
      env, /*model_fd=*/-1, model_path, model_buffer, MP_DELEGATE_CPU,
      /*app_id=*/nullptr, /*app_version=*/nullptr, MP_HOST_ENVIRONMENT_ANDROID,
      MP_HOST_SYSTEM_ANDROID, /*npu_dispatch_library_dir=*/nullptr,
      /*cpu_num_threads=*/-1, JNI_FALSE, /*gpu_cached_kernel_path=*/nullptr,
      /*gpu_serialized_model_dir=*/nullptr, gpu_model_token,
      MP_GPU_BACKEND_DEFAULT, /*litert_runtime_handle=*/0,
      /*litert_gpu_accelerator_handle=*/0, /*litert_runtime_context=*/0);
  if (handle != 0) {
    DestroyBaseOptions(handle);
    env->ExceptionClear();
    ThrowAssertionError(
        env, "CreateBaseOptions returned non-zero handle on pending exception");
  }
  return handle;
}

JNIEXPORT void JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeDestroyBaseOptions(
    JNIEnv*, jclass, jlong handle) {
  DestroyBaseOptions(handle);
}

JNIEXPORT jboolean JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeHasBaseOptions(
    JNIEnv*, jclass, jlong handle) {
  return ToBaseOptions(handle) != nullptr ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jint JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeGetFileDescriptor(
    JNIEnv*, jclass, jlong handle) {
  return ToBaseOptions(handle)->file_descriptor;
}

JNIEXPORT jstring JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeGetModelAssetPath(
    JNIEnv* env, jclass, jlong handle) {
  return OptionalCStringToJava(env, ToBaseOptions(handle)->model_asset_path);
}

JNIEXPORT jbyteArray JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeGetModelAssetBuffer(
    JNIEnv* env, jclass, jlong handle) {
  const MpBaseOptions* options = ToBaseOptions(handle);
  if (options->model_asset_buffer == nullptr) {
    return nullptr;
  }
  return NewJavaByteArray(
      env, absl::MakeConstSpan(
               reinterpret_cast<const jbyte*>(options->model_asset_buffer),
               options->model_asset_buffer_count));
}

JNIEXPORT jint JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeGetDelegate(
    JNIEnv*, jclass, jlong handle) {
  return static_cast<jint>(ToBaseOptions(handle)->delegate);
}

JNIEXPORT jint JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeGetHostEnvironment(
    JNIEnv*, jclass, jlong handle) {
  return static_cast<jint>(ToBaseOptions(handle)->host_environment);
}

JNIEXPORT jint JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeGetHostSystem(
    JNIEnv*, jclass, jlong handle) {
  return static_cast<jint>(ToBaseOptions(handle)->host_system);
}

JNIEXPORT jstring JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeGetAppId(
    JNIEnv* env, jclass, jlong handle) {
  return OptionalCStringToJava(env, ToBaseOptions(handle)->app_id);
}

JNIEXPORT jstring JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeGetAppVersion(
    JNIEnv* env, jclass, jlong handle) {
  return OptionalCStringToJava(env, ToBaseOptions(handle)->app_version);
}

JNIEXPORT jstring JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeGetNpuDispatchLibraryDir(
    JNIEnv* env, jclass, jlong handle) {
  return OptionalCStringToJava(env,
                               ToBaseOptions(handle)->npu_dispatch_library_dir);
}

JNIEXPORT jint JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeGetCpuNumThreads(
    JNIEnv*, jclass, jlong handle) {
  return ToBaseOptions(handle)->cpu_num_threads;
}

JNIEXPORT jboolean JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeGetCpuUseXnnpack(
    JNIEnv*, jclass, jlong handle) {
  return ToBaseOptions(handle)->cpu_use_xnnpack ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jstring JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeGetGpuCachedKernelPath(
    JNIEnv* env, jclass, jlong handle) {
  return OptionalCStringToJava(env,
                               ToBaseOptions(handle)->gpu_cached_kernel_path);
}

JNIEXPORT jstring JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeGetGpuSerializedModelDir(
    JNIEnv* env, jclass, jlong handle) {
  return OptionalCStringToJava(env,
                               ToBaseOptions(handle)->gpu_serialized_model_dir);
}

JNIEXPORT jstring JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeGetGpuModelToken(
    JNIEnv* env, jclass, jlong handle) {
  return OptionalCStringToJava(env, ToBaseOptions(handle)->gpu_model_token);
}

JNIEXPORT jint JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeGetGpuBackend(
    JNIEnv*, jclass, jlong handle) {
  return static_cast<jint>(ToBaseOptions(handle)->gpu_backend);
}

JNIEXPORT jlong JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeGetLiteRtRuntimeHandle(
    JNIEnv*, jclass, jlong handle) {
  return static_cast<jlong>(ToBaseOptions(handle)->litert_runtime_handle);
}

JNIEXPORT jlong JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeGetLiteRtGpuAcceleratorHandle(
    JNIEnv*, jclass, jlong handle) {
  return static_cast<jlong>(
      ToBaseOptions(handle)->litert_gpu_accelerator_handle);
}

JNIEXPORT jlong JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeGetLiteRtRuntimeContext(
    JNIEnv*, jclass, jlong handle) {
  return static_cast<jlong>(reinterpret_cast<uintptr_t>(
      ToBaseOptions(handle)->litert_runtime_context));
}

JNIEXPORT void JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeConvertToCppBaseOptions(
    JNIEnv*, jclass, jlong handle) {
  mediapipe::tasks::core::BaseOptions cpp_options;
  mediapipe::tasks::c::core::CppConvertToBaseOptions(*ToBaseOptions(handle),
                                                     &cpp_options);
}

JNIEXPORT jboolean JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeInitializeAssetManager(
    JNIEnv* env, jclass, jobject context, jstring cache_dir_path) {
  return InitializeAssetManager(env, context, cache_dir_path);
}

JNIEXPORT jlongArray JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeGetLiteRtSystemRuntimeHandles(
    JNIEnv* env, jclass, jobject system_runtime_handle,
    jboolean require_gpu_accelerator) {
  return GetLiteRtSystemRuntimeHandles(env, system_runtime_handle,
                                       require_gpu_accelerator);
}

JNIEXPORT jlongArray JNICALL
Java_com_google_mediapipe_tasks_core_BaseOptionsJniTest_nativeGetLiteRtSystemRuntimeHandlesWithPendingException(
    JNIEnv* env, jclass, jobject system_runtime_handle,
    jboolean require_gpu_accelerator) {
  ThrowIllegalStateException(env, "pre-existing exception");
  jlongArray result = GetLiteRtSystemRuntimeHandles(env, system_runtime_handle,
                                                    require_gpu_accelerator);
  if (result != nullptr) {
    env->DeleteLocalRef(result);
    env->ExceptionClear();
    ThrowAssertionError(
        env,
        "GetLiteRtSystemRuntimeHandles returned non-null on pending exception");
    return nullptr;
  }
  return result;
}

}  // extern "C"
