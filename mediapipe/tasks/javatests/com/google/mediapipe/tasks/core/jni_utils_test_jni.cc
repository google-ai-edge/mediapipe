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
#include <pthread.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "mediapipe/java/com/google/mediapipe/framework/jni/jni_util.h"
#include "mediapipe/tasks/c/core/mp_status.h"
#include "mediapipe/tasks/java/com/google/mediapipe/tasks/core/jni/jni_utils.h"

namespace {

using ::mediapipe::android::JavaListToStdStringVector;
using ::mediapipe::android::JMapToAbslStringMap;
using ::mediapipe::android::JStringToStdString;
using ::mediapipe::android::NewJavaBooleanArray;
using ::mediapipe::android::NewJavaByteArray;
using ::mediapipe::android::NewJavaFloatArray;
using ::mediapipe::android::NewJavaIntArray;
using ::mediapipe::android::NewJavaString;
using ::mediapipe::android::NewJavaStringArray;
using ::mediapipe::tasks::java::jni::ResultCallback;
using ::mediapipe::tasks::java::jni::ThrowIfError;

struct InvokeResultArgs {
  const ResultCallback* callback;
  const void* native_result;
  const void* native_image;
  int64_t timestamp_ms;
};

void* InvokeResultThread(void* raw_args) {
  auto* args = static_cast<InvokeResultArgs*>(raw_args);
  args->callback->InvokeResult(args->native_result, args->native_image,
                               args->timestamp_ms);
  return nullptr;
}

struct InvokeErrorArgs {
  const ResultCallback* callback;
  MpStatus status;
  bool has_message;
  std::string message;
};

void* InvokeErrorThread(void* raw_args) {
  auto* args = static_cast<InvokeErrorArgs*>(raw_args);
  args->callback->InvokeError(
      args->status, args->has_message ? args->message.c_str() : nullptr);
  return nullptr;
}

template <typename ArrayType, typename ElemType, typename NewJavaArrayFn>
ArrayType RoundTripPrimitiveArray(JNIEnv* env, ArrayType input,
                                  void (JNIEnv::*get_region)(ArrayType, jsize,
                                                             jsize, ElemType*),
                                  NewJavaArrayFn new_java_array) {
  const jsize length = env->GetArrayLength(input);
  std::vector<ElemType> values(static_cast<size_t>(length));
  if (length > 0) {
    (env->*get_region)(input, 0, length, values.data());
  }
  return new_java_array(env, values);
}

}  // namespace

extern "C" {

JNIEXPORT jstring JNICALL
Java_com_google_mediapipe_tasks_core_JniUtilsTest_nativeJStringToStdString(
    JNIEnv* env, jclass, jstring jstr) {
  std::string result = JStringToStdString(env, jstr);
  return NewJavaString(env, result);
}

JNIEXPORT jobjectArray JNICALL
Java_com_google_mediapipe_tasks_core_JniUtilsTest_nativeJavaListToStdStringVector(
    JNIEnv* env, jclass, jobject list) {
  std::vector<std::string> values = JavaListToStdStringVector(env, list);
  if (env->ExceptionCheck()) {
    return nullptr;
  }
  std::vector<const char*> ptrs;
  ptrs.reserve(values.size());
  for (const std::string& v : values) {
    ptrs.push_back(v.c_str());
  }
  return NewJavaStringArray(env, ptrs);
}

JNIEXPORT jobjectArray JNICALL
Java_com_google_mediapipe_tasks_core_JniUtilsTest_nativeJMapToAbslStringMap(
    JNIEnv* env, jclass, jobject map) {
  absl::flat_hash_map<std::string, std::string> values =
      JMapToAbslStringMap(env, map);
  if (env->ExceptionCheck()) {
    return nullptr;
  }
  std::vector<std::string> flattened;
  flattened.reserve(values.size() * 2);
  for (const auto& [key, value] : values) {
    flattened.push_back(key);
    flattened.push_back(value);
  }
  std::vector<const char*> ptrs;
  ptrs.reserve(flattened.size());
  for (const std::string& s : flattened) {
    ptrs.push_back(s.c_str());
  }
  return NewJavaStringArray(env, ptrs);
}

JNIEXPORT jstring JNICALL
Java_com_google_mediapipe_tasks_core_JniUtilsTest_nativeNewJavaStringFromBytes(
    JNIEnv* env, jclass, jbyteArray utf8_bytes) {
  jsize length = env->GetArrayLength(utf8_bytes);
  std::string bytes(static_cast<size_t>(length), '\0');
  if (length > 0) {
    env->GetByteArrayRegion(utf8_bytes, 0, length,
                            reinterpret_cast<jbyte*>(bytes.data()));
  }
  return NewJavaString(env, bytes);
}

JNIEXPORT jbooleanArray JNICALL
Java_com_google_mediapipe_tasks_core_JniUtilsTest_nativeNewJavaBooleanArray(
    JNIEnv* env, jclass, jbooleanArray input) {
  return RoundTripPrimitiveArray<jbooleanArray, jboolean>(
      env, input, &JNIEnv::GetBooleanArrayRegion, &NewJavaBooleanArray);
}

JNIEXPORT jbyteArray JNICALL
Java_com_google_mediapipe_tasks_core_JniUtilsTest_nativeNewJavaByteArray(
    JNIEnv* env, jclass, jbyteArray input) {
  return RoundTripPrimitiveArray<jbyteArray, jbyte>(
      env, input, &JNIEnv::GetByteArrayRegion, &NewJavaByteArray);
}

JNIEXPORT jintArray JNICALL
Java_com_google_mediapipe_tasks_core_JniUtilsTest_nativeNewJavaIntArray(
    JNIEnv* env, jclass, jintArray input) {
  return RoundTripPrimitiveArray<jintArray, jint>(
      env, input, &JNIEnv::GetIntArrayRegion, &NewJavaIntArray);
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_tasks_core_JniUtilsTest_nativeNewJavaFloatArray(
    JNIEnv* env, jclass, jfloatArray input) {
  return RoundTripPrimitiveArray<jfloatArray, jfloat>(
      env, input, &JNIEnv::GetFloatArrayRegion, &NewJavaFloatArray);
}

JNIEXPORT jobjectArray JNICALL
Java_com_google_mediapipe_tasks_core_JniUtilsTest_nativeNewJavaStringArrayWithNullsAndUtf8(
    JNIEnv* env, jclass) {
  static constexpr const char* kValues[] = {
      "hello", nullptr, "caf\xC3\xA9", "\xF0\x9F\x98\x80", "\xC0\x80",
  };
  return NewJavaStringArray(env, kValues);
}

JNIEXPORT jobjectArray JNICALL
Java_com_google_mediapipe_tasks_core_JniUtilsTest_nativeNewEmptyJavaStringArray(
    JNIEnv* env, jclass) {
  return NewJavaStringArray(env, {});
}

JNIEXPORT jboolean JNICALL
Java_com_google_mediapipe_tasks_core_JniUtilsTest_nativeThrowIfError(
    JNIEnv* env, jclass, jint status, jstring message) {
  char* error_msg = nullptr;
  if (message != nullptr) {
    std::string cpp_message = JStringToStdString(env, message);
    error_msg = strdup(cpp_message.c_str());
  }
  return ThrowIfError(env, static_cast<MpStatus>(status), error_msg)
             ? JNI_TRUE
             : JNI_FALSE;
}

JNIEXPORT jlong JNICALL
Java_com_google_mediapipe_tasks_core_JniUtilsTest_nativeCreateResultCallback(
    JNIEnv* env, jclass, jobject callback) {
  auto* holder = new ResultCallback();
  if (!holder->Init(env, callback)) {
    delete holder;
    return 0;
  }
  return reinterpret_cast<jlong>(holder);
}

JNIEXPORT void JNICALL
Java_com_google_mediapipe_tasks_core_JniUtilsTest_nativeInvokeResult(
    JNIEnv*, jclass, jlong handle, jlong native_result, jlong native_image,
    jlong timestamp_ms, jboolean on_background_thread) {
  auto* holder = reinterpret_cast<ResultCallback*>(handle);
  if (!on_background_thread) {
    holder->InvokeResult(reinterpret_cast<const void*>(native_result),
                         reinterpret_cast<const void*>(native_image),
                         timestamp_ms);
    return;
  }
  InvokeResultArgs args{
      holder,
      reinterpret_cast<const void*>(native_result),
      reinterpret_cast<const void*>(native_image),
      timestamp_ms,
  };
  pthread_t thread;
  if (pthread_create(&thread, nullptr, &InvokeResultThread, &args) == 0) {
    pthread_join(thread, nullptr);
  }
}

JNIEXPORT void JNICALL
Java_com_google_mediapipe_tasks_core_JniUtilsTest_nativeInvokeError(
    JNIEnv* env, jclass, jlong handle, jint status, jbyteArray message_bytes,
    jboolean on_background_thread) {
  auto* holder = reinterpret_cast<ResultCallback*>(handle);
  const bool has_message = message_bytes != nullptr;
  std::string message;
  if (has_message) {
    jsize length = env->GetArrayLength(message_bytes);
    message.resize(static_cast<size_t>(length));
    if (length > 0) {
      env->GetByteArrayRegion(message_bytes, 0, length,
                              reinterpret_cast<jbyte*>(message.data()));
    }
  }
  if (!on_background_thread) {
    holder->InvokeError(static_cast<MpStatus>(status),
                        has_message ? message.c_str() : nullptr);
    return;
  }
  InvokeErrorArgs args{
      holder,
      static_cast<MpStatus>(status),
      has_message,
      std::move(message),
  };
  pthread_t thread;
  if (pthread_create(&thread, nullptr, &InvokeErrorThread, &args) == 0) {
    pthread_join(thread, nullptr);
  }
}

JNIEXPORT void JNICALL
Java_com_google_mediapipe_tasks_core_JniUtilsTest_nativeResetResultCallback(
    JNIEnv* env, jclass, jlong handle, jboolean pass_null_env) {
  auto* holder = reinterpret_cast<ResultCallback*>(handle);
  holder->Reset(pass_null_env ? nullptr : env);
}

JNIEXPORT void JNICALL
Java_com_google_mediapipe_tasks_core_JniUtilsTest_nativeDestroyResultCallback(
    JNIEnv*, jclass, jlong handle) {
  delete reinterpret_cast<ResultCallback*>(handle);
}

}  // extern "C"
