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

#include "mediapipe/tasks/java/com/google/mediapipe/tasks/core/jni/jni_utils.h"

#include <jni.h>

#include <cstdint>
#include <memory>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "absl/status/status.h"     // from @com_google_absl
#include "mediapipe/java/com/google/mediapipe/framework/jni/jni_util.h"
#include "mediapipe/tasks/c/core/common.h"
#include "mediapipe/tasks/c/core/mp_status.h"

namespace mediapipe::tasks::java::jni {

namespace {

// Logs and clears an exception that the Java callback has thrown. The callback
// runs on a thread of the task, where no Java caller could handle it.
void ClearCallbackException(JNIEnv* env) {
  if (env->ExceptionCheck()) {
    env->ExceptionDescribe();
    env->ExceptionClear();
  }
}

}  // namespace

bool ThrowIfError(JNIEnv* env, MpStatus status,
                  char* /*absl_nullable - not yet supported*/ error_msg) {
  std::unique_ptr<char, decltype(&MpErrorFree)> owned_msg(error_msg,
                                                          &MpErrorFree);
  if (status == kMpOk) {
    return false;
  }
  return mediapipe::android::ThrowIfError(
      env,
      absl::Status(static_cast<absl::StatusCode>(status),
                   error_msg != nullptr ? error_msg : "MediaPipe C API error"));
}

ResultCallback::~ResultCallback() { Reset(nullptr); }

bool ResultCallback::Init(
    JNIEnv* env, jobject /*absl_nullable - not yet supported*/ callback) {
  Reset(env);
  if (callback == nullptr) {
    ThrowIfError(
        env, absl::InvalidArgumentError("Result callback must not be null."));
    return false;
  }
  if (!mediapipe::java::SetJavaVM(env)) {
    ThrowIfError(env, absl::InternalError("Failed to initialize Java VM."));
    return false;
  }
  // If a method is missing, GetMethodID() throws a NoSuchMethodError, which is
  // left pending for the Java caller.
  jclass callback_cls = env->GetObjectClass(callback);
  jmethodID on_result = env->GetMethodID(callback_cls, "onResult", "(JJJ)V");
  jmethodID on_error = nullptr;
  if (on_result != nullptr) {
    on_error =
        env->GetMethodID(callback_cls, "onError", "(ILjava/lang/String;)V");
  }
  env->DeleteLocalRef(callback_cls);
  if (on_result == nullptr || on_error == nullptr) {
    return false;
  }

  jobject global_ref = env->NewGlobalRef(callback);
  if (global_ref == nullptr) {
    if (!env->ExceptionCheck()) {
      ThrowIfError(env, absl::InternalError(
                            "Failed to create global reference for callback."));
    }
    return false;
  }
  callback_ = global_ref;
  on_result_ = on_result;
  on_error_ = on_error;
  return true;
}

void ResultCallback::Reset(JNIEnv* /*absl_nullable - not yet supported*/ env) {
  if (callback_ == nullptr) {
    return;
  }
  if (env == nullptr) {
    env = mediapipe::java::GetJNIEnv();
  }
  if (env != nullptr) {
    env->DeleteGlobalRef(callback_);
  }
  callback_ = nullptr;
  on_result_ = nullptr;
  on_error_ = nullptr;
}

void ResultCallback::InvokeResult(
    const void* /*absl_nullable - not yet supported*/ native_result,
    const void* /*absl_nullable - not yet supported*/ native_image,
    int64_t timestamp_ms) const {
  if (callback_ == nullptr) {
    return;
  }
  JNIEnv* env = mediapipe::java::GetJNIEnv();
  if (env == nullptr) {
    return;
  }
  env->CallVoidMethod(
      callback_, on_result_, reinterpret_cast<jlong>(native_result),
      reinterpret_cast<jlong>(native_image), static_cast<jlong>(timestamp_ms));
  ClearCallbackException(env);
}

void ResultCallback::InvokeError(
    MpStatus status,
    const char* /*absl_nullable - not yet supported*/ message) const {
  if (callback_ == nullptr) {
    return;
  }
  JNIEnv* env = mediapipe::java::GetJNIEnv();
  if (env == nullptr) {
    return;
  }
  jstring message_str =
      mediapipe::android::NewJavaString(env, message != nullptr ? message : "");
  if (message_str == nullptr) {
    ClearCallbackException(env);
    return;
  }
  env->CallVoidMethod(callback_, on_error_, static_cast<jint>(status),
                      message_str);
  ClearCallbackException(env);
  env->DeleteLocalRef(message_str);
}

}  // namespace mediapipe::tasks::java::jni
