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
#include "mediapipe/tasks/c/components/processors/classifier_options.h"
#include "mediapipe/tasks/java/com/google/mediapipe/tasks/components/processors/jni/classifier_options_jni.h"

namespace {

using ::mediapipe::android::NewJavaString;
using ::mediapipe::android::NewJavaStringArray;
using ::mediapipe::tasks::java::jni::CreateClassifierOptions;
using ::mediapipe::tasks::java::jni::DestroyClassifierOptions;
using ::mediapipe::tasks::java::jni::ScopedClassifierOptions;
using ::mediapipe::tasks::java::jni::SetClassifierOptions;
using ::mediapipe::tasks::java::jni::ToClassifierOptions;

static_assert(!std::is_copy_constructible_v<ScopedClassifierOptions>);
static_assert(!std::is_copy_assignable_v<ScopedClassifierOptions>);
static_assert(!std::is_move_constructible_v<ScopedClassifierOptions>);
static_assert(!std::is_move_assignable_v<ScopedClassifierOptions>);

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
Java_com_google_mediapipe_tasks_components_processors_ClassifierOptionsJniTest_nativeCreateClassifierOptions(
    JNIEnv* env, jclass, jstring locale, jint max_results,
    jfloat score_threshold, jobject allowlist, jobject denylist) {
  jlong handle = CreateClassifierOptions(env, locale, max_results,
                                         score_threshold, allowlist, denylist);
  if (env->ExceptionCheck() && handle != 0) {
    DestroyClassifierOptions(handle);
    env->ExceptionClear();
    ThrowAssertionError(
        env, "CreateClassifierOptions returned non-zero handle on exception");
    return 0;
  }
  return handle;
}

JNIEXPORT jlong JNICALL
Java_com_google_mediapipe_tasks_components_processors_ClassifierOptionsJniTest_nativeCreateWithPendingException(
    JNIEnv* env, jclass, jstring locale, jobject allowlist, jobject denylist) {
  ThrowIllegalStateException(env, "pre-existing exception");
  jlong handle =
      CreateClassifierOptions(env, locale, /*max_results=*/3,
                              /*score_threshold=*/0.5f, allowlist, denylist);
  if (handle != 0) {
    DestroyClassifierOptions(handle);
    env->ExceptionClear();
    ThrowAssertionError(
        env,
        "CreateClassifierOptions returned non-zero handle on pending "
        "exception");
  }
  return handle;
}

JNIEXPORT void JNICALL
Java_com_google_mediapipe_tasks_components_processors_ClassifierOptionsJniTest_nativeResetClassifierOptions(
    JNIEnv* env, jclass, jlong handle, jstring locale, jint max_results,
    jfloat score_threshold, jobject allowlist, jobject denylist) {
  auto* options = reinterpret_cast<ScopedClassifierOptions*>(
      static_cast<uintptr_t>(handle));
  SetClassifierOptions(env, locale, max_results, score_threshold, allowlist,
                       denylist, options);
}

JNIEXPORT jlong JNICALL
Java_com_google_mediapipe_tasks_components_processors_ClassifierOptionsJniTest_nativeCreateDefaultScopedClassifierOptions(
    JNIEnv*, jclass) {
  return static_cast<jlong>(
      reinterpret_cast<uintptr_t>(new ScopedClassifierOptions()));
}

JNIEXPORT void JNICALL
Java_com_google_mediapipe_tasks_components_processors_ClassifierOptionsJniTest_nativeDestroyClassifierOptions(
    JNIEnv*, jclass, jlong handle) {
  DestroyClassifierOptions(handle);
}

JNIEXPORT jstring JNICALL
Java_com_google_mediapipe_tasks_components_processors_ClassifierOptionsJniTest_nativeGetLocale(
    JNIEnv* env, jclass, jlong handle) {
  MpClassifierOptions options = ToClassifierOptions(handle);
  return options.display_names_locale != nullptr
             ? NewJavaString(env, options.display_names_locale)
             : nullptr;
}

JNIEXPORT jint JNICALL
Java_com_google_mediapipe_tasks_components_processors_ClassifierOptionsJniTest_nativeGetMaxResults(
    JNIEnv*, jclass, jlong handle) {
  return ToClassifierOptions(handle).max_results;
}

JNIEXPORT jfloat JNICALL
Java_com_google_mediapipe_tasks_components_processors_ClassifierOptionsJniTest_nativeGetScoreThreshold(
    JNIEnv*, jclass, jlong handle) {
  return ToClassifierOptions(handle).score_threshold;
}

JNIEXPORT jobjectArray JNICALL
Java_com_google_mediapipe_tasks_components_processors_ClassifierOptionsJniTest_nativeGetAllowlist(
    JNIEnv* env, jclass, jlong handle) {
  MpClassifierOptions options = ToClassifierOptions(handle);
  if (options.category_allowlist == nullptr) {
    return nullptr;
  }
  return NewJavaStringArray(
      env, absl::MakeConstSpan(options.category_allowlist,
                               options.category_allowlist_count));
}

JNIEXPORT jobjectArray JNICALL
Java_com_google_mediapipe_tasks_components_processors_ClassifierOptionsJniTest_nativeGetDenylist(
    JNIEnv* env, jclass, jlong handle) {
  MpClassifierOptions options = ToClassifierOptions(handle);
  if (options.category_denylist == nullptr) {
    return nullptr;
  }
  return NewJavaStringArray(
      env, absl::MakeConstSpan(options.category_denylist,
                               options.category_denylist_count));
}

}  // extern "C"
