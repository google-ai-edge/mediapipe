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

#ifndef MEDIAPIPE_TASKS_JAVA_COM_GOOGLE_MEDIAPIPE_TASKS_COMPONENTS_PROCESSORS_JNI_CLASSIFIER_OPTIONS_JNI_H_
#define MEDIAPIPE_TASKS_JAVA_COM_GOOGLE_MEDIAPIPE_TASKS_COMPONENTS_PROCESSORS_JNI_CLASSIFIER_OPTIONS_JNI_H_

#include <jni.h>

#include <cstdint>
#include <string>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "mediapipe/tasks/c/components/processors/classifier_options.h"

namespace mediapipe::tasks::java::jni {

// Returns a default `MpClassifierOptions` with `max_results = -1` (return all
// results), matching the C API default.
inline MpClassifierOptions DefaultClassifierOptions() {
  MpClassifierOptions options = {};
  options.max_results = -1;
  return options;
}

// Non-copyable/non-movable because `options` holds raw pointers into the
// sibling string and pointer-vector members.
struct ScopedClassifierOptions {
  ScopedClassifierOptions() = default;
  ScopedClassifierOptions(const ScopedClassifierOptions&) = delete;
  ScopedClassifierOptions& operator=(const ScopedClassifierOptions&) = delete;

  MpClassifierOptions options = DefaultClassifierOptions();
  std::string display_names_locale_str;
  std::vector<std::string> allowlist_strings;
  std::vector<const char*> allowlist_ptrs;
  std::vector<std::string> denylist_strings;
  std::vector<const char*> denylist_ptrs;
};

// Resets and populates `out` from JNI arguments corresponding to the fields of
// `MpClassifierOptions`. `display_names_locale`, `category_allowlist`, and
// `category_denylist` may be null. `out` owns the converted strings and must
// outlive every use of `out->options`. Returns early without throwing a new
// exception if `out` is null or a JNI exception is already pending.
void SetClassifierOptions(
    JNIEnv* env,
    jstring /*absl_nullable - not yet supported*/ display_names_locale,
    jint max_results, jfloat score_threshold,
    jobject /*absl_nullable - not yet supported*/ category_allowlist,
    jobject /*absl_nullable - not yet supported*/ category_denylist,
    ScopedClassifierOptions* /*absl_nullable - not yet supported*/ out);

// Allocates and populates a heap-allocated `ScopedClassifierOptions`. Returns 0
// without leaking if a JNI exception is thrown or already pending. Non-zero
// handles must be freed with `DestroyClassifierOptions()`.
jlong CreateClassifierOptions(
    JNIEnv* env,
    jstring /*absl_nullable - not yet supported*/ display_names_locale,
    jint max_results, jfloat score_threshold,
    jobject /*absl_nullable - not yet supported*/ category_allowlist,
    jobject /*absl_nullable - not yet supported*/ category_denylist);

// Frees a `ScopedClassifierOptions` handle created by
// `CreateClassifierOptions()`. Safe to call with 0.
void DestroyClassifierOptions(jlong native_classifier_options);

// Returns the `MpClassifierOptions` owned by a native `ScopedClassifierOptions`
// handle created with `CreateClassifierOptions()`. If
// `native_classifier_options` is 0, returns a default `MpClassifierOptions`
// with `max_results = -1`.
inline MpClassifierOptions ToClassifierOptions(
    jlong native_classifier_options) {
  if (native_classifier_options == 0) {
    return DefaultClassifierOptions();
  }
  return reinterpret_cast<const ScopedClassifierOptions*>(
             static_cast<uintptr_t>(native_classifier_options))
      ->options;
}

}  // namespace mediapipe::tasks::java::jni

#endif  // MEDIAPIPE_TASKS_JAVA_COM_GOOGLE_MEDIAPIPE_TASKS_COMPONENTS_PROCESSORS_JNI_CLASSIFIER_OPTIONS_JNI_H_
