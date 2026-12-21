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

#include "mediapipe/tasks/java/com/google/mediapipe/tasks/components/processors/jni/classifier_options_jni.h"

#include <jni.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "absl/base/nullability.h"  // from @com_google_absl
#include "mediapipe/java/com/google/mediapipe/framework/jni/jni_util.h"
#include "mediapipe/tasks/c/components/processors/classifier_options.h"

namespace mediapipe::tasks::java::jni {

using ::mediapipe::android::JavaListToStdStringVector;
using ::mediapipe::android::JStringToStdString;

void SetClassifierOptions(
    JNIEnv* env,
    jstring /*absl_nullable - not yet supported*/ display_names_locale,
    jint max_results, jfloat score_threshold,
    jobject /*absl_nullable - not yet supported*/ category_allowlist,
    jobject /*absl_nullable - not yet supported*/ category_denylist,
    ScopedClassifierOptions* /*absl_nullable - not yet supported*/ out) {
  if (out == nullptr || env->ExceptionCheck()) {
    return;
  }

  out->options = DefaultClassifierOptions();
  out->display_names_locale_str.clear();
  out->allowlist_strings.clear();
  out->allowlist_ptrs.clear();
  out->denylist_strings.clear();
  out->denylist_ptrs.clear();

  if (display_names_locale != nullptr) {
    out->display_names_locale_str =
        JStringToStdString(env, display_names_locale);
    if (env->ExceptionCheck()) {
      return;
    }
  }

  out->allowlist_strings = JavaListToStdStringVector(env, category_allowlist);
  if (env->ExceptionCheck()) {
    return;
  }

  out->denylist_strings = JavaListToStdStringVector(env, category_denylist);
  if (env->ExceptionCheck()) {
    return;
  }

  if (display_names_locale != nullptr) {
    out->options.display_names_locale = out->display_names_locale_str.c_str();
  }
  out->options.max_results = max_results;
  out->options.score_threshold = score_threshold;

  out->allowlist_ptrs.reserve(out->allowlist_strings.size());
  for (const std::string& name : out->allowlist_strings) {
    out->allowlist_ptrs.push_back(name.c_str());
  }
  out->options.category_allowlist =
      out->allowlist_ptrs.empty() ? nullptr : out->allowlist_ptrs.data();
  out->options.category_allowlist_count =
      static_cast<uint32_t>(out->allowlist_ptrs.size());

  out->denylist_ptrs.reserve(out->denylist_strings.size());
  for (const std::string& name : out->denylist_strings) {
    out->denylist_ptrs.push_back(name.c_str());
  }
  out->options.category_denylist =
      out->denylist_ptrs.empty() ? nullptr : out->denylist_ptrs.data();
  out->options.category_denylist_count =
      static_cast<uint32_t>(out->denylist_ptrs.size());
}

jlong CreateClassifierOptions(
    JNIEnv* env,
    jstring /*absl_nullable - not yet supported*/ display_names_locale,
    jint max_results, jfloat score_threshold,
    jobject /*absl_nullable - not yet supported*/ category_allowlist,
    jobject /*absl_nullable - not yet supported*/ category_denylist) {
  if (env->ExceptionCheck()) {
    return 0;
  }
  auto options = std::make_unique<ScopedClassifierOptions>();
  SetClassifierOptions(env, display_names_locale, max_results, score_threshold,
                       category_allowlist, category_denylist, options.get());
  if (env->ExceptionCheck()) {
    return 0;
  }
  return static_cast<jlong>(reinterpret_cast<uintptr_t>(options.release()));
}

void DestroyClassifierOptions(jlong native_classifier_options) {
  delete reinterpret_cast<ScopedClassifierOptions*>(
      static_cast<uintptr_t>(native_classifier_options));
}

}  // namespace mediapipe::tasks::java::jni
