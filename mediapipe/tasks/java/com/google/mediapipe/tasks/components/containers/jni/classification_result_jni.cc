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

#include "mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers/jni/classification_result_jni.h"

#include <jni.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "mediapipe/java/com/google/mediapipe/framework/jni/jni_util.h"
#include "mediapipe/tasks/c/components/containers/category.h"
#include "mediapipe/tasks/c/components/containers/classification_result.h"

namespace mediapipe::tasks::java::jni {

namespace {

using ::mediapipe::android::NewJavaFloatArray;
using ::mediapipe::android::NewJavaIntArray;
using ::mediapipe::android::NewJavaStringArray;
using ::mediapipe::android::ThrowIfError;

const MpClassificationResult* ToResultPtr(jlong native_result) {
  return reinterpret_cast<const MpClassificationResult*>(
      static_cast<uintptr_t>(native_result));
}

const MpClassificationResult* ValidateResult(JNIEnv* env, jlong native_result) {
  if (env->ExceptionCheck()) {
    return nullptr;
  }
  const MpClassificationResult* result = ToResultPtr(native_result);
  if (result == nullptr) {
    ThrowIfError(env,
                 absl::InvalidArgumentError(
                     "Native classification result handle must not be null."));
    return nullptr;
  }
  if (result->classifications_count > 0 && result->classifications == nullptr) {
    ThrowIfError(env,
                 absl::InvalidArgumentError(
                     "Classifications array must not be null when count > 0."));
    return nullptr;
  }
  if (result->classifications_count >
      static_cast<uint32_t>(std::numeric_limits<jsize>::max())) {
    ThrowIfError(env,
                 absl::InvalidArgumentError(
                     "Classifications count exceeds maximum Java array size."));
    return nullptr;
  }
  return result;
}

template <typename T, typename Getter>
bool CollectPerHead(JNIEnv* env, jlong native_result, Getter get,
                    std::vector<T>& values) {
  const MpClassificationResult* result = ValidateResult(env, native_result);
  if (result == nullptr) {
    return false;
  }
  values.reserve(result->classifications_count);
  for (uint32_t i = 0; i < result->classifications_count; ++i) {
    values.push_back(get(result->classifications[i]));
  }
  return true;
}

template <typename T, typename Getter>
bool CollectPerCategory(JNIEnv* env, jlong native_result, Getter get,
                        std::vector<T>& values) {
  const MpClassificationResult* result = ValidateResult(env, native_result);
  if (result == nullptr) {
    return false;
  }
  uint64_t total_categories = 0;
  for (uint32_t i = 0; i < result->classifications_count; ++i) {
    const MpClassifications& classifications = result->classifications[i];
    if (classifications.categories_count > 0 &&
        classifications.categories == nullptr) {
      ThrowIfError(env,
                   absl::InvalidArgumentError(
                       "Categories array must not be null when count > 0."));
      return false;
    }
    total_categories += classifications.categories_count;
    if (total_categories >
        static_cast<uint64_t>(std::numeric_limits<jsize>::max())) {
      ThrowIfError(
          env, absl::InvalidArgumentError(
                   "Total categories count exceeds maximum Java array size."));
      return false;
    }
  }
  values.reserve(static_cast<size_t>(total_categories));
  for (uint32_t i = 0; i < result->classifications_count; ++i) {
    const MpClassifications& classifications = result->classifications[i];
    for (uint32_t j = 0; j < classifications.categories_count; ++j) {
      values.push_back(get(classifications.categories[j]));
    }
  }
  return true;
}

}  // namespace

jintArray ClassificationHeadIndex(JNIEnv* env, jlong native_result) {
  std::vector<jint> values;
  if (!CollectPerHead(
          env, native_result,
          [](const MpClassifications& c) { return c.head_index; }, values)) {
    return nullptr;
  }
  return NewJavaIntArray(env, values);
}

jobjectArray ClassificationHeadName(JNIEnv* env, jlong native_result) {
  std::vector<const char*> values;
  if (!CollectPerHead(
          env, native_result,
          [](const MpClassifications& c) { return c.head_name; }, values)) {
    return nullptr;
  }
  return NewJavaStringArray(env, values);
}

jintArray ClassificationCategoriesCount(JNIEnv* env, jlong native_result) {
  const MpClassificationResult* result = ValidateResult(env, native_result);
  if (result == nullptr) {
    return nullptr;
  }
  std::vector<jint> counts;
  counts.reserve(result->classifications_count);
  for (uint32_t i = 0; i < result->classifications_count; ++i) {
    const uint32_t count = result->classifications[i].categories_count;
    if (count > static_cast<uint32_t>(std::numeric_limits<jint>::max())) {
      ThrowIfError(env,
                   absl::InvalidArgumentError(
                       "Categories count exceeds maximum Java integer value."));
      return nullptr;
    }
    counts.push_back(static_cast<jint>(count));
  }
  return NewJavaIntArray(env, counts);
}

jintArray ClassificationCategoryIndex(JNIEnv* env, jlong native_result) {
  std::vector<jint> values;
  if (!CollectPerCategory(
          env, native_result, [](const MpCategory& c) { return c.index; },
          values)) {
    return nullptr;
  }
  return NewJavaIntArray(env, values);
}

jfloatArray ClassificationCategoryScore(JNIEnv* env, jlong native_result) {
  std::vector<jfloat> values;
  if (!CollectPerCategory(
          env, native_result, [](const MpCategory& c) { return c.score; },
          values)) {
    return nullptr;
  }
  return NewJavaFloatArray(env, values);
}

jobjectArray ClassificationCategoryName(JNIEnv* env, jlong native_result) {
  std::vector<const char*> values;
  if (!CollectPerCategory(
          env, native_result,
          [](const MpCategory& c) { return c.category_name; }, values)) {
    return nullptr;
  }
  return NewJavaStringArray(env, values);
}

jobjectArray ClassificationCategoryDisplayName(JNIEnv* env,
                                               jlong native_result) {
  std::vector<const char*> values;
  if (!CollectPerCategory(
          env, native_result,
          [](const MpCategory& c) { return c.display_name; }, values)) {
    return nullptr;
  }
  return NewJavaStringArray(env, values);
}

jboolean ClassificationHasTimestampMs(jlong native_result) {
  const MpClassificationResult* result = ToResultPtr(native_result);
  return result != nullptr && result->has_timestamp_ms ? JNI_TRUE : JNI_FALSE;
}

jlong ClassificationTimestampMs(jlong native_result) {
  const MpClassificationResult* result = ToResultPtr(native_result);
  return result != nullptr ? result->timestamp_ms : 0;
}

}  // namespace mediapipe::tasks::java::jni
