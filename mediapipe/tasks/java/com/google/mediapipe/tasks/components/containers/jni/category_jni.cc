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

#include "mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers/jni/category_jni.h"

#include <jni.h>

#include <cstdint>
#include <limits>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "mediapipe/java/com/google/mediapipe/framework/jni/jni_util.h"
#include "mediapipe/tasks/c/components/containers/category.h"

namespace mediapipe::tasks::java::jni {

namespace {

using ::mediapipe::android::NewJavaFloatArray;
using ::mediapipe::android::NewJavaIntArray;
using ::mediapipe::android::NewJavaStringArray;
using ::mediapipe::android::ThrowIfError;

const MpCategories* ValidateCategories(JNIEnv* env, jlong native_categories) {
  if (env->ExceptionCheck()) {
    return nullptr;
  }
  const auto* categories = reinterpret_cast<const MpCategories*>(
      static_cast<uintptr_t>(native_categories));
  if (categories == nullptr) {
    ThrowIfError(env, absl::InvalidArgumentError(
                          "Native categories handle must not be null."));
    return nullptr;
  }
  if (categories->categories_count > 0 && categories->categories == nullptr) {
    ThrowIfError(env, absl::InvalidArgumentError(
                          "Categories array must not be null when count > 0."));
    return nullptr;
  }
  if (categories->categories_count >
      static_cast<uint32_t>(std::numeric_limits<jsize>::max())) {
    ThrowIfError(env, absl::InvalidArgumentError(
                          "Categories count exceeds maximum Java array size."));
    return nullptr;
  }
  return categories;
}

}  // namespace

jintArray CategoriesIndex(JNIEnv* env, jlong native_categories) {
  const MpCategories* categories = ValidateCategories(env, native_categories);
  if (categories == nullptr) {
    return nullptr;
  }
  std::vector<jint> indices;
  indices.reserve(categories->categories_count);
  for (uint32_t i = 0; i < categories->categories_count; ++i) {
    indices.push_back(categories->categories[i].index);
  }
  return NewJavaIntArray(env, indices);
}

jfloatArray CategoriesScore(JNIEnv* env, jlong native_categories) {
  const MpCategories* categories = ValidateCategories(env, native_categories);
  if (categories == nullptr) {
    return nullptr;
  }
  std::vector<jfloat> scores;
  scores.reserve(categories->categories_count);
  for (uint32_t i = 0; i < categories->categories_count; ++i) {
    scores.push_back(categories->categories[i].score);
  }
  return NewJavaFloatArray(env, scores);
}

jobjectArray CategoriesCategoryName(JNIEnv* env, jlong native_categories) {
  const MpCategories* categories = ValidateCategories(env, native_categories);
  if (categories == nullptr) {
    return nullptr;
  }
  std::vector<const char*> names;
  names.reserve(categories->categories_count);
  for (uint32_t i = 0; i < categories->categories_count; ++i) {
    names.push_back(categories->categories[i].category_name);
  }
  return NewJavaStringArray(env, names);
}

jobjectArray CategoriesDisplayName(JNIEnv* env, jlong native_categories) {
  const MpCategories* categories = ValidateCategories(env, native_categories);
  if (categories == nullptr) {
    return nullptr;
  }
  std::vector<const char*> names;
  names.reserve(categories->categories_count);
  for (uint32_t i = 0; i < categories->categories_count; ++i) {
    names.push_back(categories->categories[i].display_name);
  }
  return NewJavaStringArray(env, names);
}

}  // namespace mediapipe::tasks::java::jni
