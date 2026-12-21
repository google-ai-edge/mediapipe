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

#include "mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers/jni/detection_result_jni.h"

#include <jni.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "mediapipe/java/com/google/mediapipe/framework/jni/jni_util.h"
#include "mediapipe/tasks/c/components/containers/category.h"
#include "mediapipe/tasks/c/components/containers/detection_result.h"
#include "mediapipe/tasks/c/components/containers/keypoint.h"
#include "mediapipe/tasks/c/components/containers/rect.h"

namespace mediapipe::tasks::java::jni {

namespace {

using ::mediapipe::android::NewJavaBooleanArray;
using ::mediapipe::android::NewJavaFloatArray;
using ::mediapipe::android::NewJavaIntArray;
using ::mediapipe::android::NewJavaStringArray;
using ::mediapipe::android::ThrowIfError;

const MpDetectionResult* ValidateResult(JNIEnv* env, jlong native_result) {
  if (env->ExceptionCheck()) {
    return nullptr;
  }
  const auto* result = reinterpret_cast<const MpDetectionResult*>(
      static_cast<uintptr_t>(native_result));
  if (result == nullptr) {
    ThrowIfError(env, absl::InvalidArgumentError(
                          "Native detection result handle must not be null."));
    return nullptr;
  }
  if (result->detections_count > 0 && result->detections == nullptr) {
    ThrowIfError(env, absl::InvalidArgumentError(
                          "Detections array must not be null when count > 0."));
    return nullptr;
  }
  if (result->detections_count >
      static_cast<uint32_t>(std::numeric_limits<jsize>::max())) {
    ThrowIfError(env, absl::InvalidArgumentError(
                          "Detections count exceeds maximum Java array size."));
    return nullptr;
  }
  return result;
}

template <typename T, typename Getter>
bool CollectPerCategory(JNIEnv* env, jlong native_result, Getter get,
                        std::vector<T>& values) {
  const MpDetectionResult* result = ValidateResult(env, native_result);
  if (result == nullptr) {
    return false;
  }
  uint64_t total_categories = 0;
  for (uint32_t i = 0; i < result->detections_count; ++i) {
    const MpDetection& detection = result->detections[i];
    if (detection.categories_count > 0 && detection.categories == nullptr) {
      ThrowIfError(env,
                   absl::InvalidArgumentError(
                       "Categories array must not be null when count > 0."));
      return false;
    }
    total_categories += detection.categories_count;
    if (total_categories >
        static_cast<uint64_t>(std::numeric_limits<jsize>::max())) {
      ThrowIfError(
          env, absl::InvalidArgumentError(
                   "Total categories count exceeds maximum Java array size."));
      return false;
    }
  }
  values.reserve(static_cast<size_t>(total_categories));
  for (uint32_t i = 0; i < result->detections_count; ++i) {
    const MpDetection& detection = result->detections[i];
    for (uint32_t j = 0; j < detection.categories_count; ++j) {
      values.push_back(get(detection.categories[j]));
    }
  }
  return true;
}

template <typename T, typename Getter>
bool CollectPerKeypoint(JNIEnv* env, jlong native_result, Getter get,
                        std::vector<T>& values) {
  const MpDetectionResult* result = ValidateResult(env, native_result);
  if (result == nullptr) {
    return false;
  }
  uint64_t total_keypoints = 0;
  for (uint32_t i = 0; i < result->detections_count; ++i) {
    const MpDetection& detection = result->detections[i];
    if (detection.keypoints_count > 0 && detection.keypoints == nullptr) {
      ThrowIfError(env,
                   absl::InvalidArgumentError(
                       "Keypoints array must not be null when count > 0."));
      return false;
    }
    total_keypoints += detection.keypoints_count;
    if (total_keypoints >
        static_cast<uint64_t>(std::numeric_limits<jsize>::max())) {
      ThrowIfError(
          env, absl::InvalidArgumentError(
                   "Total keypoints count exceeds maximum Java array size."));
      return false;
    }
  }
  values.reserve(static_cast<size_t>(total_keypoints));
  for (uint32_t i = 0; i < result->detections_count; ++i) {
    const MpDetection& detection = result->detections[i];
    for (uint32_t j = 0; j < detection.keypoints_count; ++j) {
      values.push_back(get(detection.keypoints[j]));
    }
  }
  return true;
}

}  // namespace

jintArray DetectionCategoriesCount(JNIEnv* env, jlong native_result) {
  const MpDetectionResult* result = ValidateResult(env, native_result);
  if (result == nullptr) {
    return nullptr;
  }
  std::vector<jint> counts;
  counts.reserve(result->detections_count);
  for (uint32_t i = 0; i < result->detections_count; ++i) {
    const uint32_t count = result->detections[i].categories_count;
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

jintArray DetectionCategoryIndex(JNIEnv* env, jlong native_result) {
  std::vector<jint> values;
  if (!CollectPerCategory(
          env, native_result, [](const MpCategory& c) { return c.index; },
          values)) {
    return nullptr;
  }
  return NewJavaIntArray(env, values);
}

jfloatArray DetectionCategoryScore(JNIEnv* env, jlong native_result) {
  std::vector<jfloat> values;
  if (!CollectPerCategory(
          env, native_result, [](const MpCategory& c) { return c.score; },
          values)) {
    return nullptr;
  }
  return NewJavaFloatArray(env, values);
}

jobjectArray DetectionCategoryName(JNIEnv* env, jlong native_result) {
  std::vector<const char*> values;
  if (!CollectPerCategory(
          env, native_result,
          [](const MpCategory& c) { return c.category_name; }, values)) {
    return nullptr;
  }
  return NewJavaStringArray(env, values);
}

jobjectArray DetectionCategoryDisplayName(JNIEnv* env, jlong native_result) {
  std::vector<const char*> values;
  if (!CollectPerCategory(
          env, native_result,
          [](const MpCategory& c) { return c.display_name; }, values)) {
    return nullptr;
  }
  return NewJavaStringArray(env, values);
}

jintArray DetectionBoundingBox(JNIEnv* env, jlong native_result) {
  const MpDetectionResult* result = ValidateResult(env, native_result);
  if (result == nullptr) {
    return nullptr;
  }
  const uint64_t total_coords =
      static_cast<uint64_t>(result->detections_count) * 4;
  if (total_coords > static_cast<uint64_t>(std::numeric_limits<jsize>::max())) {
    ThrowIfError(env, absl::InvalidArgumentError(
                          "Bounding box array exceeds maximum Java array "
                          "length."));
    return nullptr;
  }
  std::vector<jint> coordinates;
  coordinates.reserve(static_cast<size_t>(total_coords));
  for (uint32_t i = 0; i < result->detections_count; ++i) {
    const MpRect& bounding_box = result->detections[i].bounding_box;
    coordinates.push_back(bounding_box.left);
    coordinates.push_back(bounding_box.top);
    coordinates.push_back(bounding_box.right);
    coordinates.push_back(bounding_box.bottom);
  }
  return NewJavaIntArray(env, coordinates);
}

jintArray DetectionKeypointsCount(JNIEnv* env, jlong native_result) {
  const MpDetectionResult* result = ValidateResult(env, native_result);
  if (result == nullptr) {
    return nullptr;
  }
  std::vector<jint> counts;
  counts.reserve(result->detections_count);
  for (uint32_t i = 0; i < result->detections_count; ++i) {
    const uint32_t count = result->detections[i].keypoints_count;
    if (count > static_cast<uint32_t>(std::numeric_limits<jint>::max())) {
      ThrowIfError(env,
                   absl::InvalidArgumentError(
                       "Keypoints count exceeds maximum Java integer value."));
      return nullptr;
    }
    counts.push_back(static_cast<jint>(count));
  }
  return NewJavaIntArray(env, counts);
}

jfloatArray DetectionKeypointX(JNIEnv* env, jlong native_result) {
  std::vector<jfloat> values;
  if (!CollectPerKeypoint(
          env, native_result, [](const MpNormalizedKeypoint& k) { return k.x; },
          values)) {
    return nullptr;
  }
  return NewJavaFloatArray(env, values);
}

jfloatArray DetectionKeypointY(JNIEnv* env, jlong native_result) {
  std::vector<jfloat> values;
  if (!CollectPerKeypoint(
          env, native_result, [](const MpNormalizedKeypoint& k) { return k.y; },
          values)) {
    return nullptr;
  }
  return NewJavaFloatArray(env, values);
}

jobjectArray DetectionKeypointLabel(JNIEnv* env, jlong native_result) {
  std::vector<const char*> values;
  if (!CollectPerKeypoint(
          env, native_result,
          [](const MpNormalizedKeypoint& k) { return k.label; }, values)) {
    return nullptr;
  }
  return NewJavaStringArray(env, values);
}

jfloatArray DetectionKeypointScore(JNIEnv* env, jlong native_result) {
  std::vector<jfloat> values;
  if (!CollectPerKeypoint(
          env, native_result,
          [](const MpNormalizedKeypoint& k) { return k.score; }, values)) {
    return nullptr;
  }
  return NewJavaFloatArray(env, values);
}

jbooleanArray DetectionKeypointHasScore(JNIEnv* env, jlong native_result) {
  std::vector<jboolean> values;
  if (!CollectPerKeypoint(
          env, native_result,
          [](const MpNormalizedKeypoint& k) -> jboolean {
            return k.has_score ? JNI_TRUE : JNI_FALSE;
          },
          values)) {
    return nullptr;
  }
  return NewJavaBooleanArray(env, values);
}

}  // namespace mediapipe::tasks::java::jni
