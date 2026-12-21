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

#include "mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers/jni/landmark_jni.h"

#include <jni.h>

#include <cstdint>
#include <limits>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "mediapipe/java/com/google/mediapipe/framework/jni/jni_util.h"
#include "mediapipe/tasks/c/components/containers/landmark.h"

namespace mediapipe::tasks::java::jni {

namespace {

using ::mediapipe::android::NewJavaBooleanArray;
using ::mediapipe::android::NewJavaFloatArray;
using ::mediapipe::android::ThrowIfError;

template <typename Landmarks>
const Landmarks* ValidateLandmarks(JNIEnv* env, jlong native_landmarks) {
  if (env->ExceptionCheck()) {
    return nullptr;
  }
  const auto* landmarks = reinterpret_cast<const Landmarks*>(
      static_cast<uintptr_t>(native_landmarks));
  if (landmarks == nullptr) {
    ThrowIfError(env, absl::InvalidArgumentError(
                          "Native landmarks handle must not be null."));
    return nullptr;
  }
  if (landmarks->landmarks_count > 0 && landmarks->landmarks == nullptr) {
    ThrowIfError(env, absl::InvalidArgumentError(
                          "Landmarks array must not be null when count > 0."));
    return nullptr;
  }
  if (landmarks->landmarks_count >
      static_cast<uint32_t>(std::numeric_limits<jsize>::max())) {
    ThrowIfError(env, absl::InvalidArgumentError(
                          "Landmarks count exceeds maximum Java array size."));
    return nullptr;
  }
  return landmarks;
}

template <typename Landmarks, typename Landmark>
jfloatArray FloatPerLandmark(JNIEnv* env, jlong native_landmarks,
                             float Landmark::* field) {
  const Landmarks* landmarks =
      ValidateLandmarks<Landmarks>(env, native_landmarks);
  if (landmarks == nullptr) {
    return nullptr;
  }
  std::vector<jfloat> values;
  values.reserve(landmarks->landmarks_count);
  for (uint32_t i = 0; i < landmarks->landmarks_count; ++i) {
    values.push_back(landmarks->landmarks[i].*field);
  }
  return NewJavaFloatArray(env, values);
}

template <typename Landmarks, typename Landmark>
jbooleanArray BooleanPerLandmark(JNIEnv* env, jlong native_landmarks,
                                 bool Landmark::* field) {
  const Landmarks* landmarks =
      ValidateLandmarks<Landmarks>(env, native_landmarks);
  if (landmarks == nullptr) {
    return nullptr;
  }
  std::vector<jboolean> values;
  values.reserve(landmarks->landmarks_count);
  for (uint32_t i = 0; i < landmarks->landmarks_count; ++i) {
    values.push_back(landmarks->landmarks[i].*field ? JNI_TRUE : JNI_FALSE);
  }
  return NewJavaBooleanArray(env, values);
}

}  // namespace

jfloatArray LandmarksX(JNIEnv* env, jlong native_landmarks) {
  return FloatPerLandmark<MpLandmarks>(env, native_landmarks, &MpLandmark::x);
}

jfloatArray LandmarksY(JNIEnv* env, jlong native_landmarks) {
  return FloatPerLandmark<MpLandmarks>(env, native_landmarks, &MpLandmark::y);
}

jfloatArray LandmarksZ(JNIEnv* env, jlong native_landmarks) {
  return FloatPerLandmark<MpLandmarks>(env, native_landmarks, &MpLandmark::z);
}

jbooleanArray LandmarksHasVisibility(JNIEnv* env, jlong native_landmarks) {
  return BooleanPerLandmark<MpLandmarks>(env, native_landmarks,
                                         &MpLandmark::has_visibility);
}

jfloatArray LandmarksVisibility(JNIEnv* env, jlong native_landmarks) {
  return FloatPerLandmark<MpLandmarks>(env, native_landmarks,
                                       &MpLandmark::visibility);
}

jbooleanArray LandmarksHasPresence(JNIEnv* env, jlong native_landmarks) {
  return BooleanPerLandmark<MpLandmarks>(env, native_landmarks,
                                         &MpLandmark::has_presence);
}

jfloatArray LandmarksPresence(JNIEnv* env, jlong native_landmarks) {
  return FloatPerLandmark<MpLandmarks>(env, native_landmarks,
                                       &MpLandmark::presence);
}

jfloatArray NormalizedLandmarksX(JNIEnv* env, jlong native_landmarks) {
  return FloatPerLandmark<MpNormalizedLandmarks>(env, native_landmarks,
                                                 &MpNormalizedLandmark::x);
}

jfloatArray NormalizedLandmarksY(JNIEnv* env, jlong native_landmarks) {
  return FloatPerLandmark<MpNormalizedLandmarks>(env, native_landmarks,
                                                 &MpNormalizedLandmark::y);
}

jfloatArray NormalizedLandmarksZ(JNIEnv* env, jlong native_landmarks) {
  return FloatPerLandmark<MpNormalizedLandmarks>(env, native_landmarks,
                                                 &MpNormalizedLandmark::z);
}

jbooleanArray NormalizedLandmarksHasVisibility(JNIEnv* env,
                                               jlong native_landmarks) {
  return BooleanPerLandmark<MpNormalizedLandmarks>(
      env, native_landmarks, &MpNormalizedLandmark::has_visibility);
}

jfloatArray NormalizedLandmarksVisibility(JNIEnv* env, jlong native_landmarks) {
  return FloatPerLandmark<MpNormalizedLandmarks>(
      env, native_landmarks, &MpNormalizedLandmark::visibility);
}

jbooleanArray NormalizedLandmarksHasPresence(JNIEnv* env,
                                             jlong native_landmarks) {
  return BooleanPerLandmark<MpNormalizedLandmarks>(
      env, native_landmarks, &MpNormalizedLandmark::has_presence);
}

jfloatArray NormalizedLandmarksPresence(JNIEnv* env, jlong native_landmarks) {
  return FloatPerLandmark<MpNormalizedLandmarks>(
      env, native_landmarks, &MpNormalizedLandmark::presence);
}

}  // namespace mediapipe::tasks::java::jni
