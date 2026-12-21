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

#ifndef MEDIAPIPE_TASKS_JAVA_COM_GOOGLE_MEDIAPIPE_TASKS_COMPONENTS_CONTAINERS_JNI_DETECTION_RESULT_JNI_H_
#define MEDIAPIPE_TASKS_JAVA_COM_GOOGLE_MEDIAPIPE_TASKS_COMPONENTS_CONTAINERS_JNI_DETECTION_RESULT_JNI_H_

#include <jni.h>

namespace mediapipe::tasks::java::jni {

// Field readers for an `MpDetectionResult` behind `native_result` (owned by the
// caller).
// - Per-detection count getters (`DetectionCategoriesCount`,
//   `DetectionKeypointsCount`) return one element per `MpDetection`.
// - `DetectionBoundingBox` returns 4 `jint` values `[left, top, right, bottom]`
//   per `MpDetection` in order (note `MpRect` defines its fields as `left, top,
//   bottom, right`).
// - Per-category getters (`DetectionCategory*`) return one element per
//   `MpCategory`, flattened across all detections in order.
// - Per-keypoint getters (`DetectionKeypoint*`) return one element per
//   `MpNormalizedKeypoint`, flattened across all detections in order.
jintArray DetectionCategoriesCount(JNIEnv* env, jlong native_result);
jintArray DetectionCategoryIndex(JNIEnv* env, jlong native_result);
jfloatArray DetectionCategoryScore(JNIEnv* env, jlong native_result);
jobjectArray DetectionCategoryName(JNIEnv* env, jlong native_result);
jobjectArray DetectionCategoryDisplayName(JNIEnv* env, jlong native_result);
jintArray DetectionBoundingBox(JNIEnv* env, jlong native_result);
jintArray DetectionKeypointsCount(JNIEnv* env, jlong native_result);
jfloatArray DetectionKeypointX(JNIEnv* env, jlong native_result);
jfloatArray DetectionKeypointY(JNIEnv* env, jlong native_result);
jobjectArray DetectionKeypointLabel(JNIEnv* env, jlong native_result);
jfloatArray DetectionKeypointScore(JNIEnv* env, jlong native_result);
jbooleanArray DetectionKeypointHasScore(JNIEnv* env, jlong native_result);

}  // namespace mediapipe::tasks::java::jni

#endif  // MEDIAPIPE_TASKS_JAVA_COM_GOOGLE_MEDIAPIPE_TASKS_COMPONENTS_CONTAINERS_JNI_DETECTION_RESULT_JNI_H_
