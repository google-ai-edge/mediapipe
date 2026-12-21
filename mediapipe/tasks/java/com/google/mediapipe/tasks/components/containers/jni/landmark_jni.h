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

#ifndef MEDIAPIPE_TASKS_JAVA_COM_GOOGLE_MEDIAPIPE_TASKS_COMPONENTS_CONTAINERS_JNI_LANDMARK_JNI_H_
#define MEDIAPIPE_TASKS_JAVA_COM_GOOGLE_MEDIAPIPE_TASKS_COMPONENTS_CONTAINERS_JNI_LANDMARK_JNI_H_

#include <jni.h>

namespace mediapipe::tasks::java::jni {

// Field readers for `MpLandmarks` and `MpNormalizedLandmarks` behind
// `native_landmarks` (owned by the caller).
jfloatArray LandmarksX(JNIEnv* env, jlong native_landmarks);
jfloatArray LandmarksY(JNIEnv* env, jlong native_landmarks);
jfloatArray LandmarksZ(JNIEnv* env, jlong native_landmarks);
jbooleanArray LandmarksHasVisibility(JNIEnv* env, jlong native_landmarks);
jfloatArray LandmarksVisibility(JNIEnv* env, jlong native_landmarks);
jbooleanArray LandmarksHasPresence(JNIEnv* env, jlong native_landmarks);
jfloatArray LandmarksPresence(JNIEnv* env, jlong native_landmarks);

jfloatArray NormalizedLandmarksX(JNIEnv* env, jlong native_landmarks);
jfloatArray NormalizedLandmarksY(JNIEnv* env, jlong native_landmarks);
jfloatArray NormalizedLandmarksZ(JNIEnv* env, jlong native_landmarks);
jbooleanArray NormalizedLandmarksHasVisibility(JNIEnv* env,
                                               jlong native_landmarks);
jfloatArray NormalizedLandmarksVisibility(JNIEnv* env, jlong native_landmarks);
jbooleanArray NormalizedLandmarksHasPresence(JNIEnv* env,
                                             jlong native_landmarks);
jfloatArray NormalizedLandmarksPresence(JNIEnv* env, jlong native_landmarks);

}  // namespace mediapipe::tasks::java::jni

#endif  // MEDIAPIPE_TASKS_JAVA_COM_GOOGLE_MEDIAPIPE_TASKS_COMPONENTS_CONTAINERS_JNI_LANDMARK_JNI_H_
