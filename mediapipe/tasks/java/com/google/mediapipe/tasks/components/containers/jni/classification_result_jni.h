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

#ifndef MEDIAPIPE_TASKS_JAVA_COM_GOOGLE_MEDIAPIPE_TASKS_COMPONENTS_CONTAINERS_JNI_CLASSIFICATION_RESULT_JNI_H_
#define MEDIAPIPE_TASKS_JAVA_COM_GOOGLE_MEDIAPIPE_TASKS_COMPONENTS_CONTAINERS_JNI_CLASSIFICATION_RESULT_JNI_H_

#include <jni.h>

namespace mediapipe::tasks::java::jni {

// Field readers for an `MpClassificationResult` behind `native_result` (owned
// by the caller). Per-head getters return one element per `MpClassifications`;
// per-category getters return one element per `MpCategory` across all heads in
// order.
jintArray ClassificationHeadIndex(JNIEnv* env, jlong native_result);
jobjectArray ClassificationHeadName(JNIEnv* env, jlong native_result);
jintArray ClassificationCategoriesCount(JNIEnv* env, jlong native_result);
jintArray ClassificationCategoryIndex(JNIEnv* env, jlong native_result);
jfloatArray ClassificationCategoryScore(JNIEnv* env, jlong native_result);
jobjectArray ClassificationCategoryName(JNIEnv* env, jlong native_result);
jobjectArray ClassificationCategoryDisplayName(JNIEnv* env,
                                               jlong native_result);
jboolean ClassificationHasTimestampMs(jlong native_result);
jlong ClassificationTimestampMs(jlong native_result);

}  // namespace mediapipe::tasks::java::jni

#endif  // MEDIAPIPE_TASKS_JAVA_COM_GOOGLE_MEDIAPIPE_TASKS_COMPONENTS_CONTAINERS_JNI_CLASSIFICATION_RESULT_JNI_H_
