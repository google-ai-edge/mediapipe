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

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "mediapipe/tasks/c/components/containers/category.h"
#include "mediapipe/tasks/c/components/containers/classification_result.h"
#include "mediapipe/tasks/c/components/containers/detection_result.h"
#include "mediapipe/tasks/c/components/containers/embedding_result.h"
#include "mediapipe/tasks/c/components/containers/keypoint.h"
#include "mediapipe/tasks/c/components/containers/landmark.h"
#include "mediapipe/tasks/c/components/containers/matrix.h"
#include "mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers/jni/category_jni.h"
#include "mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers/jni/classification_result_jni.h"
#include "mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers/jni/detection_result_jni.h"
#include "mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers/jni/embedding_result_jni.h"
#include "mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers/jni/landmark_jni.h"
#include "mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers/jni/matrix_jni.h"

namespace {

using ::mediapipe::tasks::java::jni::CategoriesCategoryName;
using ::mediapipe::tasks::java::jni::CategoriesDisplayName;
using ::mediapipe::tasks::java::jni::CategoriesIndex;
using ::mediapipe::tasks::java::jni::CategoriesScore;
using ::mediapipe::tasks::java::jni::ClassificationCategoriesCount;
using ::mediapipe::tasks::java::jni::ClassificationCategoryDisplayName;
using ::mediapipe::tasks::java::jni::ClassificationCategoryIndex;
using ::mediapipe::tasks::java::jni::ClassificationCategoryName;
using ::mediapipe::tasks::java::jni::ClassificationCategoryScore;
using ::mediapipe::tasks::java::jni::ClassificationHasTimestampMs;
using ::mediapipe::tasks::java::jni::ClassificationHeadIndex;
using ::mediapipe::tasks::java::jni::ClassificationHeadName;
using ::mediapipe::tasks::java::jni::ClassificationTimestampMs;
using ::mediapipe::tasks::java::jni::CreateJavaMatrixData;
using ::mediapipe::tasks::java::jni::DetectionBoundingBox;
using ::mediapipe::tasks::java::jni::DetectionCategoriesCount;
using ::mediapipe::tasks::java::jni::DetectionCategoryDisplayName;
using ::mediapipe::tasks::java::jni::DetectionCategoryIndex;
using ::mediapipe::tasks::java::jni::DetectionCategoryName;
using ::mediapipe::tasks::java::jni::DetectionCategoryScore;
using ::mediapipe::tasks::java::jni::DetectionKeypointHasScore;
using ::mediapipe::tasks::java::jni::DetectionKeypointLabel;
using ::mediapipe::tasks::java::jni::DetectionKeypointScore;
using ::mediapipe::tasks::java::jni::DetectionKeypointsCount;
using ::mediapipe::tasks::java::jni::DetectionKeypointX;
using ::mediapipe::tasks::java::jni::DetectionKeypointY;
using ::mediapipe::tasks::java::jni::EmbeddingFloat;
using ::mediapipe::tasks::java::jni::EmbeddingHasTimestampMs;
using ::mediapipe::tasks::java::jni::EmbeddingHeadIndex;
using ::mediapipe::tasks::java::jni::EmbeddingHeadName;
using ::mediapipe::tasks::java::jni::EmbeddingQuantized;
using ::mediapipe::tasks::java::jni::EmbeddingsCount;
using ::mediapipe::tasks::java::jni::EmbeddingTimestampMs;
using ::mediapipe::tasks::java::jni::LandmarksHasPresence;
using ::mediapipe::tasks::java::jni::LandmarksHasVisibility;
using ::mediapipe::tasks::java::jni::LandmarksPresence;
using ::mediapipe::tasks::java::jni::LandmarksVisibility;
using ::mediapipe::tasks::java::jni::LandmarksX;
using ::mediapipe::tasks::java::jni::LandmarksY;
using ::mediapipe::tasks::java::jni::LandmarksZ;
using ::mediapipe::tasks::java::jni::NormalizedLandmarksHasPresence;
using ::mediapipe::tasks::java::jni::NormalizedLandmarksHasVisibility;
using ::mediapipe::tasks::java::jni::NormalizedLandmarksPresence;
using ::mediapipe::tasks::java::jni::NormalizedLandmarksVisibility;
using ::mediapipe::tasks::java::jni::NormalizedLandmarksX;
using ::mediapipe::tasks::java::jni::NormalizedLandmarksY;
using ::mediapipe::tasks::java::jni::NormalizedLandmarksZ;

template <typename T>
jlong ToHandle(const T* ptr) {
  return static_cast<jlong>(reinterpret_cast<uintptr_t>(ptr));
}

struct SampleCategoriesHolder {
  std::string cat0 = "cat";
  std::string disp0 = "Cat \xF0\x9F\x90\xB1";
  std::string cat1 = "dog";
  MpCategory items[2] = {
      {.index = 1,
       .score = 0.75f,
       .category_name = nullptr,
       .display_name = nullptr},
      {.index = 4,
       .score = 0.25f,
       .category_name = nullptr,
       .display_name = nullptr},
  };
  MpCategories value = {};

  SampleCategoriesHolder() {
    items[0].category_name = cat0.data();
    items[0].display_name = disp0.data();
    items[1].category_name = cat1.data();
    items[1].display_name = nullptr;
    value.categories = items;
    value.categories_count = 2;
  }
};

struct SampleClassificationHolder {
  std::string head0_name = "head_zero";
  std::string c0_name = "apple";
  std::string c0_disp = "Apple";
  std::string c1_name = "banana";
  std::string c2_name = "cherry";
  MpCategory head0_cats[2] = {};
  MpCategory head2_cats[1] = {};
  MpClassifications heads[3] = {};
  MpClassificationResult value = {};

  explicit SampleClassificationHolder(bool has_timestamp, int64_t ts) {
    head0_cats[0] = {10, 0.9f, c0_name.data(), c0_disp.data()};
    head0_cats[1] = {11, 0.1f, c1_name.data(), nullptr};
    head2_cats[0] = {20, 0.8f, c2_name.data(), nullptr};

    heads[0] = {head0_cats, 2, 0, head0_name.data()};
    heads[1] = {nullptr, 0, 1, nullptr};
    heads[2] = {head2_cats, 1, 2, nullptr};

    value.classifications = heads;
    value.classifications_count = 3;
    value.has_timestamp_ms = has_timestamp;
    value.timestamp_ms = ts;
  }
};

struct SampleDetectionHolder {
  std::string cat0_name = "person";
  std::string cat0_disp = "Person";
  std::string cat1_name = "face";
  std::string kp0_label = "eye \xF0\x9F\x91\x81";
  MpCategory det0_cats[1] = {};
  MpCategory det1_cats[1] = {};
  MpNormalizedKeypoint det0_kps[2] = {};
  MpDetection dets[2] = {};
  MpDetectionResult value = {};

  SampleDetectionHolder() {
    det0_cats[0] = {1, 0.95f, cat0_name.data(), cat0_disp.data()};
    det1_cats[0] = {2, 0.6f, cat1_name.data(), nullptr};

    det0_kps[0] = {0.25f, 0.5f, kp0_label.data(), 0.9f, true};
    det0_kps[1] = {0.75f, 0.5f, nullptr, 0.0f, false};

    // Note MpRect field order is {left, top, bottom, right}.
    dets[0] = {det0_cats,
               1,
               {/*left=*/10, /*top=*/20, /*bottom=*/40, /*right=*/30},
               det0_kps,
               2};
    dets[1] = {det1_cats,
               1,
               {/*left=*/50, /*top=*/60, /*bottom=*/80, /*right=*/70},
               nullptr,
               0};

    value.detections = dets;
    value.detections_count = 2;
  }
};

struct SampleEmbeddingHolder {
  std::string head0_name = "text_\xF0\x9F\xA7\x80";  // U+1F9C0 cheese wedge
  float float_vals[3] = {0.5f, -1.25f, 2.0f};
  char quant_vals[2] = {static_cast<char>(12), static_cast<char>(-7)};
  MpEmbedding embeddings[2] = {};
  MpEmbeddingResult value = {};

  explicit SampleEmbeddingHolder(bool has_timestamp, int64_t ts) {
    embeddings[0] = {float_vals, nullptr, 3, 0, head0_name.data()};
    embeddings[1] = {nullptr, quant_vals, 2, 1, nullptr};
    value.embeddings = embeddings;
    value.embeddings_count = 2;
    value.has_timestamp_ms = has_timestamp;
    value.timestamp_ms = ts;
  }
};

struct SampleLandmarksHolder {
  MpLandmark items[2] = {
      {1.0f, 2.0f, 3.0f, true, 0.8f, false, 0.0f, nullptr},
      {-1.5f, 0.5f, 2.5f, false, 0.0f, true, 0.9f, nullptr},
  };
  MpLandmarks value = {items, 2};
};

struct SampleNormalizedLandmarksHolder {
  MpNormalizedLandmark items[2] = {
      {0.1f, 0.2f, 0.3f, true, 0.7f, true, 0.6f, nullptr},
      {0.4f, 0.5f, 0.6f, false, 0.0f, false, 0.0f, nullptr},
  };
  MpNormalizedLandmarks value = {items, 2};
};

}  // namespace

extern "C" {

// --- category_jni ---

JNIEXPORT jlong JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeCreateSampleCategories(
    JNIEnv*, jclass) {
  auto* holder = new SampleCategoriesHolder();
  return ToHandle(holder);
}

JNIEXPORT void JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeDestroySampleCategories(
    JNIEnv*, jclass, jlong holder_handle) {
  delete reinterpret_cast<SampleCategoriesHolder*>(
      static_cast<uintptr_t>(holder_handle));
}

JNIEXPORT jlong JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeGetCategoriesPtr(
    JNIEnv*, jclass, jlong holder_handle) {
  auto* holder = reinterpret_cast<SampleCategoriesHolder*>(
      static_cast<uintptr_t>(holder_handle));
  return ToHandle(&holder->value);
}

JNIEXPORT jintArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeCategoriesIndex(
    JNIEnv* env, jclass, jlong native_categories) {
  return CategoriesIndex(env, native_categories);
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeCategoriesScore(
    JNIEnv* env, jclass, jlong native_categories) {
  return CategoriesScore(env, native_categories);
}

JNIEXPORT jobjectArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeCategoriesCategoryName(
    JNIEnv* env, jclass, jlong native_categories) {
  return CategoriesCategoryName(env, native_categories);
}

JNIEXPORT jobjectArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeCategoriesDisplayName(
    JNIEnv* env, jclass, jlong native_categories) {
  return CategoriesDisplayName(env, native_categories);
}

JNIEXPORT jintArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeEmptyCategoriesIndex(
    JNIEnv* env, jclass) {
  MpCategories empty = {nullptr, 0};
  return CategoriesIndex(env, ToHandle(&empty));
}

JNIEXPORT jintArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeMalformedCategoriesIndex(
    JNIEnv* env, jclass) {
  MpCategories malformed = {nullptr, 2};
  return CategoriesIndex(env, ToHandle(&malformed));
}

// --- classification_result_jni ---

JNIEXPORT jlong JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeCreateSampleClassification(
    JNIEnv*, jclass, jboolean has_ts, jlong ts) {
  auto* holder = new SampleClassificationHolder(has_ts == JNI_TRUE, ts);
  return ToHandle(holder);
}

JNIEXPORT void JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeDestroySampleClassification(
    JNIEnv*, jclass, jlong holder_handle) {
  delete reinterpret_cast<SampleClassificationHolder*>(
      static_cast<uintptr_t>(holder_handle));
}

JNIEXPORT jlong JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeGetClassificationPtr(
    JNIEnv*, jclass, jlong holder_handle) {
  auto* holder = reinterpret_cast<SampleClassificationHolder*>(
      static_cast<uintptr_t>(holder_handle));
  return ToHandle(&holder->value);
}

JNIEXPORT jintArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeClassificationHeadIndex(
    JNIEnv* env, jclass, jlong native_result) {
  return ClassificationHeadIndex(env, native_result);
}

JNIEXPORT jobjectArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeClassificationHeadName(
    JNIEnv* env, jclass, jlong native_result) {
  return ClassificationHeadName(env, native_result);
}

JNIEXPORT jintArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeClassificationCategoriesCount(
    JNIEnv* env, jclass, jlong native_result) {
  return ClassificationCategoriesCount(env, native_result);
}

JNIEXPORT jintArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeClassificationCategoryIndex(
    JNIEnv* env, jclass, jlong native_result) {
  return ClassificationCategoryIndex(env, native_result);
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeClassificationCategoryScore(
    JNIEnv* env, jclass, jlong native_result) {
  return ClassificationCategoryScore(env, native_result);
}

JNIEXPORT jobjectArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeClassificationCategoryName(
    JNIEnv* env, jclass, jlong native_result) {
  return ClassificationCategoryName(env, native_result);
}

JNIEXPORT jobjectArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeClassificationCategoryDisplayName(
    JNIEnv* env, jclass, jlong native_result) {
  return ClassificationCategoryDisplayName(env, native_result);
}

JNIEXPORT jboolean JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeClassificationHasTimestampMs(
    JNIEnv*, jclass, jlong native_result) {
  return ClassificationHasTimestampMs(native_result);
}

JNIEXPORT jlong JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeClassificationTimestampMs(
    JNIEnv*, jclass, jlong native_result) {
  return ClassificationTimestampMs(native_result);
}

JNIEXPORT jintArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeMalformedClassificationNullHeads(
    JNIEnv* env, jclass) {
  MpClassificationResult malformed = {nullptr, 1, 0, false};
  return ClassificationHeadIndex(env, ToHandle(&malformed));
}

JNIEXPORT jintArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeMalformedClassificationNullCategories(
    JNIEnv* env, jclass) {
  MpClassifications head = {nullptr, 3, 0, nullptr};
  MpClassificationResult malformed = {&head, 1, 0, false};
  return ClassificationCategoryIndex(env, ToHandle(&malformed));
}

JNIEXPORT jintArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeOverflowClassificationCategories(
    JNIEnv* env, jclass) {
  MpCategory dummy = {};
  MpClassifications heads[2] = {
      {&dummy, 0x40000000u, 0, nullptr},
      {&dummy, 0x40000000u, 1, nullptr},
  };
  MpClassificationResult overflow = {heads, 2, 0, false};
  return ClassificationCategoryIndex(env, ToHandle(&overflow));
}

// --- detection_result_jni ---

JNIEXPORT jlong JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeCreateSampleDetection(
    JNIEnv*, jclass) {
  return ToHandle(new SampleDetectionHolder());
}

JNIEXPORT void JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeDestroySampleDetection(
    JNIEnv*, jclass, jlong holder_handle) {
  delete reinterpret_cast<SampleDetectionHolder*>(
      static_cast<uintptr_t>(holder_handle));
}

JNIEXPORT jlong JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeGetDetectionPtr(
    JNIEnv*, jclass, jlong holder_handle) {
  auto* holder = reinterpret_cast<SampleDetectionHolder*>(
      static_cast<uintptr_t>(holder_handle));
  return ToHandle(&holder->value);
}

JNIEXPORT jintArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeDetectionCategoriesCount(
    JNIEnv* env, jclass, jlong native_result) {
  return DetectionCategoriesCount(env, native_result);
}

JNIEXPORT jintArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeDetectionCategoryIndex(
    JNIEnv* env, jclass, jlong native_result) {
  return DetectionCategoryIndex(env, native_result);
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeDetectionCategoryScore(
    JNIEnv* env, jclass, jlong native_result) {
  return DetectionCategoryScore(env, native_result);
}

JNIEXPORT jobjectArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeDetectionCategoryName(
    JNIEnv* env, jclass, jlong native_result) {
  return DetectionCategoryName(env, native_result);
}

JNIEXPORT jobjectArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeDetectionCategoryDisplayName(
    JNIEnv* env, jclass, jlong native_result) {
  return DetectionCategoryDisplayName(env, native_result);
}

JNIEXPORT jintArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeDetectionBoundingBox(
    JNIEnv* env, jclass, jlong native_result) {
  return DetectionBoundingBox(env, native_result);
}

JNIEXPORT jintArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeDetectionKeypointsCount(
    JNIEnv* env, jclass, jlong native_result) {
  return DetectionKeypointsCount(env, native_result);
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeDetectionKeypointX(
    JNIEnv* env, jclass, jlong native_result) {
  return DetectionKeypointX(env, native_result);
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeDetectionKeypointY(
    JNIEnv* env, jclass, jlong native_result) {
  return DetectionKeypointY(env, native_result);
}

JNIEXPORT jobjectArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeDetectionKeypointLabel(
    JNIEnv* env, jclass, jlong native_result) {
  return DetectionKeypointLabel(env, native_result);
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeDetectionKeypointScore(
    JNIEnv* env, jclass, jlong native_result) {
  return DetectionKeypointScore(env, native_result);
}

JNIEXPORT jbooleanArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeDetectionKeypointHasScore(
    JNIEnv* env, jclass, jlong native_result) {
  return DetectionKeypointHasScore(env, native_result);
}

JNIEXPORT jintArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeMalformedDetectionNullArray(
    JNIEnv* env, jclass) {
  MpDetectionResult malformed = {nullptr, 1};
  return DetectionBoundingBox(env, ToHandle(&malformed));
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeMalformedDetectionNullKeypointsRead(
    JNIEnv* env, jclass) {
  MpDetection det = {nullptr, 0, {0, 0, 0, 0}, nullptr, 2};
  MpDetectionResult malformed = {&det, 1};
  return DetectionKeypointX(env, ToHandle(&malformed));
}

JNIEXPORT jintArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeOverflowDetectionBoundingBox(
    JNIEnv* env, jclass) {
  MpDetection dummy = {};
  MpDetectionResult overflow = {&dummy, 0x40000000u};
  return DetectionBoundingBox(env, ToHandle(&overflow));
}

JNIEXPORT jintArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeOverflowDetectionCategories(
    JNIEnv* env, jclass) {
  MpCategory dummy_cat = {};
  MpDetection dets[2] = {
      {&dummy_cat, 0x40000000u, {0, 0, 0, 0}, nullptr, 0},
      {&dummy_cat, 0x40000000u, {0, 0, 0, 0}, nullptr, 0},
  };
  MpDetectionResult overflow = {dets, 2};
  return DetectionCategoryIndex(env, ToHandle(&overflow));
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeOverflowDetectionKeypoints(
    JNIEnv* env, jclass) {
  MpNormalizedKeypoint dummy_kp = {};
  MpDetection dets[2] = {
      {nullptr, 0, {0, 0, 0, 0}, &dummy_kp, 0x40000000u},
      {nullptr, 0, {0, 0, 0, 0}, &dummy_kp, 0x40000000u},
  };
  MpDetectionResult overflow = {dets, 2};
  return DetectionKeypointX(env, ToHandle(&overflow));
}

// --- embedding_result_jni ---

JNIEXPORT jlong JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeCreateSampleEmbedding(
    JNIEnv*, jclass, jboolean has_ts, jlong ts) {
  return ToHandle(new SampleEmbeddingHolder(has_ts == JNI_TRUE, ts));
}

JNIEXPORT void JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeDestroySampleEmbedding(
    JNIEnv*, jclass, jlong holder_handle) {
  delete reinterpret_cast<SampleEmbeddingHolder*>(
      static_cast<uintptr_t>(holder_handle));
}

JNIEXPORT jlong JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeGetEmbeddingPtr(
    JNIEnv*, jclass, jlong holder_handle) {
  auto* holder = reinterpret_cast<SampleEmbeddingHolder*>(
      static_cast<uintptr_t>(holder_handle));
  return ToHandle(&holder->value);
}

JNIEXPORT jint JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeEmbeddingsCount(
    JNIEnv* env, jclass, jlong native_result) {
  return EmbeddingsCount(env, native_result);
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeEmbeddingFloat(
    JNIEnv* env, jclass, jlong native_result, jint index) {
  return EmbeddingFloat(env, native_result, index);
}

JNIEXPORT jbyteArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeEmbeddingQuantized(
    JNIEnv* env, jclass, jlong native_result, jint index) {
  return EmbeddingQuantized(env, native_result, index);
}

JNIEXPORT jint JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeEmbeddingHeadIndex(
    JNIEnv*, jclass, jlong native_result, jint index) {
  return EmbeddingHeadIndex(native_result, index);
}

JNIEXPORT jstring JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeEmbeddingHeadName(
    JNIEnv* env, jclass, jlong native_result, jint index) {
  return EmbeddingHeadName(env, native_result, index);
}

JNIEXPORT jboolean JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeEmbeddingHasTimestampMs(
    JNIEnv*, jclass, jlong native_result) {
  return EmbeddingHasTimestampMs(native_result);
}

JNIEXPORT jlong JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeEmbeddingTimestampMs(
    JNIEnv*, jclass, jlong native_result) {
  return EmbeddingTimestampMs(native_result);
}

JNIEXPORT jint JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeMalformedEmbeddingCount(
    JNIEnv* env, jclass) {
  MpEmbeddingResult malformed = {nullptr, 2, 0, false};
  return EmbeddingsCount(env, ToHandle(&malformed));
}

JNIEXPORT jint JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeOverflowEmbeddingCount(
    JNIEnv* env, jclass) {
  MpEmbedding dummy = {};
  MpEmbeddingResult overflow = {&dummy, 0x80000000u, 0, false};
  return EmbeddingsCount(env, ToHandle(&overflow));
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeMalformedEmbeddingFloat(
    JNIEnv* env, jclass) {
  MpEmbeddingResult malformed = {nullptr, 2, 0, false};
  return EmbeddingFloat(env, ToHandle(&malformed), 0);
}

// --- landmark_jni ---

JNIEXPORT jlong JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeCreateSampleLandmarks(
    JNIEnv*, jclass) {
  return ToHandle(new SampleLandmarksHolder());
}

JNIEXPORT void JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeDestroySampleLandmarks(
    JNIEnv*, jclass, jlong holder_handle) {
  delete reinterpret_cast<SampleLandmarksHolder*>(
      static_cast<uintptr_t>(holder_handle));
}

JNIEXPORT jlong JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeGetLandmarksPtr(
    JNIEnv*, jclass, jlong holder_handle) {
  auto* holder = reinterpret_cast<SampleLandmarksHolder*>(
      static_cast<uintptr_t>(holder_handle));
  return ToHandle(&holder->value);
}

JNIEXPORT jlong JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeCreateSampleNormalizedLandmarks(
    JNIEnv*, jclass) {
  return ToHandle(new SampleNormalizedLandmarksHolder());
}

JNIEXPORT void JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeDestroySampleNormalizedLandmarks(
    JNIEnv*, jclass, jlong holder_handle) {
  delete reinterpret_cast<SampleNormalizedLandmarksHolder*>(
      static_cast<uintptr_t>(holder_handle));
}

JNIEXPORT jlong JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeGetNormalizedLandmarksPtr(
    JNIEnv*, jclass, jlong holder_handle) {
  auto* holder = reinterpret_cast<SampleNormalizedLandmarksHolder*>(
      static_cast<uintptr_t>(holder_handle));
  return ToHandle(&holder->value);
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeLandmarksX(
    JNIEnv* env, jclass, jlong h) {
  return LandmarksX(env, h);
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeLandmarksY(
    JNIEnv* env, jclass, jlong h) {
  return LandmarksY(env, h);
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeLandmarksZ(
    JNIEnv* env, jclass, jlong h) {
  return LandmarksZ(env, h);
}

JNIEXPORT jbooleanArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeLandmarksHasVisibility(
    JNIEnv* env, jclass, jlong h) {
  return LandmarksHasVisibility(env, h);
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeLandmarksVisibility(
    JNIEnv* env, jclass, jlong h) {
  return LandmarksVisibility(env, h);
}

JNIEXPORT jbooleanArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeLandmarksHasPresence(
    JNIEnv* env, jclass, jlong h) {
  return LandmarksHasPresence(env, h);
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeLandmarksPresence(
    JNIEnv* env, jclass, jlong h) {
  return LandmarksPresence(env, h);
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeNormalizedLandmarksX(
    JNIEnv* env, jclass, jlong h) {
  return NormalizedLandmarksX(env, h);
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeNormalizedLandmarksY(
    JNIEnv* env, jclass, jlong h) {
  return NormalizedLandmarksY(env, h);
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeNormalizedLandmarksZ(
    JNIEnv* env, jclass, jlong h) {
  return NormalizedLandmarksZ(env, h);
}

JNIEXPORT jbooleanArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeNormalizedLandmarksHasVisibility(
    JNIEnv* env, jclass, jlong h) {
  return NormalizedLandmarksHasVisibility(env, h);
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeNormalizedLandmarksVisibility(
    JNIEnv* env, jclass, jlong h) {
  return NormalizedLandmarksVisibility(env, h);
}

JNIEXPORT jbooleanArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeNormalizedLandmarksHasPresence(
    JNIEnv* env, jclass, jlong h) {
  return NormalizedLandmarksHasPresence(env, h);
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeNormalizedLandmarksPresence(
    JNIEnv* env, jclass, jlong h) {
  return NormalizedLandmarksPresence(env, h);
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeMalformedLandmarksX(
    JNIEnv* env, jclass) {
  MpLandmarks malformed = {nullptr, 1};
  return LandmarksX(env, ToHandle(&malformed));
}

// --- matrix_jni ---

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeCreateMatrixData(
    JNIEnv* env, jclass, jint rows, jint cols, jfloatArray values) {
  std::vector<float> buf;
  float* data_ptr = nullptr;
  if (values != nullptr) {
    jsize len = env->GetArrayLength(values);
    buf.resize(static_cast<size_t>(len));
    if (len > 0) {
      env->GetFloatArrayRegion(values, 0, len, buf.data());
      data_ptr = buf.data();
    }
  }
  MpMatrix matrix = {static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                     data_ptr};
  return CreateJavaMatrixData(env, matrix);
}

JNIEXPORT jfloatArray JNICALL
Java_com_google_mediapipe_tasks_components_containers_ContainerJniTest_nativeCreateOverflowMatrixData(
    JNIEnv* env, jclass, jint rows, jint cols) {
  float dummy = 0.0f;
  MpMatrix matrix = {static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
                     &dummy};
  return CreateJavaMatrixData(env, matrix);
}

}  // extern "C"
