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

#include "mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers/jni/embedding_result_jni.h"

#include <jni.h>

#include <cstdint>
#include <limits>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/types/span.h"     // from @com_google_absl
#include "mediapipe/java/com/google/mediapipe/framework/jni/jni_util.h"
#include "mediapipe/tasks/c/components/containers/embedding_result.h"

namespace mediapipe::tasks::java::jni {

namespace {

using ::mediapipe::android::NewJavaByteArray;
using ::mediapipe::android::NewJavaFloatArray;
using ::mediapipe::android::NewJavaString;
using ::mediapipe::android::ThrowIfError;

const MpEmbeddingResult* ToResultPtr(jlong native_result) {
  return reinterpret_cast<const MpEmbeddingResult*>(
      static_cast<uintptr_t>(native_result));
}

const MpEmbeddingResult* ValidateResult(JNIEnv* env, jlong native_result) {
  if (env->ExceptionCheck()) {
    return nullptr;
  }
  const MpEmbeddingResult* result = ToResultPtr(native_result);
  if (result == nullptr) {
    ThrowIfError(env, absl::InvalidArgumentError(
                          "Native embedding result handle must not be null."));
    return nullptr;
  }
  if (result->embeddings_count > 0 && result->embeddings == nullptr) {
    ThrowIfError(env, absl::InvalidArgumentError(
                          "Embeddings array must not be null when count > 0."));
    return nullptr;
  }
  if (result->embeddings_count >
      static_cast<uint32_t>(std::numeric_limits<jint>::max())) {
    ThrowIfError(env,
                 absl::InvalidArgumentError(
                     "Embeddings count exceeds maximum Java integer value."));
    return nullptr;
  }
  return result;
}

const MpEmbedding* ValidateEmbedding(JNIEnv* env, jlong native_result,
                                     jint index) {
  const MpEmbeddingResult* result = ValidateResult(env, native_result);
  if (result == nullptr) {
    return nullptr;
  }
  if (index < 0 || static_cast<uint32_t>(index) >= result->embeddings_count) {
    ThrowIfError(
        env, absl::InvalidArgumentError("Embedding index is out of bounds."));
    return nullptr;
  }
  return &result->embeddings[index];
}

}  // namespace

jint EmbeddingsCount(JNIEnv* env, jlong native_result) {
  const MpEmbeddingResult* result = ValidateResult(env, native_result);
  if (result == nullptr) {
    return 0;
  }
  return static_cast<jint>(result->embeddings_count);
}

jfloatArray EmbeddingFloat(JNIEnv* env, jlong native_result, jint index) {
  const MpEmbedding* embedding = ValidateEmbedding(env, native_result, index);
  if (embedding == nullptr) {
    return nullptr;
  }
  return NewJavaFloatArray(
      env,
      absl::MakeSpan(
          embedding->float_embedding,
          embedding->float_embedding != nullptr ? embedding->values_count : 0));
}

jbyteArray EmbeddingQuantized(JNIEnv* env, jlong native_result, jint index) {
  const MpEmbedding* embedding = ValidateEmbedding(env, native_result, index);
  if (embedding == nullptr) {
    return nullptr;
  }
  return NewJavaByteArray(
      env,
      absl::MakeSpan(
          reinterpret_cast<const jbyte*>(embedding->quantized_embedding),
          embedding->quantized_embedding != nullptr ? embedding->values_count
                                                    : 0));
}

jint EmbeddingHeadIndex(jlong native_result, jint index) {
  const MpEmbeddingResult* result = ToResultPtr(native_result);
  if (result == nullptr || result->embeddings == nullptr || index < 0 ||
      static_cast<uint32_t>(index) >= result->embeddings_count) {
    return -1;
  }
  return result->embeddings[index].head_index;
}

jstring EmbeddingHeadName(JNIEnv* env, jlong native_result, jint index) {
  const MpEmbedding* embedding = ValidateEmbedding(env, native_result, index);
  if (embedding == nullptr) {
    return nullptr;
  }
  return embedding->head_name != nullptr
             ? NewJavaString(env, embedding->head_name)
             : nullptr;
}

jboolean EmbeddingHasTimestampMs(jlong native_result) {
  const MpEmbeddingResult* result = ToResultPtr(native_result);
  return result != nullptr && result->has_timestamp_ms ? JNI_TRUE : JNI_FALSE;
}

jlong EmbeddingTimestampMs(jlong native_result) {
  const MpEmbeddingResult* result = ToResultPtr(native_result);
  return result != nullptr ? result->timestamp_ms : 0;
}

}  // namespace mediapipe::tasks::java::jni
