// Copyright 2019 The MediaPipe Authors.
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

#ifndef JAVA_COM_GOOGLE_MEDIAPIPE_FRAMEWORK_JNI_JNI_UTIL_H_
#define JAVA_COM_GOOGLE_MEDIAPIPE_FRAMEWORK_JNI_JNI_UTIL_H_

#include <jni.h>

#include <string>
#include <vector>

#include "absl/base/nullability.h"         // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"            // from @com_google_absl
#include "absl/strings/string_view.h"      // from @com_google_absl
#include "absl/types/span.h"               // from @com_google_absl

namespace mediapipe {

namespace android {

// Converts a Java String to a std::string. Returns an empty string if `jstr` is
// null.
std::string JStringToStdString(
    JNIEnv* env, jstring /*absl_nullable - not yet supported*/ jstr);

// Converts a `java.util.List<String>` to a `std::vector<std::string>`. Returns
// an empty vector if `from` is null, if `from` or a non-null element has an
// unexpected runtime type (throwing `ClassCastException`), or if a JNI call
// throws (leaving the exception pending). Null elements in the list are
// converted to empty strings.
std::vector<std::string> JavaListToStdStringVector(
    JNIEnv* env, jobject /*absl_nullable - not yet supported*/ from);

// Converts a `java.util.Map<String, String>` to an `absl::flat_hash_map`.
// Returns an empty map if `from` is null, if `from`, an entry, or a non-null
// key/value has an unexpected runtime type (throwing `ClassCastException`), or
// if a JNI call throws (leaving the exception pending). Null keys or values are
// converted to empty strings.
absl::flat_hash_map<std::string, std::string> JMapToAbslStringMap(
    JNIEnv* env, jobject /*absl_nullable - not yet supported*/ from);

// Creates a Java String from a standard UTF-8 string (including 4-byte
// supplementary characters and embedded NULs; invalid UTF-8 sequences are
// replaced with U+FFFD). Returns a new local reference, or null with a pending
// Java exception on failure.
jstring /*absl_nullable - not yet supported*/ NewJavaString(
    JNIEnv* env, absl::string_view utf8);

// Java array helpers for returning C arrays to Java. Each returns a new local
// reference, or null with a pending Java exception on failure (including if
// `values.size()` exceeds `std::numeric_limits<jsize>::max()`).
jbooleanArray /*absl_nullable - not yet supported*/ NewJavaBooleanArray(
    JNIEnv* env, absl::Span<const jboolean> values);
jbyteArray /*absl_nullable - not yet supported*/ NewJavaByteArray(
    JNIEnv* env, absl::Span<const jbyte> values);
jintArray /*absl_nullable - not yet supported*/ NewJavaIntArray(
    JNIEnv* env, absl::Span<const jint> values);
jfloatArray /*absl_nullable - not yet supported*/ NewJavaFloatArray(
    JNIEnv* env, absl::Span<const jfloat> values);
// Null entries in `values` become null elements of the returned String[].
// Non-null entries are decoded as standard UTF-8 via `NewJavaString()`.
jobjectArray /*absl_nullable - not yet supported*/ NewJavaStringArray(
    JNIEnv* env, absl::Span<const char* const> values);

// Creates a java MediaPipeException object for a absl::Status.
jthrowable CreateMediaPipeException(JNIEnv* env, absl::Status status);

// Throws a MediaPipeException for any non-ok absl::Status.
// Note that the exception is thrown after execution returns to Java.
bool ThrowIfError(JNIEnv* env, absl::Status status);

// The Jni ids for Java class SerializedMessage.
class SerializedMessageIds {
 public:
  SerializedMessageIds(JNIEnv* env, jobject data);
  jclass j_class;
  jfieldID type_name_id;
  jfieldID value_id;
};

}  // namespace android

namespace java {

// Sets the global Java VM instance, if it is not set yet.
// Returns true on success.
bool SetJavaVM(JNIEnv* env);

// Determines if the global Java VM instance is available.
bool HasJavaVM();

// Returns the current JNI environment.
JNIEnv* GetJNIEnv();

}  // namespace java

}  // namespace mediapipe

#endif  // JAVA_COM_GOOGLE_MEDIAPIPE_FRAMEWORK_JNI_JNI_UTIL_H_
