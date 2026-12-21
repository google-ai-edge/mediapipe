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

#include "mediapipe/java/com/google/mediapipe/framework/jni/jni_util.h"

#include <jni.h>
#include <pthread.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"          // from @com_google_absl
#include "absl/base/nullability.h"         // from @com_google_absl
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/log/absl_log.h"             // from @com_google_absl
#include "absl/status/status.h"            // from @com_google_absl
#include "absl/status/status_macros.h"     // from @com_google_absl
#include "absl/status/statusor.h"          // from @com_google_absl
#include "absl/strings/string_view.h"      // from @com_google_absl
#include "absl/synchronization/mutex.h"    // from @com_google_absl
#include "absl/types/span.h"               // from @com_google_absl
#include "mediapipe/java/com/google/mediapipe/framework/jni/class_registry.h"

namespace {

ABSL_CONST_INIT absl::Mutex g_jvm_mutex(absl::kConstInit);
JavaVM* g_jvm ABSL_GUARDED_BY(g_jvm_mutex);

class JvmThread {
 public:
  explicit JvmThread(JavaVM* jvm) {
    jvm_ = jvm;
    attached_ = false;
    jni_env_ = nullptr;
    int get_env_stat =
        jvm_->GetEnv(reinterpret_cast<void**>(&jni_env_), JNI_VERSION_1_6);
    // TODO: report the error back to Java layer.
    switch (get_env_stat) {
      case JNI_OK:
        break;
      case JNI_EDETACHED:
        ABSL_LOG(INFO) << "GetEnv: not attached";
        if (jvm_->AttachCurrentThread(
#ifdef __ANDROID__
                &jni_env_,
#else
                reinterpret_cast<void**>(&jni_env_),
#endif  // __ANDROID__
                nullptr) != 0) {
          ABSL_LOG(ERROR) << "Failed to attach to java thread.";
          break;
        }
        attached_ = true;
        break;
      case JNI_EVERSION:
        ABSL_LOG(ERROR) << "GetEnv: jni version not supported.";
        break;
      default:
        ABSL_LOG(ERROR) << "GetEnv: unknown status.";
        break;
    }
  }

  ~JvmThread() {
    if (attached_) {
      jvm_->DetachCurrentThread();
    }
  }

  JNIEnv* GetEnv() const { return jni_env_; }

 private:
  bool attached_;
  JavaVM* jvm_;
  JNIEnv* jni_env_;
};

// Since current android abi doesn't have pthread_local, we have to rely on
// pthread functions to achieve the detachment of java thread when native thread
// exits (see: http://developer.android.com/training/articles/perf-jni.html).
static pthread_key_t jvm_thread_key;
static pthread_once_t key_once = PTHREAD_ONCE_INIT;

static void ThreadExitCallback(void* key_value) {
  JvmThread* jvm_thread = reinterpret_cast<JvmThread*>(key_value);
  // Detach the thread when thread exits.
  ABSL_LOG(INFO) << "Exiting thread. Detach thread.";
  delete jvm_thread;
}

void MakeKey() { pthread_key_create(&jvm_thread_key, ThreadExitCallback); }

// Returns the global Java VM instance.
JavaVM* GetJavaVM() {
  absl::MutexLock lock(&g_jvm_mutex);
  return g_jvm;
}

// RAII owner for a JNI local reference. Safe to destroy with a pending Java
// exception (`DeleteLocalRef` is allowed while an exception is pending).
template <typename T>
class ScopedLocalRef {
 public:
  ScopedLocalRef(JNIEnv* env, T ref) : env_(env), ref_(ref) {}
  ScopedLocalRef(const ScopedLocalRef&) = delete;
  ScopedLocalRef& operator=(const ScopedLocalRef&) = delete;
  ScopedLocalRef(ScopedLocalRef&& other) noexcept
      : env_(other.env_), ref_(other.release()) {}
  ScopedLocalRef& operator=(ScopedLocalRef&& other) noexcept {
    if (this != &other) {
      reset();
      env_ = other.env_;
      ref_ = other.release();
    }
    return *this;
  }
  ~ScopedLocalRef() { reset(); }

  T get() const { return ref_; }
  explicit operator bool() const { return ref_ != nullptr; }

  void reset(T ref = nullptr) {
    if (ref_ != nullptr) {
      env_->DeleteLocalRef(ref_);
    }
    ref_ = ref;
  }

  T release() {
    T released = ref_;
    ref_ = nullptr;
    return released;
  }

 private:
  JNIEnv* env_;
  T ref_;
};

absl::StatusOr<ScopedLocalRef<jclass>> FindClass(JNIEnv* env,
                                                 const char* name) {
  ScopedLocalRef<jclass> cls(env, env->FindClass(name));
  if (!cls || env->ExceptionCheck()) {
    return absl::InternalError("JNI FindClass failed.");
  }
  return cls;
}

absl::StatusOr<jmethodID> GetMethodID(JNIEnv* env, jclass cls, const char* name,
                                      const char* sig) {
  jmethodID id = env->GetMethodID(cls, name, sig);
  if (id == nullptr || env->ExceptionCheck()) {
    return absl::InternalError("JNI GetMethodID failed.");
  }
  return id;
}

// Verifies that `obj` is an instance of `cls`, throwing `ClassCastException`
// with `message` if not.
absl::Status RequireInstanceOf(JNIEnv* env, jobject obj, jclass cls,
                               const char* message) {
  if (env->IsInstanceOf(obj, cls)) {
    return absl::OkStatus();
  }
  if (!env->ExceptionCheck()) {
    ScopedLocalRef<jclass> cce_cls(
        env, env->FindClass("java/lang/ClassCastException"));
    if (cce_cls) {
      env->ThrowNew(cce_cls.get(), message);
    }
  }
  return absl::InvalidArgumentError(message);
}

// Takes ownership of a local reference returned by a JNI call, checks for a
// pending exception, verifies that non-null values are `java.lang.String`, and
// converts to `std::string`. Returns an error status (with a Java exception
// pending) on failure.
absl::StatusOr<std::string> ExtractJavaString(JNIEnv* env, jobject obj,
                                              jclass string_cls,
                                              const char* type_error_msg) {
  ScopedLocalRef<jobject> owned(env, obj);
  if (env->ExceptionCheck()) {
    return absl::InternalError("Pending JNI exception.");
  }
  if (owned) {
    ABSL_RETURN_IF_ERROR(
        RequireInstanceOf(env, owned.get(), string_cls, type_error_msg));
  }
  std::string value = mediapipe::android::JStringToStdString(
      env, static_cast<jstring>(owned.get()));
  if (env->ExceptionCheck()) {
    return absl::InternalError("Pending JNI exception.");
  }
  return value;
}

bool CheckJavaArraySize(JNIEnv* env, size_t size) {
  if (size > static_cast<size_t>(std::numeric_limits<jsize>::max())) {
    mediapipe::android::ThrowIfError(
        env, absl::InvalidArgumentError(
                 "Array size exceeds maximum Java array length."));
    return false;
  }
  return true;
}

template <typename ArrayType, typename ElemType>
ArrayType /*absl_nullable - not yet supported*/ NewJavaPrimitiveArray(
    JNIEnv* env, absl::Span<const ElemType> values,
    ArrayType (JNIEnv::*new_array)(jsize),
    void (JNIEnv::*set_region)(ArrayType, jsize, jsize, const ElemType*)) {
  if (!CheckJavaArraySize(env, values.size())) {
    return nullptr;
  }
  const jsize length = static_cast<jsize>(values.size());
  ArrayType array = (env->*new_array)(length);
  if (array != nullptr && length > 0) {
    (env->*set_region)(array, 0, length, values.data());
  }
  return array;
}

// Looks up `java.lang.String`, its `String(byte[], Charset)` constructor, and
// `StandardCharsets.UTF_8` once so `NewJavaString` and `NewJavaStringArray`
// delegate UTF-8 decoding to Java rather than relying on JNI Modified UTF-8.
class JavaUtf8StringFactory {
 public:
  static absl::StatusOr<JavaUtf8StringFactory> Create(JNIEnv* env) {
    ABSL_ASSIGN_OR_RETURN(ScopedLocalRef<jclass> string_cls,
                          FindClass(env, "java/lang/String"));
    ABSL_ASSIGN_OR_RETURN(jmethodID string_ctor,
                          GetMethodID(env, string_cls.get(), "<init>",
                                      "([BLjava/nio/charset/Charset;)V"));
    ABSL_ASSIGN_OR_RETURN(ScopedLocalRef<jclass> charsets_cls,
                          FindClass(env, "java/nio/charset/StandardCharsets"));
    jfieldID utf8_field = env->GetStaticFieldID(charsets_cls.get(), "UTF_8",
                                                "Ljava/nio/charset/Charset;");
    if (utf8_field == nullptr || env->ExceptionCheck()) {
      return absl::InternalError("JNI GetStaticFieldID failed.");
    }
    ScopedLocalRef<jobject> utf8_charset(
        env, env->GetStaticObjectField(charsets_cls.get(), utf8_field));
    if (!utf8_charset || env->ExceptionCheck()) {
      return absl::InternalError("JNI GetStaticObjectField failed.");
    }
    return JavaUtf8StringFactory(env, std::move(string_cls), string_ctor,
                                 std::move(utf8_charset));
  }

  jclass string_cls() const { return string_cls_.get(); }

  jstring NewString(absl::string_view utf8) const {
    if (!CheckJavaArraySize(env_, utf8.size())) {
      return nullptr;
    }
    ScopedLocalRef<jbyteArray> bytes(
        env_, env_->NewByteArray(static_cast<jsize>(utf8.size())));
    if (!bytes) return nullptr;
    if (!utf8.empty()) {
      env_->SetByteArrayRegion(bytes.get(), 0, static_cast<jsize>(utf8.size()),
                               reinterpret_cast<const jbyte*>(utf8.data()));
    }
    return static_cast<jstring>(env_->NewObject(
        string_cls_.get(), string_ctor_, bytes.get(), utf8_charset_.get()));
  }

 private:
  JavaUtf8StringFactory(JNIEnv* env, ScopedLocalRef<jclass> string_cls,
                        jmethodID string_ctor,
                        ScopedLocalRef<jobject> utf8_charset)
      : env_(env),
        string_cls_(std::move(string_cls)),
        string_ctor_(string_ctor),
        utf8_charset_(std::move(utf8_charset)) {}

  JNIEnv* env_;
  ScopedLocalRef<jclass> string_cls_;
  jmethodID string_ctor_;
  ScopedLocalRef<jobject> utf8_charset_;
};

absl::StatusOr<std::vector<std::string>> JavaListToStdStringVectorImpl(
    JNIEnv* env, jobject from) {
  ABSL_ASSIGN_OR_RETURN(ScopedLocalRef<jclass> list_cls,
                        FindClass(env, "java/util/List"));
  ABSL_ASSIGN_OR_RETURN(ScopedLocalRef<jclass> string_cls,
                        FindClass(env, "java/lang/String"));
  ABSL_RETURN_IF_ERROR(
      RequireInstanceOf(env, from, list_cls.get(), "Expected java.util.List."));

  ABSL_ASSIGN_OR_RETURN(jmethodID size_method,
                        GetMethodID(env, list_cls.get(), "size", "()I"));
  ABSL_ASSIGN_OR_RETURN(
      jmethodID get_method,
      GetMethodID(env, list_cls.get(), "get", "(I)Ljava/lang/Object;"));

  const jint size = env->CallIntMethod(from, size_method);
  if (env->ExceptionCheck() || size < 0) {
    return absl::InternalError("Failed to read List.size().");
  }

  constexpr size_t kMaxInitialListReserve = 1024;
  std::vector<std::string> result;
  result.reserve(std::min(static_cast<size_t>(size), kMaxInitialListReserve));
  for (jint i = 0; i < size; ++i) {
    ABSL_ASSIGN_OR_RETURN(
        std::string value,
        ExtractJavaString(env, env->CallObjectMethod(from, get_method, i),
                          string_cls.get(),
                          "Expected java.lang.String element in List."));
    result.push_back(std::move(value));
  }
  return result;
}

absl::StatusOr<absl::flat_hash_map<std::string, std::string>>
JMapToAbslStringMapImpl(JNIEnv* env, jobject from) {
  ABSL_ASSIGN_OR_RETURN(ScopedLocalRef<jclass> map_cls,
                        FindClass(env, "java/util/Map"));
  ABSL_ASSIGN_OR_RETURN(ScopedLocalRef<jclass> set_cls,
                        FindClass(env, "java/util/Set"));
  ABSL_ASSIGN_OR_RETURN(ScopedLocalRef<jclass> iterator_cls,
                        FindClass(env, "java/util/Iterator"));
  ABSL_ASSIGN_OR_RETURN(ScopedLocalRef<jclass> entry_cls,
                        FindClass(env, "java/util/Map$Entry"));
  ABSL_ASSIGN_OR_RETURN(ScopedLocalRef<jclass> string_cls,
                        FindClass(env, "java/lang/String"));
  ABSL_RETURN_IF_ERROR(
      RequireInstanceOf(env, from, map_cls.get(), "Expected java.util.Map."));

  ABSL_ASSIGN_OR_RETURN(
      jmethodID entry_set_method,
      GetMethodID(env, map_cls.get(), "entrySet", "()Ljava/util/Set;"));
  ABSL_ASSIGN_OR_RETURN(
      jmethodID iterator_method,
      GetMethodID(env, set_cls.get(), "iterator", "()Ljava/util/Iterator;"));
  ABSL_ASSIGN_OR_RETURN(jmethodID has_next_method,
                        GetMethodID(env, iterator_cls.get(), "hasNext", "()Z"));
  ABSL_ASSIGN_OR_RETURN(
      jmethodID next_method,
      GetMethodID(env, iterator_cls.get(), "next", "()Ljava/lang/Object;"));
  ABSL_ASSIGN_OR_RETURN(
      jmethodID get_key_method,
      GetMethodID(env, entry_cls.get(), "getKey", "()Ljava/lang/Object;"));
  ABSL_ASSIGN_OR_RETURN(
      jmethodID get_value_method,
      GetMethodID(env, entry_cls.get(), "getValue", "()Ljava/lang/Object;"));

  ScopedLocalRef<jobject> entry_set(
      env, env->CallObjectMethod(from, entry_set_method));
  if (env->ExceptionCheck() || !entry_set) {
    return absl::InternalError("Failed to get Map.entrySet().");
  }
  ScopedLocalRef<jobject> iterator(
      env, env->CallObjectMethod(entry_set.get(), iterator_method));
  if (env->ExceptionCheck() || !iterator) {
    return absl::InternalError("Failed to get Set.iterator().");
  }

  absl::flat_hash_map<std::string, std::string> mapping;
  while (true) {
    const jboolean has_next =
        env->CallBooleanMethod(iterator.get(), has_next_method);
    if (env->ExceptionCheck()) {
      return absl::InternalError("Pending JNI exception.");
    }
    if (!has_next) break;

    ScopedLocalRef<jobject> entry(
        env, env->CallObjectMethod(iterator.get(), next_method));
    if (env->ExceptionCheck()) {
      return absl::InternalError("Pending JNI exception.");
    }
    if (!entry) break;
    ABSL_RETURN_IF_ERROR(RequireInstanceOf(env, entry.get(), entry_cls.get(),
                                           "Expected java.util.Map$Entry."));

    ABSL_ASSIGN_OR_RETURN(
        std::string key,
        ExtractJavaString(
            env, env->CallObjectMethod(entry.get(), get_key_method),
            string_cls.get(), "Expected java.lang.String key in Map."));
    ABSL_ASSIGN_OR_RETURN(
        std::string value,
        ExtractJavaString(
            env, env->CallObjectMethod(entry.get(), get_value_method),
            string_cls.get(), "Expected java.lang.String value in Map."));
    mapping[std::move(key)] = std::move(value);
  }
  return mapping;
}

}  // namespace

namespace mediapipe {

namespace android {

std::string JStringToStdString(
    JNIEnv* env, jstring /*absl_nullable - not yet supported*/ jstr) {
  if (jstr == nullptr) {
    return std::string();
  }
  const char* s = env->GetStringUTFChars(jstr, 0);
  if (!s) {
    return std::string();
  }
  std::string str(s);
  env->ReleaseStringUTFChars(jstr, s);
  return str;
}

// Converts a `java.util.List<String>` to a `std::vector<std::string>`.
std::vector<std::string> JavaListToStdStringVector(
    JNIEnv* env, jobject /*absl_nullable - not yet supported*/ from) {
  if (from == nullptr) return {};
  auto result = JavaListToStdStringVectorImpl(env, from);
  return result.ok() ? *std::move(result) : std::vector<std::string>{};
}

absl::flat_hash_map<std::string, std::string> JMapToAbslStringMap(
    JNIEnv* env, jobject /*absl_nullable - not yet supported*/ from) {
  if (from == nullptr) return {};
  auto result = JMapToAbslStringMapImpl(env, from);
  return result.ok() ? *std::move(result)
                     : absl::flat_hash_map<std::string, std::string>{};
}

jstring /*absl_nullable - not yet supported*/ NewJavaString(
    JNIEnv* env, absl::string_view utf8) {
  auto factory = JavaUtf8StringFactory::Create(env);
  return factory.ok() ? factory->NewString(utf8) : nullptr;
}

jbooleanArray /*absl_nullable - not yet supported*/ NewJavaBooleanArray(
    JNIEnv* env, absl::Span<const jboolean> values) {
  return NewJavaPrimitiveArray(env, values, &JNIEnv::NewBooleanArray,
                               &JNIEnv::SetBooleanArrayRegion);
}

jbyteArray /*absl_nullable - not yet supported*/ NewJavaByteArray(
    JNIEnv* env, absl::Span<const jbyte> values) {
  return NewJavaPrimitiveArray(env, values, &JNIEnv::NewByteArray,
                               &JNIEnv::SetByteArrayRegion);
}

jintArray /*absl_nullable - not yet supported*/ NewJavaIntArray(
    JNIEnv* env, absl::Span<const jint> values) {
  return NewJavaPrimitiveArray(env, values, &JNIEnv::NewIntArray,
                               &JNIEnv::SetIntArrayRegion);
}

jfloatArray /*absl_nullable - not yet supported*/ NewJavaFloatArray(
    JNIEnv* env, absl::Span<const jfloat> values) {
  return NewJavaPrimitiveArray(env, values, &JNIEnv::NewFloatArray,
                               &JNIEnv::SetFloatArrayRegion);
}

jobjectArray /*absl_nullable - not yet supported*/ NewJavaStringArray(
    JNIEnv* env, absl::Span<const char* const> values) {
  if (!CheckJavaArraySize(env, values.size())) {
    return nullptr;
  }
  auto factory = JavaUtf8StringFactory::Create(env);
  if (!factory.ok()) {
    return nullptr;
  }
  ScopedLocalRef<jobjectArray> array(
      env, env->NewObjectArray(static_cast<jsize>(values.size()),
                               factory->string_cls(), nullptr));
  if (!array) return nullptr;
  for (size_t i = 0; i < values.size(); ++i) {
    if (values[i] == nullptr) continue;
    ScopedLocalRef<jstring> element(env, factory->NewString(values[i]));
    if (!element) return nullptr;
    env->SetObjectArrayElement(array.get(), static_cast<jsize>(i),
                               element.get());
  }
  return array.release();
}

jthrowable CreateMediaPipeException(JNIEnv* env, absl::Status status) {
  auto& class_registry = mediapipe::android::ClassRegistry::GetInstance();
  std::string mpe_class_name = class_registry.GetClassName(
      mediapipe::android::ClassRegistry::kMediaPipeExceptionClassName);
  std::string mpe_constructor_name = class_registry.GetMethodName(
      mediapipe::android::ClassRegistry::kMediaPipeExceptionClassName,
      "<init>");

  jclass status_cls = env->FindClass(mpe_class_name.c_str());
  jmethodID status_ctr =
      env->GetMethodID(status_cls, mpe_constructor_name.c_str(), "(I[B)V");
  int length = status.message().length();
  jbyteArray message_bytes = env->NewByteArray(length);
  env->SetByteArrayRegion(message_bytes, 0, length,
                          reinterpret_cast<jbyte*>(const_cast<char*>(
                              std::string(status.message()).c_str())));
  jthrowable result = reinterpret_cast<jthrowable>(
      env->NewObject(status_cls, status_ctr, status.code(), message_bytes));
  env->DeleteLocalRef(status_cls);
  return result;
}

bool ThrowIfError(JNIEnv* env, absl::Status status) {
  if (!status.ok()) {
    env->Throw(mediapipe::android::CreateMediaPipeException(env, status));
    return true;
  }
  return false;
}

SerializedMessageIds::SerializedMessageIds(JNIEnv* env, jobject data) {
  auto& class_registry = mediapipe::android::ClassRegistry::GetInstance();
  std::string serialized_message(
      mediapipe::android::ClassRegistry::kProtoUtilSerializedMessageClassName);
  std::string serialized_message_obfuscated =
      class_registry.GetClassName(serialized_message);
  std::string type_name_obfuscated =
      class_registry.GetFieldName(serialized_message, "typeName");
  std::string value_obfuscated =
      class_registry.GetFieldName(serialized_message, "value");
  jclass j_class = env->FindClass(serialized_message_obfuscated.c_str());
  type_name_id = env->GetFieldID(j_class, type_name_obfuscated.c_str(),
                                 "Ljava/lang/String;");
  value_id = env->GetFieldID(j_class, value_obfuscated.c_str(), "[B");
  env->DeleteLocalRef(j_class);
}

}  // namespace android

namespace java {

bool HasJavaVM() {
  absl::MutexLock lock(&g_jvm_mutex);
  return g_jvm != nullptr;
}

bool SetJavaVM(JNIEnv* env) {
  absl::MutexLock lock(&g_jvm_mutex);
  if (!g_jvm) {
    if (env->GetJavaVM(&g_jvm) != JNI_OK) {
      ABSL_LOG(ERROR) << "Can not get the Java VM instance!";
      g_jvm = nullptr;
      return false;
    }
  }
  return true;
}

JNIEnv* GetJNIEnv() {
  pthread_once(&key_once, MakeKey);
  JvmThread* jvm_thread =
      reinterpret_cast<JvmThread*>(pthread_getspecific(jvm_thread_key));
  if (jvm_thread == nullptr) {
    jvm_thread = new JvmThread(GetJavaVM());
    pthread_setspecific(jvm_thread_key, jvm_thread);
  }
  return jvm_thread->GetEnv();
}

}  // namespace java

}  // namespace mediapipe
