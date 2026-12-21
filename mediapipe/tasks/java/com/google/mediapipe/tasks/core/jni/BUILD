# Copyright 2022 The MediaPipe Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

load("@litert//tflite/core/shims:cc_library_with_tflite.bzl", "cc_library_with_tflite")
load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(default_visibility = ["//mediapipe/tasks:internal"])

licenses(["notice"])

cc_library(
    name = "jni_utils",
    srcs = ["jni_utils.cc"],
    hdrs = ["jni_utils.h"],
    deps = [
        "//mediapipe/java/com/google/mediapipe/framework/jni:jni_util",
        "//mediapipe/tasks/c/core:common",
        "//mediapipe/tasks/c/core:mp_status",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status",
    ] + select({
        "//conditions:default": [
        ],
        "//mediapipe:android": [],
    }),
)

cc_library(
    name = "base_options_jni",
    srcs = ["base_options_jni.cc"],
    hdrs = ["base_options_jni.h"],
    deps = [
        "//mediapipe/java/com/google/mediapipe/framework/jni:jni_util",
        "//mediapipe/tasks/c/core:base_options",
        "//mediapipe/tasks/c/core:base_options_converter",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ] + select({
        "//conditions:default": [
        ],
        "//mediapipe:android": [
            "//mediapipe/framework/port:singleton",
            "//mediapipe/util/android:asset_manager_util",
            "@com_google_absl//absl/base:core_headers",
            "@com_google_absl//absl/synchronization",
        ],
    }),
)

cc_library_with_tflite(
    name = "model_resources_cache_jni",
    srcs = [
        "model_resources_cache_jni.cc",
    ],
    hdrs = [
        "model_resources_cache_jni.h",
    ] + select({
        "//conditions:default": [
            ":jni.h",
            ":jni_md.h",
        ],
        # The Android toolchain makes "jni.h" available in the include path.
        # For non-Android toolchains, generate jni.h and jni_md.h.
        "//mediapipe:android": [],
    }),
    tflite_deps = [
        "//mediapipe/tasks/cc/core:mediapipe_builtin_op_resolver",
        "//mediapipe/tasks/cc/core:model_resources_cache",
        "@litert//tflite/kernels:builtin_ops",
    ],
    deps = [
        "//mediapipe/java/com/google/mediapipe/framework/jni:mediapipe_framework_jni",
    ] + select({
        "//conditions:default": [
        ],
        "//mediapipe:android": [],
    }),
    alwayslink = 1,
)

cc_library_with_tflite(
    name = "base_options_utils_jni",
    srcs = [
        "base_options_utils_jni.cc",
    ],
    hdrs = [
        "base_options_utils_jni.h",
    ] + select({
        "//conditions:default": [
            ":jni.h",
            ":jni_md.h",
        ],
        "//mediapipe:android": [],
    }),
    deps = select({
        "//conditions:default": [
        ],
        "//mediapipe:android": [],
    }),
    alwayslink = 1,
)
