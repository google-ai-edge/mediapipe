# Copyright 2026 The MediaPipe Authors.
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

load("@rules_cc//cc:cc_library.bzl", "cc_library")

package(default_visibility = ["//mediapipe/tasks:internal"])

licenses(["notice"])

cc_library(
    name = "category_jni",
    srcs = ["category_jni.cc"],
    hdrs = ["category_jni.h"],
    deps = [
        "//mediapipe/java/com/google/mediapipe/framework/jni:jni_util",
        "//mediapipe/tasks/c/components/containers:category",
        "@com_google_absl//absl/status",
    ] + select({
        "//conditions:default": [
        ],
        "//mediapipe:android": [],
    }),
)

cc_library(
    name = "classification_result_jni",
    srcs = ["classification_result_jni.cc"],
    hdrs = ["classification_result_jni.h"],
    deps = [
        "//mediapipe/java/com/google/mediapipe/framework/jni:jni_util",
        "//mediapipe/tasks/c/components/containers:category",
        "//mediapipe/tasks/c/components/containers:classification_result",
        "@com_google_absl//absl/status",
    ] + select({
        "//conditions:default": [
        ],
        "//mediapipe:android": [],
    }),
)

cc_library(
    name = "embedding_result_jni",
    srcs = ["embedding_result_jni.cc"],
    hdrs = ["embedding_result_jni.h"],
    deps = [
        "//mediapipe/java/com/google/mediapipe/framework/jni:jni_util",
        "//mediapipe/tasks/c/components/containers:embedding_result",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/types:span",
    ] + select({
        "//conditions:default": [
        ],
        "//mediapipe:android": [],
    }),
)

cc_library(
    name = "detection_result_jni",
    srcs = ["detection_result_jni.cc"],
    hdrs = ["detection_result_jni.h"],
    deps = [
        "//mediapipe/java/com/google/mediapipe/framework/jni:jni_util",
        "//mediapipe/tasks/c/components/containers:category",
        "//mediapipe/tasks/c/components/containers:detection_result",
        "//mediapipe/tasks/c/components/containers:keypoint",
        "//mediapipe/tasks/c/components/containers:rect",
        "@com_google_absl//absl/status",
    ] + select({
        "//conditions:default": [
        ],
        "//mediapipe:android": [],
    }),
)

cc_library(
    name = "landmark_jni",
    srcs = ["landmark_jni.cc"],
    hdrs = ["landmark_jni.h"],
    deps = [
        "//mediapipe/java/com/google/mediapipe/framework/jni:jni_util",
        "//mediapipe/tasks/c/components/containers:landmark",
        "@com_google_absl//absl/status",
    ] + select({
        "//conditions:default": [
        ],
        "//mediapipe:android": [],
    }),
)

cc_library(
    name = "matrix_jni",
    srcs = ["matrix_jni.cc"],
    hdrs = ["matrix_jni.h"],
    deps = [
        "//mediapipe/java/com/google/mediapipe/framework/jni:jni_util",
        "//mediapipe/tasks/c/components/containers:matrix",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/types:span",
    ] + select({
        "//conditions:default": [
        ],
        "//mediapipe:android": [],
    }),
)
