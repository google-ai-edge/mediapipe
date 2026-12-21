# Copyright 2023 The MediaPipe Authors.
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

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

licenses(["notice"])

TEXT_EMBEDDER_DEPS = [
    "@com_google_absl//absl/log:absl_check",
    "@com_google_absl//absl/log:absl_log",
    "@com_google_absl//absl/status",
    "@com_google_absl//absl/status:status_macros",
    "@com_google_absl//absl/status:statusor",
    "@com_google_absl//absl/strings",
    "//mediapipe/framework/port:status",
    "//mediapipe/tasks/c/components/containers:embedding_result",
    "//mediapipe/tasks/c/components/containers:embedding_result_converter",
    "//mediapipe/tasks/c/components/processors:embedder_options",
    "//mediapipe/tasks/c/components/processors:embedder_options_converter",
    "//mediapipe/tasks/c/core:base_options",
    "//mediapipe/tasks/c/core:base_options_converter",
    "//mediapipe/tasks/c/core:common",
    "//mediapipe/tasks/c/core:mp_status",
    "//mediapipe/tasks/c/core:mp_status_converter",
    "//mediapipe/tasks/cc/components/containers:embedding_result",
    "//mediapipe/tasks/cc/text/text_embedder",
]

cc_library(
    name = "text_embedder",
    hdrs = ["text_embedder.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":text_embedder_c_lib",
        "//mediapipe/tasks/c/components/containers:embedding_result",
        "//mediapipe/tasks/c/components/processors:embedder_options",
        "//mediapipe/tasks/c/core:base_options",
        "//mediapipe/tasks/c/core:common",
        "//mediapipe/tasks/c/core:mp_status",
    ],
)

cc_library(
    name = "text_embedder_lib",
    srcs = ["text_embedder.cc"],
    hdrs = [
        "text_embedder.h",
        "text_embedder_internal.h",
    ],
    visibility = ["//visibility:public"],
    deps = TEXT_EMBEDDER_DEPS,
)

cc_library(
    name = "text_embedder_c_lib",
    srcs = ["text_embedder.cc"],
    hdrs = [
        "text_embedder.h",
        "text_embedder_internal.h",
    ],
    visibility = ["//mediapipe/tasks/c:__subpackages__"],
    deps = TEXT_EMBEDDER_DEPS,
    alwayslink = 1,
)

# bazel build -c opt --linkopt -s --strip always --define MEDIAPIPE_DISABLE_GPU=1 \
# //mediapipe/tasks/c/text/text_embedder:libtext_embedder.so
cc_binary(
    name = "libtext_embedder.so",
    linkopts = [
        "-Wl,-soname=libtext_embedder.so",
        "-fvisibility=hidden",
    ],
    linkshared = True,
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    deps = [":text_embedder_lib"],
)

# bazel build --config darwin_arm64 -c opt --strip always --define MEDIAPIPE_DISABLE_GPU=1 \
# //mediapipe/tasks/c/text/text_embedder:libtext_embedder.dylib
cc_binary(
    name = "libtext_embedder.dylib",
    linkopts = [
        "-Wl,-install_name,libtext_embedder.dylib",
        "-fvisibility=hidden",
    ],
    linkshared = True,
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    deps = [":text_embedder_lib"],
)

cc_test(
    name = "text_embedder_test",
    srcs = ["text_embedder_test.cc"],
    data = [
        "//mediapipe/models/embedding_gemma:embedding_gemma.task",
        "//mediapipe/tasks/testdata/text:gecko_model",
        "//mediapipe/tasks/testdata/text:mobilebert_embedding_model",
    ],
    linkstatic = 1,
    deps = [
        ":text_embedder_lib",
        "//mediapipe/framework/deps:file_path",
        "//mediapipe/framework/port:gtest",
        "//mediapipe/tasks/c/core:common",
        "//mediapipe/tasks/c/core:mp_status",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
    ],
)
