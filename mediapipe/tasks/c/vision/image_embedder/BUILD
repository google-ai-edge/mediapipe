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

IMAGE_EMBEDDER_DEPS = [
    "@com_google_absl//absl/log:absl_log",
    "@com_google_absl//absl/status",
    "@com_google_absl//absl/log:absl_check",
    "@com_google_absl//absl/status:statusor",
    "//mediapipe/framework/formats:image",
    "//mediapipe/tasks/c/components/containers:embedding_result",
    "//mediapipe/tasks/c/components/containers:embedding_result_converter",
    "//mediapipe/tasks/c/components/processors:embedder_options",
    "//mediapipe/tasks/c/components/processors:embedder_options_converter",
    "//mediapipe/tasks/c/core:base_options",
    "//mediapipe/tasks/c/core:base_options_converter",
    "//mediapipe/tasks/c/core:mp_status",
    "//mediapipe/tasks/c/core:mp_status_converter",
    "//mediapipe/tasks/c/core:result_callback",
    "//mediapipe/tasks/c/core:common",
    "//mediapipe/tasks/c/vision/core:image",
    "//mediapipe/tasks/c/vision/core:image_frame_util",
    "//mediapipe/tasks/c/vision/core:image_processing_options",
    "//mediapipe/tasks/c/vision/core:image_processing_options_converter",
    "//mediapipe/tasks/cc/components/containers:embedding_result",
    "//mediapipe/tasks/cc/vision/core:image_processing_options",
    "//mediapipe/tasks/cc/vision/core:running_mode",
    "//mediapipe/tasks/cc/vision/image_embedder",
]

cc_library(
    name = "image_embedder",
    hdrs = ["image_embedder.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":image_embedder_c_lib",
        "//mediapipe/tasks/c/components/containers:embedding_result",
        "//mediapipe/tasks/c/components/processors:embedder_options",
        "//mediapipe/tasks/c/core:base_options",
        "//mediapipe/tasks/c/core:common",
        "//mediapipe/tasks/c/core:mp_status",
        "//mediapipe/tasks/c/vision/core:image",
        "//mediapipe/tasks/c/vision/core:image_processing_options",
    ],
)

cc_library(
    name = "image_embedder_lib",
    srcs = ["image_embedder.cc"],
    hdrs = [
        "image_embedder.h",
        "image_embedder_internal.h",
    ],
    visibility = ["//visibility:public"],
    deps = IMAGE_EMBEDDER_DEPS,
)

cc_library(
    name = "image_embedder_c_lib",
    srcs = ["image_embedder.cc"],
    hdrs = [
        "image_embedder.h",
        "image_embedder_internal.h",
    ],
    visibility = ["//mediapipe/tasks/c:__subpackages__"],
    deps = IMAGE_EMBEDDER_DEPS,
    alwayslink = 1,
)

cc_test(
    name = "image_embedder_test",
    srcs = ["image_embedder_test.cc"],
    data = [
        "//mediapipe/framework/formats:image_frame_opencv",
        "//mediapipe/framework/port:opencv_core",
        "//mediapipe/framework/port:opencv_imgproc",
        "//mediapipe/tasks/testdata/vision:test_images",
        "//mediapipe/tasks/testdata/vision:test_models",
    ],
    linkstatic = 1,
    deps = [
        ":image_embedder_lib",
        "//mediapipe/framework/deps:file_path",
        "//mediapipe/framework/port:gtest",
        "//mediapipe/tasks/c/components/containers:embedding_result",
        "//mediapipe/tasks/c/core:common",
        "//mediapipe/tasks/c/core:mp_status",
        "//mediapipe/tasks/c/vision/core:image",
        "//mediapipe/tasks/c/vision/core:image_processing_options",
        "//mediapipe/tasks/c/vision/core:image_test_util",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
    ],
)

# bazel build -c opt --linkopt -s --strip always --define MEDIAPIPE_DISABLE_GPU=1 \
# //mediapipe/tasks/c/vision/image_embedder:libimage_embedder.so
cc_binary(
    name = "libimage_embedder.so",
    linkopts = [
        "-Wl,-soname=libimage_embedder.so",
        "-fvisibility=hidden",
    ],
    linkshared = True,
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    deps = [":image_embedder_lib"],
)

# bazel build --config darwin_arm64 -c opt --strip always --define MEDIAPIPE_DISABLE_GPU=1 \
# //mediapipe/tasks/c/vision/image_embedder:libimage_embedder.dylib
cc_binary(
    name = "libimage_embedder.dylib",
    linkopts = [
        "-Wl,-install_name,libimage_embedder.dylib",
        "-fvisibility=hidden",
    ],
    linkshared = True,
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    deps = [":image_embedder_lib"],
)
