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

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(default_visibility = ["//visibility:public"])

licenses(["notice"])

cc_library(
    name = "fused_batch_norm",
    srcs = ["fused_batch_norm.cc"],
    hdrs = ["fused_batch_norm.h"],
    deps =
        [
            "@eigen//:eigen3",
            "@litert//litert/tflite_support/op_resolver:tflite_opaque_c_api",
        ],
)

cc_test(
    name = "fused_batch_norm_test",
    srcs = ["fused_batch_norm_test.cc"],
    deps = [
        ":fused_batch_norm",
        "//mediapipe/framework/port:gtest_main",
        "@litert//tflite/c:c_api_types",
        "@litert//tflite/kernels:test_util",
        "@litert//tflite/schema:schema_fbs",
    ],
)
