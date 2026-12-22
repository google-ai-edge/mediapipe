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

load("@litert//tflite/core/shims:cc_library_with_tflite.bzl", "cc_library_with_tflite", "cc_test_with_tflite")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(default_visibility = ["//visibility:public"])

licenses(["notice"])

cc_library(
    name = "tasks_logging_factory",
    visibility = ["//mediapipe/tasks:__subpackages__"],
    deps = ["//mediapipe/tasks/cc/core/logging/factory:logging_factory"],
)

cc_library(
    name = "base_options",
    srcs = ["base_options.cc"],
    hdrs = ["base_options.h"],
    deps = [
        ":host_environment",
        "//mediapipe/calculators/tensor:inference_calculator_cc_proto",
        "//mediapipe/tasks/cc/core/proto:acceleration_cc_proto",
        "//mediapipe/tasks/cc/core/proto:base_options_cc_proto",
        "//mediapipe/tasks/cc/core/proto:external_file_cc_proto",
        "@com_google_absl//absl/log:absl_log",
        "@litert//tflite/core/api:op_resolver",
    ],
)

cc_library(
    name = "host_environment",
    srcs = ["host_environment.cc"],
    hdrs = ["host_environment.h"],
    deps = [
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:absl_log",
    ],
)

cc_library(
    name = "running_mode",
    hdrs = ["running_mode.h"],
)

cc_test(
    name = "base_options_test",
    srcs = ["base_options_test.cc"],
    data = [
        "//mediapipe/tasks/testdata/core:test_models",
    ],
    deps = [
        ":base_options",
        ":host_environment",
        ":utils",
        "//mediapipe/calculators/tensor:inference_calculator_cc_proto",
        "//mediapipe/framework/port:gtest",
        "//mediapipe/tasks/cc/core/proto:acceleration_cc_proto",
        "//mediapipe/tasks/cc/core/proto:external_file_cc_proto",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "external_file_handler",
    srcs = ["external_file_handler.cc"],
    hdrs = ["external_file_handler.h"],
    deps = [
        "//mediapipe/tasks/cc:common",
        "//mediapipe/tasks/cc/core/proto:external_file_cc_proto",
        "//mediapipe/util:resource_util",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
    ],
)

cc_library_with_tflite(
    name = "mediapipe_builtin_op_resolver",
    srcs = ["mediapipe_builtin_op_resolver.cc"],
    hdrs = ["mediapipe_builtin_op_resolver.h"],
    defines = select({
        "@litert//litert:litert_runtime_link_mode_dynamic": [
            "LITERT_DYNAMIC_RUNTIME",
        ],
        "@litert//litert:litert_runtime_link_mode_none": [
            "LITERT_DYNAMIC_RUNTIME",
        ],
        "//conditions:default": [],
    }),
    tflite_deps_selects = [
        {
            "@litert//litert:litert_runtime_link_mode_dynamic": [],
            "@litert//litert:litert_runtime_link_mode_none": [],
            "//conditions:default": [
                "@litert//tflite/kernels:builtin_ops",
            ],
        },
    ],
    deps = [
        "//mediapipe/tasks/cc/text/custom_ops/ragged:ragged_tensor_to_tensor_tflite",
        "//mediapipe/tasks/cc/text/custom_ops/sentencepiece:sentencepiece_tokenizer_tflite",
        "//mediapipe/tasks/cc/text/language_detector/custom_ops:kmeans_embedding_lookup",
        "//mediapipe/tasks/cc/text/language_detector/custom_ops:ngram_hash",
        "//mediapipe/tasks/cc/vision/custom_ops:fused_batch_norm",
        "//mediapipe/util/tflite/operations:landmarks_to_transform_matrix",
        "//mediapipe/util/tflite/operations:max_pool_argmax",
        "//mediapipe/util/tflite/operations:max_unpooling",
        "//mediapipe/util/tflite/operations:transform_landmarks",
        "//mediapipe/util/tflite/operations:transform_tensor_bilinear",
        "//mediapipe/util/tflite/operations:transpose_conv_bias",
    ] + select({
        "@litert//litert:litert_runtime_link_mode_dynamic": [
            "@litert//tflite:mutable_op_resolver",
        ],
        "@litert//litert:litert_runtime_link_mode_none": [
            "@litert//tflite:mutable_op_resolver",
        ],
        "//conditions:default": [],
    }),
)

cc_library_with_tflite(
    name = "model_task_graph",
    srcs = ["model_task_graph.cc"],
    hdrs = ["model_task_graph.h"],
    tflite_deps = [
        ":model_resources",
        ":model_resources_cache",
    ],
    deps = [
        ":model_asset_bundle_resources",
        ":model_resources_calculator",
        "//mediapipe/calculators/tensor:inference_calculator_cc_proto",
        "//mediapipe/framework:calculator_cc_proto",
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework:subgraph",
        "//mediapipe/framework/api2:builder",
        "//mediapipe/framework/api2:port",
        "//mediapipe/tasks/cc:common",
        "//mediapipe/tasks/cc/core/proto:acceleration_cc_proto",
        "//mediapipe/tasks/cc/core/proto:base_options_cc_proto",
        "//mediapipe/tasks/cc/core/proto:external_file_cc_proto",
        "//mediapipe/tasks/cc/core/proto:inference_subgraph_cc_proto",
        "//mediapipe/tasks/cc/core/proto:model_resources_calculator_cc_proto",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
    ],
)

# TODO: Enable this test

cc_library_with_tflite(
    name = "model_resources",
    srcs = ["model_resources.cc"],
    hdrs = ["model_resources.h"],
    defines = select({
        "@litert//litert:litert_runtime_link_mode_dynamic": [
            "LITERT_DYNAMIC_RUNTIME",
        ],
        "@litert//litert:litert_runtime_link_mode_none": [
            "LITERT_DYNAMIC_RUNTIME",
        ],
        "//conditions:default": [],
    }),
    tflite_deps = [
        "@litert//tflite:framework_stable",
        "@litert//tflite/tools:verifier",
    ],
    tflite_deps_selects = [
        {
            "@litert//litert:litert_runtime_link_mode_dynamic": [],
            "@litert//litert:litert_runtime_link_mode_none": [],
            "//conditions:default": [
                "@litert//tflite/kernels:builtin_ops",
            ],
        },
    ],
    deps = [
        ":external_file_handler",
        "//mediapipe/framework/api2:packet",
        "//mediapipe/tasks/cc:common",
        "//mediapipe/tasks/cc/core/proto:external_file_cc_proto",
        "//mediapipe/tasks/cc/metadata:metadata_extractor",
        "//mediapipe/util:resource_util",
        "//mediapipe/util:resource_util_custom",
        "//mediapipe/util/tflite:error_reporter",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@litert//tflite/core/api:error_reporter",
        "@litert//tflite/core/api:op_resolver",
    ] + select({
        "@litert//litert:litert_runtime_link_mode_dynamic": [
            "@litert//tflite:mutable_op_resolver",
        ],
        "@litert//litert:litert_runtime_link_mode_none": [
            "@litert//tflite:mutable_op_resolver",
        ],
        "//conditions:default": [],
    }),
)

cc_test_with_tflite(
    name = "model_resources_test",
    srcs = ["model_resources_test.cc"],
    data = [
        "//mediapipe/tasks/testdata/core:test_models",
    ],
    tflite_deps = [
        ":model_resources",
        "@litert//tflite:framework_stable",
        "@litert//tflite:test_util",
        "@litert//tflite/kernels:builtin_ops",
    ],
    deps = [
        ":utils",
        "//mediapipe/framework/api2:packet",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/tasks/cc:common",
        "//mediapipe/tasks/cc/core/proto:external_file_cc_proto",
        "//mediapipe/tasks/cc/metadata:metadata_extractor",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
        "@litert//tflite:mutable_op_resolver",
        "@litert//tflite/c:common",
        "@litert//tflite/core/api:op_resolver",
    ],
)

cc_library_with_tflite(
    name = "model_resources_cache",
    srcs = ["model_resources_cache.cc"],
    hdrs = ["model_resources_cache.h"],
    tflite_deps = [
        ":model_resources",
    ],
    deps = [
        ":model_asset_bundle_resources",
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework/api2:packet",
        "//mediapipe/tasks/cc:common",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@litert//tflite/core/api:op_resolver",
    ],
)

cc_library_with_tflite(
    name = "model_resources_calculator",
    srcs = ["model_resources_calculator.cc"],
    tflite_deps = [
        ":model_resources",
        ":model_resources_cache",
    ],
    deps = [
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework/api2:node",
        "//mediapipe/framework/api2:port",
        "//mediapipe/tasks/cc/core/proto:external_file_cc_proto",
        "//mediapipe/tasks/cc/core/proto:model_resources_calculator_cc_proto",
        "//mediapipe/tasks/cc/metadata:metadata_extractor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@litert//tflite/core/api:op_resolver",
    ],
    alwayslink = 1,
)

cc_test(
    name = "model_resources_calculator_test",
    srcs = ["model_resources_calculator_test.cc"],
    data = [
        "//mediapipe/tasks/testdata/core:test_models",
    ],
    deps = [
        ":model_resources",
        ":model_resources_cache",
        ":model_resources_calculator",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/framework/port:parse_text_proto",
        "//mediapipe/tasks/cc/core/proto:external_file_cc_proto",
        "//mediapipe/tasks/cc/core/proto:model_resources_calculator_cc_proto",
        "//mediapipe/tasks/cc/metadata:metadata_extractor",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@litert//tflite:test_util",
        "@litert//tflite/core/api:op_resolver",
    ],
)

cc_library_with_tflite(
    name = "task_runner",
    srcs = ["task_runner.cc"],
    hdrs = ["task_runner.h"],
    tflite_deps = [
        ":model_resources",
        ":model_resources_cache",
        ":model_resources_calculator",
    ],
    deps = [
        ":host_environment",
        ":running_mode",
        ":tasks_logging_factory",
        "//mediapipe/framework:calculator_cc_proto",
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework:executor",
        "//mediapipe/framework:memory_manager",
        "//mediapipe/framework:memory_manager_service",
        "//mediapipe/framework/tool:name_util",
        "//mediapipe/gpu:gpu_shared_data_internal",
        "//mediapipe/tasks/cc:common",
        "//mediapipe/tasks/cc/core/logging:tasks_dummy_logger",
        "//mediapipe/tasks/cc/core/logging:tasks_logger",
        "//mediapipe/tasks/cc/core/logging/factory:logging_factory_hdr",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@litert//tflite/core/api:op_resolver",
    ],
)

cc_library_with_tflite(
    name = "task_runner_test_peer",
    testonly = True,
    hdrs = ["task_runner_test_peer.h"],
    tflite_deps = [
        ":task_runner",
    ],
    visibility = ["//mediapipe/tasks:__subpackages__"],
    deps = [
        "//mediapipe/framework:graph_service",
        "//mediapipe/tasks/cc/core/logging:tasks_logger",
    ],
)

cc_test_with_tflite(
    name = "task_runner_test",
    srcs = ["task_runner_test.cc"],
    data = [
        "//mediapipe/tasks/testdata/core:test_models",
    ],
    tflite_deps = [
        ":model_resources",
        ":model_resources_cache",
        ":task_runner",
        ":task_runner_test_peer",
        "@litert//tflite:test_util",
    ],
    deps = [
        ":host_environment",
        ":running_mode",
        "//mediapipe/calculators/core:pass_through_calculator",
        "//mediapipe/calculators/core:side_packet_to_stream_calculator",
        "//mediapipe/framework:calculator_cc_proto",
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework:memory_manager",
        "//mediapipe/framework:memory_manager_service",
        "//mediapipe/framework:packet",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/framework/port:parse_text_proto",
        "//mediapipe/tasks/cc/core/logging:tasks_logger",
        "//mediapipe/tasks/cc/core/proto:external_file_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

cc_library_with_tflite(
    name = "base_task_api",
    hdrs = ["base_task_api.h"],
    tflite_deps = [
        ":task_runner",
    ],
    deps = [
        "//mediapipe/calculators/core:flow_limiter_calculator",
    ],
)

cc_library_with_tflite(
    name = "task_api_factory",
    hdrs = ["task_api_factory.h"],
    tflite_deps = [
        ":base_task_api",
        ":mediapipe_builtin_op_resolver",
        ":model_resources",
        ":task_runner",
    ],
    deps = [
        ":running_mode",
        ":utils",
        "//mediapipe/framework:calculator_cc_proto",
        "//mediapipe/framework:executor",
        "//mediapipe/framework/port:requires",
        "//mediapipe/tasks/cc:common",
        "//mediapipe/tasks/cc/core/proto:base_options_cc_proto",
        "//mediapipe/tasks/cc/core/proto:external_file_cc_proto",
        "//mediapipe/tasks/cc/core/proto:inference_subgraph_cc_proto",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@litert//tflite/core/api:op_resolver",
    ],
)

cc_library(
    name = "utils",
    srcs = ["utils.cc"],
    hdrs = ["utils.h"],
    visibility = [
        "//mediapipe/calculators:__subpackages__",
        "//mediapipe/tasks:internal",
    ],
    deps = [
        ":external_file_handler",
        "//mediapipe/calculators/core:flow_limiter_calculator_cc_proto",
        "//mediapipe/framework:calculator_cc_proto",
        "//mediapipe/framework/api2:builder",
        "//mediapipe/tasks/cc/core/proto:external_file_cc_proto",
        "//mediapipe/tasks/metadata:metadata_schema_cc",
        "@com_google_absl//absl/strings",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_library(
    name = "model_asset_bundle_resources",
    srcs = ["model_asset_bundle_resources.cc"],
    hdrs = ["model_asset_bundle_resources.h"],
    deps = [
        ":external_file_handler",
        "//mediapipe/tasks/cc:common",
        "//mediapipe/tasks/cc/core/proto:external_file_cc_proto",
        "//mediapipe/tasks/cc/metadata/utils:zip_utils",
        "//mediapipe/tasks/metadata:bundle_manifest_cc_proto",
        "//mediapipe/util:resource_util",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
    ],
)

cc_test(
    name = "model_asset_bundle_resources_test",
    srcs = ["model_asset_bundle_resources_test.cc"],
    data = [
        "//mediapipe/tasks/testdata/core:test_models",
    ],
    deps = [
        ":model_asset_bundle_resources",
        ":model_resources",
        ":utils",
        "//mediapipe/framework:calculator_framework",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/tasks/cc:common",
        "//mediapipe/tasks/cc/core/proto:external_file_cc_proto",
        "//mediapipe/tasks/cc/metadata/utils:zip_utils",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:cord",
    ],
)

cc_library(
    name = "embedding_provider",
    hdrs = ["embedding_provider.h"],
    deps = [
        "@com_google_absl//absl/status:statusor",
    ],
)

# Provides InferenceCalculatorLiteRt (on non-Web platforms) plus (in
# default/static builds) the legacy InferenceCalculator implementations for
# 1P/Web callers that do not pass LiteRT acceleration. Under
# `--define=litert_runtime_link_mode=dynamic` (decoupled Android Maven builds),
# omits legacy TFLite Gl/Cpu/Xnnpack calculators to avoid linking duplicate
# runtimes. On Emscripten/Web, omits InferenceCalculatorLiteRt (b/555336074) so
# WASM bundles do not pull in alwayslink LiteRT code.
cc_library(
    name = "tasks_inference_calculator",
    deps = select({
        "@platforms//os:emscripten": [],
        "//conditions:default": [
            "//mediapipe/calculators/tensor:inference_calculator_litert",
        ],
    }) + select({
        "//conditions:default": [
            "//mediapipe/calculators/tensor:inference_calculator",
        ],
    }),
    alwayslink = 1,
)

cc_test(
    name = "embedding_provider_test",
    srcs = ["embedding_provider_test.cc"],
    deps = [
        ":embedding_provider",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/framework/port:status_matchers",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
    ],
)

cc_library(
    name = "litert_lm_utils",
    srcs = ["litert_lm_utils.cc"],
    hdrs = ["litert_lm_utils.h"],
    visibility = ["//mediapipe/tasks:__subpackages__"],
    deps = [
        ":base_options",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@litert_lm//runtime/executor:executor_settings_base",
        "@litert_lm//runtime/util:scoped_file",
    ],
)
