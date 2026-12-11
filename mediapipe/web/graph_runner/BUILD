# The TypeScript graph runner used by all MediaPipe Web tasks.

load("//mediapipe/framework/port:build_config.bzl", "ts_declaration", "ts_library")
load("//mediapipe/tasks/web:build_defs.bzl", "jasmine_node_test", "mediapipe_ts_template")

package(default_visibility = [
    "//mediapipe/tasks:internal",
])

# Public types for GraphRunner listeners
ts_declaration(
    name = "listener_types",
    srcs = [
        "listener_types.d.ts",
    ],
    visibility = ["//visibility:private"],
)

# Public API for GraphRunner
ts_declaration(
    name = "graph_runner_api",
    srcs = [
        "graph_runner_api.d.ts",
    ],
    deps = [
        ":listener_types",
        ":wasm_module_private",
    ],
)

# Public types for Cross-Origin Storage
ts_declaration(
    name = "cross_origin_storage_types",
    srcs = [
        "cross_origin_storage_types.d.ts",
    ],
)

# Helper for Cross-Origin Storage validation, lookup, verification, and caching
ts_library(
    name = "cross_origin_storage",
    srcs = [
        "cross_origin_storage.ts",
    ],
    deps = [
        ":cross_origin_storage_types",
    ],
)

ts_library(
    name = "cross_origin_storage_test_lib",
    testonly = True,
    srcs = [
        "cross_origin_storage_test.ts",
    ],
    deps = [
        ":cross_origin_storage",
        ":cross_origin_storage_types",
        ":graph_runner_ts",
    ],
)

jasmine_node_test(
    name = "cross_origin_storage_test",
    srcs = [
        ":cross_origin_storage_test_lib",
    ],
)

# Public API for GraphRunner creation factory functions
ts_library(
    name = "graph_runner_factory_api",
    srcs = [
        "graph_runner_factory_api.d.ts",
    ],
    deps = [
        ":cross_origin_storage_types",
        ":graph_runner_api",
        ":wasm_module_private",
    ],
)

# Private declarations for the Wasm module
ts_declaration(
    name = "wasm_module_private",
    srcs = ["wasm_module.d.ts"],
    visibility = ["//visibility:private"],
    deps = [":listener_types"],
)

# Internal GraphRunner implementation
ts_library(
    name = "graph_runner_ts",
    srcs = [
        ":graph_runner.ts",
    ],
    allow_unoptimized_namespaces = True,
    deps = [
        ":cross_origin_storage",
        ":cross_origin_storage_types",
        ":graph_runner_api",
        ":graph_runner_factory_api",
        ":listener_types",
        ":platform_utils",
        ":run_script_helper",
        ":wasm_module_private",
    ],
)

ts_library(
    name = "graph_runner_image_lib_ts",
    srcs = [
        ":graph_runner_image_lib.ts",
    ],
    allow_unoptimized_namespaces = True,
    deps = [":graph_runner_ts"],
)

ts_library(
    name = "graph_runner_logging_lib_ts",
    srcs = [
        ":graph_runner_logging_lib.ts",
    ],
    allow_unoptimized_namespaces = True,
    deps = [":graph_runner_ts"],
)

ts_library(
    name = "register_model_resources_graph_service_ts",
    srcs = [
        ":register_model_resources_graph_service.ts",
    ],
    allow_unoptimized_namespaces = True,
    deps = [":graph_runner_ts"],
)

ts_library(
    name = "platform_utils",
    srcs = [
        "platform_utils.ts",
    ],
)

ts_library(
    name = "platform_utils_test_lib",
    testonly = True,
    srcs = [
        "platform_utils.test.ts",
    ],
    deps = [":platform_utils"],
)

mediapipe_ts_template(
    name = "run_script_genrule",
    src = "run_script_helper.ts.template",
    out = "run_script_helper.ts",
)

ts_library(
    name = "run_script_helper",
    srcs = ["run_script_helper.ts"],
)

ts_library(
    name = "run_script_helper_test_lib",
    testonly = True,
    srcs = ["run_script_helper.test.ts"],
    deps = [":run_script_helper"],
)

jasmine_node_test(
    name = "run_script_helper_test",
    srcs = [":run_script_helper_test_lib"],
)

jasmine_node_test(
    name = "platform_utils_test",
    srcs = [
        ":platform_utils_test_lib",
    ],
)

ts_library(
    name = "graph_runner_webgpu_ts",
    srcs = [
        "graph_runner_webgpu.ts",
    ],
    allow_unoptimized_namespaces = True,
    deps = [
        ":graph_runner_ts",
    ],
)

ts_library(
    name = "graph_runner_wasm_file_reference_ts",
    srcs = [
        "graph_runner_wasm_file_reference.ts",
    ],
    allow_unoptimized_namespaces = True,
    deps = [
        ":graph_runner_ts",
    ],
)

ts_library(
    name = "graph_runner_streaming_reader_ts",
    srcs = [
        "graph_runner_streaming_reader.ts",
    ],
    allow_unoptimized_namespaces = True,
    deps = [
        ":graph_runner_ts",
    ],
)

ts_library(
    name = "graph_runner_llm_inference_lib_ts",
    srcs = [
        "graph_runner_llm_inference_lib.ts",
    ],
    allow_unoptimized_namespaces = True,
    deps = [
        ":graph_runner_streaming_reader_ts",
        ":graph_runner_ts",
        "//mediapipe/tasks/web/genai/llm_inference:llm_inference_types",
        "//mediapipe/tasks/web/genai/llm_inference:model_loading_utils",
        "//mediapipe/tasks/web/genai/llm_inference/proto:llm_inference_graph_options_jspb_proto",
        "//mediapipe/tasks/web/genai/llm_inference/proto:sampler_params_jspb_proto",
    ],
)
