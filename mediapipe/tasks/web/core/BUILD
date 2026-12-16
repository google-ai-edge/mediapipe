# This package contains options shared by all MediaPipe Tasks for Web.

load("//mediapipe/framework/port:build_config.bzl", "ts_declaration", "ts_library")
load("//mediapipe/tasks/web:build_defs.bzl", "jasmine_node_test", "mediapipe_ts_template")

package(default_visibility = ["//mediapipe/tasks:internal"])

ts_declaration(
    name = "core",
    srcs = [
        "embedding_provider.d.ts",
        "task_runner_options.d.ts",
        "wasm_fileset.d.ts",
    ],
    deps = ["//mediapipe/web/graph_runner:cross_origin_storage_types"],
)

ts_library(
    name = "async_mutex",
    srcs = ["async_mutex.ts"],
)

ts_library(
    name = "async_mutex_test_lib",
    testonly = True,
    srcs = ["async_mutex_test.ts"],
    deps = [":async_mutex"],
)

jasmine_node_test(
    name = "async_mutex_test",
    srcs = [":async_mutex_test_lib"],
)

ts_library(
    name = "webgpu_device",
    srcs = ["webgpu_device.ts"],
    deps = [
        "//mediapipe/web/graph_runner:graph_runner_ts",
    ],
)

ts_library(
    name = "webgpu_device_test_lib",
    testonly = True,
    srcs = ["webgpu_device_test.ts"],
    deps = [
        ":webgpu_device",
        "//mediapipe/web/graph_runner:graph_runner_ts",
    ],
)

jasmine_node_test(
    name = "webgpu_device_test",
    srcs = [":webgpu_device_test_lib"],
)

ts_library(
    name = "task_logger",
    srcs = ["task_logger.ts"],
)

genrule(
    name = "task_logger_factory_gen",
    outs = ["task_logger_factory.ts"],
    cmd = select({
        "//conditions:default": """
            echo "import {DummyTaskLogger} from './task_logger';" > $@
            echo "export function createTasksLogger(" >> $@
            echo "  taskName: string," >> $@
            echo "  runningMode: string," >> $@
            echo "  apiKey?: string," >> $@
            echo "): DummyTaskLogger { return new DummyTaskLogger(); }" >> $@
        """,
    }),
)

ts_library(
    name = "task_logger_factory",
    srcs = ["task_logger_factory.ts"],
    deps = [
        ":task_logger",
    ],
)

ts_library(
    name = "task_runner",
    srcs = ["task_runner.ts"],
    deps = [
        ":core",
        ":task_logger",
        ":task_logger_factory",
        "//mediapipe/calculators/tensor:inference_calculator_jspb_proto",
        "//mediapipe/framework:calculator_jspb_proto",
        "//mediapipe/tasks/cc/core/proto:acceleration_jspb_proto",
        "//mediapipe/tasks/cc/core/proto:base_options_jspb_proto",
        "//mediapipe/tasks/cc/core/proto:external_file_jspb_proto",
        "//mediapipe/tasks/web/genai/llm_inference:model_loading_utils",
        "//mediapipe/web/graph_runner:cross_origin_storage",
        "//mediapipe/web/graph_runner:graph_runner_logging_lib_ts",
        "//mediapipe/web/graph_runner:graph_runner_ts",
        "//mediapipe/web/graph_runner:register_model_resources_graph_service_ts",
    ],
)

mediapipe_ts_template(
    name = "fileset_resolver_genrule",
    src = "fileset_resolver.ts.template",
    out = "fileset_resolver.ts",
)

ts_library(
    name = "fileset_resolver",
    srcs = ["fileset_resolver.ts"],
    visibility = ["//visibility:public"],
    deps = [":core"],
)

ts_library(
    name = "fileset_utils",
    srcs = ["fileset_utils.ts"],
    deps = [
        ":core",
    ],
)

ts_library(
    name = "fileset_utils_test_lib",
    testonly = True,
    srcs = ["fileset_utils_test.ts"],
    deps = [
        ":core",
        ":fileset_utils",
    ],
)

jasmine_node_test(
    name = "fileset_utils_test",
    srcs = [":fileset_utils_test_lib"],
)

ts_library(
    name = "task_runner_test_utils",
    testonly = True,
    srcs = [
        "task_runner_test_utils.ts",
    ],
    deps = [
        "//mediapipe/framework:calculator_jspb_proto",
        "//mediapipe/web/graph_runner:graph_runner_ts",
        "//mediapipe/web/graph_runner:register_model_resources_graph_service_ts",
    ],
)

ts_library(
    name = "task_runner_test_lib",
    testonly = True,
    srcs = [
        "task_runner_test.ts",
    ],
    deps = [
        ":core",
        ":fileset_resolver",
        ":task_runner",
        ":task_runner_test_utils",
        "//mediapipe/calculators/tensor:inference_calculator_jspb_proto",
        "//mediapipe/gpu:gpu_origin_jspb_proto",
        "//mediapipe/tasks/cc/core/proto:base_options_jspb_proto",
        "//mediapipe/web/graph_runner:graph_runner_ts",
    ],
)

jasmine_node_test(
    name = "task_runner_test",
    srcs = [":task_runner_test_lib"],
)

ts_declaration(
    name = "classifier_options",
    srcs = ["classifier_options.d.ts"],
    deps = [":core"],
)

ts_declaration(
    name = "embedder_options",
    srcs = ["embedder_options.d.ts"],
    deps = [":core"],
)
