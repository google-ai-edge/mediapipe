load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("//mediapipe/framework/port:build_config.bzl", "ts_declaration", "ts_library")

package(default_visibility = ["//mediapipe/tasks:internal"])

licenses(["notice"])

ts_library(
    name = "text_summarizer",
    srcs = ["text_summarizer.ts"],
    visibility = ["//visibility:public"],
    deps = [
        ":text_summarizer_types",
        "//mediapipe/tasks/cc/core/proto:base_options_jspb_proto",
        "//mediapipe/tasks/web/core",
        "//mediapipe/tasks/web/core:fileset_resolver",
        "//mediapipe/tasks/web/core:fileset_utils",
        "//mediapipe/tasks/web/core:task_runner",
        "//mediapipe/web/graph_runner:graph_runner_ts",
    ],
)

ts_declaration(
    name = "text_summarizer_types",
    srcs = [
        "text_summarizer_options.d.ts",
        "text_summarizer_result.d.ts",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "//mediapipe/tasks/web/core",
    ],
)
