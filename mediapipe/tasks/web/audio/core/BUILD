# This package contains options shared by all MediaPipe Audio Tasks for Web.

load("//mediapipe/framework/port:build_config.bzl", "ts_declaration", "ts_library")

package(default_visibility = ["//mediapipe/tasks:internal"])

ts_declaration(
    name = "transcription_segment",
    srcs = ["transcription_segment.d.ts"],
    visibility = ["//visibility:public"],
)

ts_library(
    name = "audio_task_runner",
    srcs = ["audio_task_runner.ts"],
    deps = [
        "//mediapipe/tasks/web/core",
        "//mediapipe/tasks/web/core:fileset_resolver",
        "//mediapipe/tasks/web/core:fileset_utils",
        "//mediapipe/tasks/web/core:task_runner",
        "//mediapipe/web/graph_runner:graph_runner_ts",
    ],
)
