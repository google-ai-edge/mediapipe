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

# Experimental Web API and camera demo for the VideoTracker task.

load("//mediapipe/framework/port:build_config.bzl", "ts_library")
load("//mediapipe/tasks/web:build_defs.bzl", "jasmine_node_test")

package(default_visibility = ["//mediapipe/tasks:internal"])

licenses(["notice"])

ts_library(
    name = "video_tracker_types",
    srcs = ["video_tracker_options.ts"],
    deps = [
        "//mediapipe/tasks/web/components/containers:keypoint",
        "//mediapipe/tasks/web/components/containers:rect",
        "//mediapipe/tasks/web/core",
    ],
)

ts_library(
    name = "video_tracker",
    srcs = ["video_tracker.ts"],
    deps = [
        ":video_tracker_types",
        "//mediapipe/tasks/web/core",
        "//mediapipe/tasks/web/core:async_mutex",
        "//mediapipe/tasks/web/core:task_logger",
        "//mediapipe/tasks/web/core:task_logger_factory",
        "//mediapipe/tasks/web/core:webgpu_device",
        "//mediapipe/web/graph_runner:graph_runner_ts",
    ],
)

ts_library(
    name = "video_tracker_test_lib",
    testonly = True,
    srcs = ["video_tracker_test.ts"],
    deps = [":video_tracker"],
)

# Tests the TypeScript API against a fake Wasm module, in NodeJS.
jasmine_node_test(
    name = "video_tracker_test",
    srcs = [":video_tracker_test_lib"],
    tags = ["nomsan"],
)
