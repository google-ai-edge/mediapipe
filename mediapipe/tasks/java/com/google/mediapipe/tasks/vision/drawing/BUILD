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

# Decoupled, lightweight native Android drawing utilities for MediaPipe Vision Tasks
# (MaskTracker, ImageSegmenter, InteractiveSegmenter, PoseLandmarker, etc.).
# Intentionally carries zero native (.so) or C++ task runtime dependencies.

load("@rules_kotlin//kotlin:android.bzl", "kt_android_library")  # Rewritten to @rules_kotlin by copybara.

licenses(["notice"])

package(default_visibility = ["//visibility:public"])

kt_android_library(
    name = "drawing_utils",
    srcs = [
        "DrawingUtils.kt",
        "GlMaskOverlayRenderer.kt",
    ],
    manifest = "AndroidManifest.xml",
    deps = [
        "//mediapipe/java/com/google/mediapipe/framework/image",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers:connection",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers:normalized_landmark",
        "@maven//:androidx_annotation_annotation",
    ],
)
