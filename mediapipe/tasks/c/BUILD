# Copyright 2025 The MediaPipe Authors.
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
load(
    ":mediapipe_tasks_c_shared_library.bzl",
    "mediapipe_tasks_c_exported_symbols",
    "mediapipe_tasks_c_shared_library",
)

package(default_visibility = ["//mediapipe/tasks:internal"])

licenses(["notice"])

exports_files([
    "mediapipe_tasks_audio_version_script.lds",
    "mediapipe_tasks_c_version_script.lds",
    "mediapipe_tasks_decision_version_script.lds",
    "mediapipe_tasks_retrieval_version_script.lds",
    "mediapipe_tasks_text_version_script.lds",
    "mediapipe_tasks_vision_version_script.lds",
])

config_setting(
    name = "linux_x86_64",
    constraint_values = [
        "@platforms//os:linux",
        "@platforms//cpu:x86_64",
    ],
    visibility = ["//mediapipe/tasks:internal"],
)

config_setting(
    name = "linux_arm64",
    constraint_values = [
        "@platforms//os:linux",
        "@platforms//cpu:aarch64",
    ],
    visibility = ["//mediapipe/tasks:internal"],
)

# C API libraries that are part of every domain library.
MEDIAPIPE_TASKS_C_CORE_DEPS = [
    "//mediapipe/tasks/c/core:common",
    "//mediapipe/tasks/c/core:mp_logging_c_lib",
] + select({
    "//conditions:default": [],
})

# Flatbuffer C API used by the Python metadata writers of Model Maker. Only part
# of the monolithic library; the per-domain libraries don't need it.
MEDIAPIPE_TASKS_C_MODEL_MAKER_DEPS = [
    "//mediapipe/tasks/c/metadata:flatbuffer_api_c_lib",
]

MEDIAPIPE_TASKS_C_VISION_DEPS = [
    "//mediapipe/tasks/c/vision/core:image",
    "//mediapipe/tasks/c/vision/face_detector:face_detector_c_lib",
    "//mediapipe/tasks/c/vision/face_landmarker:face_landmarker_c_lib",
    "//mediapipe/tasks/c/vision/gesture_recognizer:gesture_recognizer_c_lib",
    "//mediapipe/tasks/c/vision/hand_landmarker:hand_landmarker_c_lib",
    "//mediapipe/tasks/c/vision/holistic_landmarker:holistic_landmarker_c_lib",
    "//mediapipe/tasks/c/vision/image_classifier:image_classifier_c_lib",
    "//mediapipe/tasks/c/vision/image_embedder:image_embedder_c_lib",
    "//mediapipe/tasks/c/vision/image_segmenter:image_segmenter_c_lib",
    "//mediapipe/tasks/c/vision/interactive_segmenter:interactive_segmenter_hdr",
    "//mediapipe/tasks/c/vision/mask_tracker:mask_tracker_hdr",
    "//mediapipe/tasks/c/vision/object_detector:object_detector_c_lib",
    "//mediapipe/tasks/c/vision/pose_landmarker:pose_landmarker_c_lib",
]

MEDIAPIPE_TASKS_C_TEXT_DEPS = [
    "//mediapipe/tasks/c/text/language_detector:language_detector_c_lib",
    "//mediapipe/tasks/c/text/text_classifier:text_classifier_c_lib",
    "//mediapipe/tasks/c/text/text_embedder:text_embedder_c_lib",
    "//mediapipe/tasks/c/text/text_proofreader:text_proofreader_c_lib",
    "//mediapipe/tasks/c/text/text_summarizer:text_summarizer_c_lib",
]

MEDIAPIPE_TASKS_C_AUDIO_DEPS = [
    "//mediapipe/tasks/c/audio/audio_classifier:audio_classifier_c_lib",
    "//mediapipe/tasks/c/audio/audio_embedder:audio_embedder_c_lib",
    "//mediapipe/tasks/c/audio/audio_transcriber:audio_transcriber_hdr",
    "//mediapipe/tasks/c/audio/text_to_speech:text_to_speech_hdr",
] + select({
    "//mediapipe/tasks:build_for_3p": [],
    "//conditions:default": [
    ],
})

MEDIAPIPE_TASKS_C_DECISION_DEPS = [
    "//mediapipe/tasks/c/decision/decision_maker",
]

MEDIAPIPE_TASKS_C_RETRIEVAL_DEPS = [
    "//mediapipe/tasks/c/retrieval/semantic_retriever:semantic_retriever_lib",
    "//mediapipe/tasks/c/retrieval/universal_embedder:universal_embedder_lib",
]

# Dependencies of the standalone retrieval library that are already provided by
# another domain in the monolithic library: the universal embedder consumes
# MpImage handles, so the standalone library carries its own copy of the image
# C API, and the sqlite vector/memory stores only depend on the sqlite headers
# and expect the final binary to provide the implementation.
MEDIAPIPE_TASKS_C_RETRIEVAL_BORROWED_DEPS = [
    "//mediapipe/tasks/c/vision/core:image",
]

# Per-domain shared libraries. Each library is self-contained and exports only
# the `Mp*` symbols of its domain (plus the core symbols), so that an
# application can load any subset of them. Handles (e.g. MpImage) must not be
# shared across libraries.
#
# Desktop / Android (see release/build_locally.sh for the full flag sets):
#   bazel build -c opt --define MEDIAPIPE_DISABLE_GPU=1 \
#     //mediapipe/tasks/c:mediapipe_tasks_vision_lib
# iOS (device + simulator xcframework):
#   bazel build --config=ios -c opt --apple_generate_dsym=false \
#     //mediapipe/tasks/c:MediaPipeTasksVisionC
mediapipe_tasks_c_shared_library(
    name = "mediapipe_tasks_vision",
    framework_bundle_id = "com.google.mediapipe.tasks.c.vision",
    framework_name = "MediaPipeTasksVisionC",
    version_script = ":mediapipe_tasks_vision_version_script.lds",
    visibility = ["//visibility:public"],
    deps = MEDIAPIPE_TASKS_C_CORE_DEPS +
           MEDIAPIPE_TASKS_C_VISION_DEPS,
)

mediapipe_tasks_c_shared_library(
    name = "mediapipe_tasks_text",
    framework_bundle_id = "com.google.mediapipe.tasks.c.text",
    framework_name = "MediaPipeTasksTextC",
    version_script = ":mediapipe_tasks_text_version_script.lds",
    visibility = ["//visibility:public"],
    deps = MEDIAPIPE_TASKS_C_CORE_DEPS + MEDIAPIPE_TASKS_C_TEXT_DEPS,
)

mediapipe_tasks_c_shared_library(
    name = "mediapipe_tasks_audio",
    framework_bundle_id = "com.google.mediapipe.tasks.c.audio",
    framework_name = "MediaPipeTasksAudioC",
    version_script = ":mediapipe_tasks_audio_version_script.lds",
    visibility = ["//visibility:public"],
    deps = MEDIAPIPE_TASKS_C_CORE_DEPS + MEDIAPIPE_TASKS_C_AUDIO_DEPS,
)

mediapipe_tasks_c_shared_library(
    name = "mediapipe_tasks_decision",
    framework_bundle_id = "com.google.mediapipe.tasks.c.decision",
    framework_name = "MediaPipeTasksDecisionC",
    version_script = ":mediapipe_tasks_decision_version_script.lds",
    visibility = ["//visibility:public"],
    deps = MEDIAPIPE_TASKS_C_CORE_DEPS + MEDIAPIPE_TASKS_C_DECISION_DEPS,
)

mediapipe_tasks_c_shared_library(
    name = "mediapipe_tasks_retrieval",
    framework_bundle_id = "com.google.mediapipe.tasks.c.retrieval",
    framework_name = "MediaPipeTasksRetrievalC",
    version_script = ":mediapipe_tasks_retrieval_version_script.lds",
    visibility = ["//visibility:public"],
    deps = MEDIAPIPE_TASKS_C_CORE_DEPS +
           MEDIAPIPE_TASKS_C_RETRIEVAL_DEPS +
           MEDIAPIPE_TASKS_C_RETRIEVAL_BORROWED_DEPS,
)

# Exported symbol list for macOS monolithic Python shared library, derived
# directly from the GNU ld version script.
mediapipe_tasks_c_exported_symbols(
    name = "mediapipe_source_exported_symbols",
    version_script = ":mediapipe_tasks_c_version_script.lds",
)

# Monolithic library containing all domains. Used by the Python package.
#
# bazel build -c opt --define MEDIAPIPE_DISABLE_GPU=1 \
# //mediapipe/tasks/c:libmediapipe.so
cc_binary(
    name = "mediapipe_source",
    additional_linker_inputs = [
        ":mediapipe_tasks_c_version_script.lds",
        ":mediapipe_source_exported_symbols",
    ],
    features = ["-legacy_whole_archive"] + select({
        # Disable ThinLTO on Linux shared libs: ThinLTO indexing resolves
        # libc++abi / libunwind symbols against build-time SwiftShader
        # libEGL/libGLESv2 instead of statically linking libc++abi,
        # leaving undefined `_ZTVN10__cxxabiv1*` / `__cxa_*` symbols against
        # system libEGL.so.1 at runtime.
        "@platforms//os:linux": ["-thin_lto"],
        "//conditions:default": [],
    }),
    linkopts = select({
        "@platforms//os:linux": [
            "-Wl,-soname=libmediapipe.so",
            "-Wl,--version-script=$(execpath :mediapipe_tasks_c_version_script.lds)",
            "-Wl,--gc-sections",
            "-Wl,--as-needed",
        ],
        "@platforms//os:osx": [
            "-Wl,-install_name,@rpath/libmediapipe.dylib",
            "-Wl,-exported_symbols_list,$(execpath :mediapipe_source_exported_symbols)",
            "-Wl,-dead_strip",
            "-Wl,-dead_strip_dylibs",
            "-Wl,-x",
            "-Wl,-headerpad_max_install_names",
        ],
        "@platforms//os:windows": [
            "/OPT:REF",
            "/OPT:ICF",
        ],
        "//conditions:default": [],
    }) + select({
        ":linux_x86_64": [
            "-Wl,-z,max-page-size=4096",
        ],
        ":linux_arm64": [
            "-Wl,-z,max-page-size=65536",
        ],
        "//conditions:default": [],
    }),
    linkshared = True,
    linkstatic = True,
    stamp = 0,
    tags = [
        "manual",
        "nobuilder",
        "notap",
    ],
    deps = MEDIAPIPE_TASKS_C_CORE_DEPS +
           MEDIAPIPE_TASKS_C_MODEL_MAKER_DEPS +
           MEDIAPIPE_TASKS_C_AUDIO_DEPS +
           MEDIAPIPE_TASKS_C_RETRIEVAL_DEPS +
           MEDIAPIPE_TASKS_C_TEXT_DEPS +
           MEDIAPIPE_TASKS_C_VISION_DEPS + [
    ],
)

# Genrule to provide a consistent libmediapipe.so output in bazel-bin.
# buildifier: disable=constant-glob
genrule(
    name = "mediapipe_linux",
    srcs = glob(["prebuilts/manylinux/libmediapipe.so"]) or [":mediapipe_source"],
    outs = ["libmediapipe.so"],
    cmd = "cp $< $@",
)

# buildifier: disable=constant-glob
genrule(
    name = "mediapipe_windows",
    srcs = glob(["prebuilts/windows_x86_64/libmediapipe.dll"]) or [":mediapipe_source"],
    outs = ["libmediapipe.dll"],
    cmd = "cp $< $@",
)

# buildifier: disable=constant-glob
genrule(
    name = "mediapipe_macos",
    srcs = glob(["prebuilts/darwin_arm64/libmediapipe.dylib"]) or [":mediapipe_source"],
    outs = ["libmediapipe.dylib"],
    cmd = "cp $< $@",
)

alias(
    name = "libmediapipe",
    actual = select({
        "@platforms//os:windows": ":libmediapipe.dll",
        "@platforms//os:osx": ":libmediapipe.dylib",
        "//conditions:default": ":libmediapipe.so",
    }),
    visibility = ["//visibility:public"],
)
