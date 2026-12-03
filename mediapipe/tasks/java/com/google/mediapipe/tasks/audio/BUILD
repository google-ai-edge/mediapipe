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

load("//mediapipe/tasks/java/com/google/mediapipe/tasks:mediapipe_tasks_aar.bzl", "mediapipe_build_aar_with_jni", "mediapipe_jni_binary")

licenses(["notice"])

package(default_visibility = ["//visibility:public"])

android_library(
    name = "core",
    srcs = glob(["core/*.java"]),
    deps = [
        "//mediapipe/java/com/google/mediapipe/framework:android_framework_no_mff",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers:audiodata",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/core",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/core:libmediapipe_tasks_jni_lib",
        "@maven//:com_google_guava_guava",
    ],
)

android_library(
    name = "core_java",
    srcs = glob(["core/*.java"]),
    deps = [
        "//mediapipe/java/com/google/mediapipe/framework:android_framework_no_mff",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers:audiodata",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/core:core_java",
        "@maven//:com_google_guava_guava",
    ],
)

android_library(
    name = "audioseparator_java",
    srcs = [
        "audioseparator/AudioSeparator.java",
        "audioseparator/AudioSeparatorResult.java",
        "audioseparator/AudioSeparatorTaskOptions.java",
        "audioseparator/SemanticAudioTrack.java",
    ],
    deps = [
        ":core_java",
        "//java/com/google/android/gmscore/integ/client/tasks",
        "//mediapipe/calculators/tensor:inference_calculator_java_proto_lite",
        "//mediapipe/java/com/google/mediapipe/framework:android_framework_no_mff",
        "//mediapipe/tasks/cc/audio/audio_separator/proto:audio_separator_graph_options_java_proto_lite",
        "//mediapipe/tasks/cc/core/proto:base_options_java_proto_lite",
        "//mediapipe/tasks/cc/core/proto:external_file_java_proto_lite",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers:audiodata",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers:category",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/core:core_java",
        "//third_party:autovalue",
        "@maven//:androidx_annotation_annotation",
        "@maven//:com_google_guava_guava",
    ],
)

# The native library of all MediaPipe audio tasks.

android_library(
    name = "audioclassifier",
    srcs = [
        "audioclassifier/AudioClassifier.java",
        "audioclassifier/AudioClassifierResult.java",
    ],
    manifest = "audioclassifier/AndroidManifest.xml",
    deps = [
        ":core",
        "//mediapipe/framework:calculator_options_java_proto_lite",
        "//mediapipe/java/com/google/mediapipe/framework:android_framework",
        "//mediapipe/tasks/cc/audio/audio_classifier/proto:audio_classifier_graph_options_java_proto_lite",
        "//mediapipe/tasks/cc/components/containers/proto:classifications_java_proto_lite",
        "//mediapipe/tasks/cc/components/processors/proto:classifier_options_java_proto_lite",
        "//mediapipe/tasks/cc/core/proto:base_options_java_proto_lite",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers:audiodata",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers:classificationresult",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/core",
        "//third_party:autovalue",
        "@maven//:com_google_guava_guava",
    ],
)

mediapipe_jni_binary(
    name = "mediapipe_tasks_audio_jni",
    uses_explicit_exports = False,
    version_script = "//mediapipe/tasks/java:audio_version_script.lds",
    deps = [],
)

android_library(
    name = "audiotranscriber_no_native",
    srcs = [
        "audiotranscriber/AudioTranscriber.java",
        "audiotranscriber/AudioTranscriberResult.java",
    ],
    exports_manifest = 1,
    manifest = "audiotranscriber/AndroidManifest.xml",
    visibility = ["//visibility:public"],
    deps = [
        "//mediapipe/tasks/cc/core/proto:base_options_java_proto_lite",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/core:core_java",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/core:jni_config_stub",
        "//third_party:autovalue",
        "@maven//:androidx_annotation_annotation",
        "@maven//:com_google_guava_guava",
    ],
)

android_library(
    name = "audiotranscriber",
    visibility = ["//visibility:public"],
    exports = [
        ":audiotranscriber_no_native",
        ":libmediapipe_tasks_audio_jni_lib",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/core:jni_config_default",
    ],
)

android_library(
    name = "tasks_audio_aar_library",
    srcs = glob(
        ["**/*.java"],
    ),
    manifest = "AndroidManifest.xml",
    exports = [
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/audio/texttospeech:texttospeech_kt",
    ],
    deps = [
        ":libmediapipe_tasks_audio_jni_lib",
        "//mediapipe/calculators/tensor:inference_calculator_java_proto_lite",
        "//mediapipe/framework:calculator_options_java_proto_lite",
        "//mediapipe/java/com/google/mediapipe/framework:android_framework_no_mff",
        "//mediapipe/tasks/cc/audio/audio_classifier/proto:audio_classifier_graph_options_java_proto_lite",
        "//mediapipe/tasks/cc/components/containers/proto:classifications_java_proto_lite",
        "//mediapipe/tasks/cc/components/processors/proto:classifier_options_java_proto_lite",
        "//mediapipe/tasks/cc/core/proto:acceleration_java_proto_lite",
        "//mediapipe/tasks/cc/core/proto:base_options_java_proto_lite",
        "//mediapipe/tasks/cc/core/proto:external_file_java_proto_lite",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers:audiodata",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers:classificationresult",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/core:core_java",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/core:jni_config_default",
        "//third_party:autovalue",
        "@maven//:androidx_annotation_annotation",
        "@maven//:com_google_guava_guava",
    ],
)

mediapipe_build_aar_with_jni(
    name = "tasks_audio",
    android_library = ":tasks_audio_aar_library",
    extra_classes_jars = ["//mediapipe/tasks/java/com/google/mediapipe/tasks/audio/texttospeech:texttospeech_kt_kt.jar"],
)
