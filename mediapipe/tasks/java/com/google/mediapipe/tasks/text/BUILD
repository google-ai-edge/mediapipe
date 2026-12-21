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
    name = "textclassifier",
    srcs = [
        "textclassifier/TextClassifier.java",
        "textclassifier/TextClassifierResult.java",
    ],
    manifest = "textclassifier/AndroidManifest.xml",
    deps = [
        "//mediapipe/framework:calculator_options_java_proto_lite",
        "//mediapipe/java/com/google/mediapipe/framework:android_framework",
        "//mediapipe/tasks/cc/components/containers/proto:classifications_java_proto_lite",
        "//mediapipe/tasks/cc/components/processors/proto:classifier_options_java_proto_lite",
        "//mediapipe/tasks/cc/core/proto:base_options_java_proto_lite",
        "//mediapipe/tasks/cc/text/text_classifier/proto:text_classifier_graph_options_java_proto_lite",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers:classificationresult",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/core",
        "//third_party:autovalue",
        "@maven//:com_google_guava_guava",
    ],
)

android_library(
    name = "textembedder",
    srcs = [
        "textembedder/TextEmbedder.java",
        "textembedder/TextEmbedderExecutor.java",
        "textembedder/TextEmbedderGraphExecutorImpl.java",
        "textembedder/TextEmbedderLiteRtLmExecutorImpl.java",
        "textembedder/TextEmbedderResult.java",
    ],
    manifest = "textembedder/AndroidManifest.xml",
    deps = [
        "//mediapipe/calculators/tensor:inference_calculator_java_proto_lite",
        "//mediapipe/framework:calculator_options_java_proto_lite",
        "//mediapipe/java/com/google/mediapipe/framework:android_framework",
        "//mediapipe/tasks/cc/components/containers/proto:embeddings_java_proto_lite",
        "//mediapipe/tasks/cc/components/processors/proto:embedder_options_java_proto_lite",
        "//mediapipe/tasks/cc/core/proto:base_options_java_proto_lite",
        "//mediapipe/tasks/cc/core/proto:external_file_java_proto_lite",
        "//mediapipe/tasks/cc/text/text_embedder/proto:text_embedder_graph_options_java_proto_lite",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers:embedding",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers:embeddingresult",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/components/utils:cosinesimilarity",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/core:core_java",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/core:libmediapipe_tasks_jni_lib",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/core:logging",
        "//third_party:autovalue",
        "@litert_lm//kotlin/java/com/google/ai/edge/litertlm:litertlm-android",
        "@maven//:androidx_annotation_annotation",
        "@maven//:com_google_guava_guava",
    ],
)

android_library(
    name = "languagedetector",
    srcs = [
        "languagedetector/LanguageDetector.java",
        "languagedetector/LanguageDetectorResult.java",
        "languagedetector/LanguagePrediction.java",
    ],
    manifest = "textembedder/AndroidManifest.xml",
    deps = [
        "//mediapipe/framework:calculator_options_java_proto_lite",
        "//mediapipe/java/com/google/mediapipe/framework:android_framework",
        "//mediapipe/tasks/cc/components/containers/proto:classifications_java_proto_lite",
        "//mediapipe/tasks/cc/components/processors/proto:classifier_options_java_proto_lite",
        "//mediapipe/tasks/cc/core/proto:base_options_java_proto_lite",
        "//mediapipe/tasks/cc/text/text_classifier/proto:text_classifier_graph_options_java_proto_lite",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers:category",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers:classificationresult",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers:classifications",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/core",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/core:libmediapipe_tasks_jni_lib",
        "//third_party:autovalue",
        "@maven//:com_google_guava_guava",
    ],
)

android_library(
    name = "tasks_text_aar_library",
    srcs = glob(["**/*.java"]),
    manifest = "AndroidManifest.xml",
    deps = [
        ":libmediapipe_tasks_textgenai_jni_lib",
        "//mediapipe/calculators/tensor:inference_calculator_java_proto_lite",
        "//mediapipe/framework:calculator_options_java_proto_lite",
        "//mediapipe/java/com/google/mediapipe/framework:android_framework_no_mff",
        "//mediapipe/tasks/cc/components/containers/proto:classifications_java_proto_lite",
        "//mediapipe/tasks/cc/components/containers/proto:embeddings_java_proto_lite",
        "//mediapipe/tasks/cc/components/processors/proto:classifier_options_java_proto_lite",
        "//mediapipe/tasks/cc/components/processors/proto:embedder_options_java_proto_lite",
        "//mediapipe/tasks/cc/core/proto:base_options_java_proto_lite",
        "//mediapipe/tasks/cc/core/proto:external_file_java_proto_lite",
        "//mediapipe/tasks/cc/text/text_classifier/proto:text_classifier_graph_options_java_proto_lite",
        "//mediapipe/tasks/cc/text/text_embedder/proto:text_embedder_graph_options_java_proto_lite",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers:category",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers:classificationresult",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers:classifications",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers:embedding",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/components/containers:embeddingresult",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/components/utils:cosinesimilarity",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/core:core_java",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/core:logging",
        "//third_party:autovalue",
        "@litert_lm//kotlin/java/com/google/ai/edge/litertlm:litertlm-android",
        "@maven//:androidx_annotation_annotation",
        "@maven//:com_google_guava_guava",
    ],
)

mediapipe_build_aar_with_jni(
    name = "tasks_text",
    android_library = ":tasks_text_aar_library",
    # `liblitertlm_jni.so` is provided by `com.google.ai.edge.litertlm:litertlm-android`
    # declared in the Maven POM; excluding it avoids duplicate `.so` conflicts.
    excluded_jni_libs = ["liblitertlm_jni.so"],
)

mediapipe_jni_binary(
    name = "mediapipe_tasks_textgenai_jni",
    uses_explicit_exports = False,
    version_script = "//mediapipe/tasks/java:textgenai_version_script.lds",
    deps = [
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/text/textproofreader/jni:text_proofreader_jni_lib",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/text/textsummarizer/jni:text_summarizer_jni_lib",
    ] + select({
        "//mediapipe:android": [
        ],
        "//conditions:default": [],
    }),
)

android_library(
    name = "textsummarizer",
    srcs = [
        "textsummarizer/TextSummarizer.java",
        "textsummarizer/TextSummarizerResult.java",
        "textsummarizer/TextSummarizerStreamingResult.java",
    ],
    manifest = "textsummarizer/AndroidManifest.xml",
    deps = [
        ":libmediapipe_tasks_textgenai_jni_lib",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/core",
        "//third_party:autovalue",
        "@maven//:com_google_guava_guava",
    ],
)

android_library(
    name = "textproofreader",
    srcs = [
        "textproofreader/TextProofreader.java",
        "textproofreader/TextProofreaderResult.java",
        "textproofreader/TextProofreaderStreamingResult.java",
    ],
    manifest = "textproofreader/AndroidManifest.xml",
    deps = [
        ":libmediapipe_tasks_textgenai_jni_lib",
        "//mediapipe/tasks/java/com/google/mediapipe/tasks/core",
        "//third_party:autovalue",
        "@maven//:com_google_guava_guava",
    ],
)
