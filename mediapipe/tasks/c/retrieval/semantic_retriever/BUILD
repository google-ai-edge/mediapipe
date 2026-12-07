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

load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")

licenses(["notice"])

SQLITE_VECTOR_STORE_DEPS = [
    "@com_google_absl//absl/container:flat_hash_map",
    "@com_google_absl//absl/status",
    "@com_google_absl//absl/status:status_macros",
    "@com_google_absl//absl/status:statusor",
    "@com_google_absl//absl/strings",
    "@com_google_absl//absl/types:span",
    "//mediapipe/tasks/c/core:common",
    "//mediapipe/tasks/c/core:mp_status",
    "//mediapipe/tasks/c/core:mp_status_converter",
    "//mediapipe/tasks/cc/retrieval/semantic_retriever:memory_store",
    "//mediapipe/tasks/cc/retrieval/semantic_retriever:sqlite_memory_store",
    "//mediapipe/tasks/cc/retrieval/semantic_retriever/proto:memory_cc_proto",
]

# Lightweight C-only target exposing `sqlite_vector_store.h` as a Clang module
# without pulling in text/image embedder graphs, OpenCV, or TFLite runtimes.
cc_library(
    name = "sqlite_vector_store",
    hdrs = ["sqlite_vector_store.h"],
    visibility = ["//mediapipe/tasks:internal"],
    deps = [
        ":sqlite_vector_store_lib",
        "//mediapipe/tasks/c/core:common",
        "//mediapipe/tasks/c/core:mp_status",
    ],
)

cc_library(
    name = "sqlite_vector_store_lib",
    srcs = ["sqlite_vector_store.cc"],
    hdrs = [
        "sqlite_vector_store.h",
        "sqlite_vector_store_internal.h",
    ],
    deps = SQLITE_VECTOR_STORE_DEPS,
    alwayslink = True,
)

TEXT_CHUNKER_DEPS = [
    "@com_google_absl//absl/status",
    "@com_google_absl//absl/strings",
    "//mediapipe/tasks/c/core:common",
    "//mediapipe/tasks/c/core:mp_status",
    "//mediapipe/tasks/c/core:mp_status_converter",
    "//mediapipe/tasks/cc/text/utils:genai_utils",
]

# Lightweight C-only target exposing `text_chunker.h` as a Clang module without
# pulling in SQLite, text/image embedder graphs, OpenCV, or TFLite runtimes.
cc_library(
    name = "text_chunker",
    hdrs = ["text_chunker.h"],
    visibility = ["//mediapipe/tasks:internal"],
    deps = [
        ":text_chunker_lib",
        "//mediapipe/tasks/c/core:common",
        "//mediapipe/tasks/c/core:mp_status",
    ],
)

cc_library(
    name = "text_chunker_lib",
    srcs = ["text_chunker.cc"],
    hdrs = ["text_chunker.h"],
    deps = TEXT_CHUNKER_DEPS,
    alwayslink = True,
)

SEMANTIC_RETRIEVER_DEPS = [
    ":sqlite_vector_store_lib",
    ":text_chunker_lib",
    "@com_google_absl//absl/container:flat_hash_map",
    "@com_google_absl//absl/log:absl_check",
    "@com_google_absl//absl/status",
    "@com_google_absl//absl/status:status_macros",
    "@com_google_absl//absl/status:statusor",
    "@com_google_absl//absl/strings",
    "//mediapipe/tasks/c/core:base_options",
    "//mediapipe/tasks/c/core:base_options_converter",
    "//mediapipe/tasks/c/core:mp_status",
    "//mediapipe/tasks/c/core:mp_status_converter",
    "//mediapipe/tasks/c/core:common",
    "//mediapipe/tasks/c/retrieval/universal_embedder:universal_embedder_lib",
    "//mediapipe/tasks/c/text/text_embedder:text_embedder_c_lib",
    "//mediapipe/tasks/c/vision/image_embedder:image_embedder_c_lib",
    "//mediapipe/tasks/cc/text/text_embedder",
    "//mediapipe/tasks/cc/vision/image_embedder",
    "//mediapipe/tasks/cc/core:embedding_provider",
    "//mediapipe/tasks/cc/retrieval/semantic_retriever",
    "//mediapipe/tasks/cc/retrieval/semantic_retriever:sqlite_memory_store",
    "//mediapipe/tasks/cc/retrieval/semantic_retriever:text_chunker",
    "//mediapipe/tasks/cc/retrieval/semantic_retriever/proto:memory_cc_proto",
    "//mediapipe/tasks/cc/retrieval/universal_embedder",
]

# C-only target exposing `semantic_retriever.h` as a Clang module.
cc_library(
    name = "semantic_retriever",
    hdrs = ["semantic_retriever.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":semantic_retriever_lib",
        ":sqlite_vector_store",
        ":text_chunker",
        "//mediapipe/tasks/c/core:base_options",
        "//mediapipe/tasks/c/core:common",
        "//mediapipe/tasks/c/core:mp_status",
        "//mediapipe/tasks/c/retrieval/universal_embedder",
        "//mediapipe/tasks/c/text/text_embedder:text_embedder_c_lib",
        "//mediapipe/tasks/c/vision/image_embedder:image_embedder_c_lib",
    ],
)

cc_library(
    name = "semantic_retriever_lib",
    srcs = ["semantic_retriever.cc"],
    hdrs = ["semantic_retriever.h"],
    visibility = ["//visibility:public"],
    deps = SEMANTIC_RETRIEVER_DEPS,
    alwayslink = True,
)
