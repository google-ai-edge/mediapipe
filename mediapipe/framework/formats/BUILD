# Copyright 2019 The MediaPipe Authors.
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
#

load("@bazel_skylib//lib:selects.bzl", "selects")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("//mediapipe/framework:mediapipe_register_type.bzl", "mediapipe_register_type")
load("//mediapipe/framework/port:build_config.bzl", "mediapipe_proto_library")

package(
    default_visibility = ["//visibility:public"],
    features = ["-layering_check"],
)

licenses(["notice"])

selects.config_setting_group(
    name = "ios_or_disable_gpu",
    match_any = [
        "//mediapipe/gpu:disable_gpu",
        "//mediapipe:ios",
    ],
)

mediapipe_proto_library(
    name = "detection_proto",
    srcs = ["detection.proto"],
    deps = [":location_data_proto"],
)

mediapipe_register_type(
    base_name = "detection",
    include_headers = ["mediapipe/framework/formats/detection.pb.h"],
    types = [
        "::mediapipe::Detection",
        "::mediapipe::DetectionList",
        "::std::vector<::mediapipe::Detection>",
        "::std::vector<::mediapipe::DetectionList>",
    ],
    deps = [":detection_cc_proto"],
)

mediapipe_proto_library(
    name = "classification_proto",
    srcs = ["classification.proto"],
)

mediapipe_register_type(
    base_name = "classification",
    include_headers = ["mediapipe/framework/formats/classification.pb.h"],
    types = [
        "::mediapipe::Classification",
        "::mediapipe::ClassificationList",
        "::mediapipe::ClassificationListCollection",
        "::std::vector<::mediapipe::Classification>",
        "::std::vector<::mediapipe::ClassificationList>",
    ],
    deps = [":classification_cc_proto"],
)

mediapipe_proto_library(
    name = "image_format_proto",
    srcs = ["image_format.proto"],
)

mediapipe_proto_library(
    name = "matrix_data_proto",
    srcs = ["matrix_data.proto"],
)

mediapipe_proto_library(
    name = "location_data_proto",
    srcs = ["location_data.proto"],
    deps = ["//mediapipe/framework/formats/annotation:rasterization_proto"],
)

mediapipe_proto_library(
    name = "affine_transform_data_proto",
    srcs = ["affine_transform_data.proto"],
)

mediapipe_proto_library(
    name = "time_series_header_proto",
    srcs = ["time_series_header.proto"],
)

mediapipe_proto_library(
    name = "image_file_properties_proto",
    srcs = ["image_file_properties.proto"],
)

cc_library(
    name = "deleting_file",
    srcs = ["deleting_file.cc"],
    hdrs = ["deleting_file.h"],
    deps = [
        "@com_google_absl//absl/log:absl_log",
    ],
)

cc_library(
    name = "matrix",
    srcs = ["matrix.cc"],
    hdrs = ["matrix.h"],
    deps = [
        ":matrix_data_cc_proto",
        "//mediapipe/framework:port",
        "//mediapipe/framework/port:core_proto",
        "//mediapipe/framework/port:logging",
        "//mediapipe/framework/port:ret_check",
        "@com_google_absl//absl/log:absl_check",
        "@eigen//:eigen3",
    ],
)

cc_library(
    name = "ahwb_view",
    hdrs = ["ahwb_view.h"],
    deps = [
        ":hardware_buffer",
        ":shared_fd",
        "//mediapipe/framework:port",
        "//mediapipe/gpu:gpu_buffer_storage",
        "@com_google_absl//absl/status",
    ],
)

cc_library(
    name = "affine_transform",
    srcs = ["affine_transform.cc"],
    hdrs = ["affine_transform.h"],
    deps = [
        ":affine_transform_data_cc_proto",
        "//mediapipe/framework:port",
        "//mediapipe/framework:type_map",
        "//mediapipe/framework/port:point",
    ],
)

cc_library(
    name = "ahwb_gpu_releaser",
    srcs = ["ahwb_gpu_releaser.cc"],
    hdrs = ["ahwb_gpu_releaser.h"],
    visibility = ["//visibility:private"],
    deps = [
        ":hardware_buffer",
        ":tensor_ahwb_usage",
        "//mediapipe/framework:port",
        "//mediapipe/framework/port:ret_check",
        "//mediapipe/gpu:gl_base_hdr",
        "//mediapipe/gpu:gl_context",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/synchronization",
    ],
)

# Real device is required to test GLES31+ and Ahwb:
# bazel build -c dbg --config=android_arm64 --android_ndk_min_sdk_version=33 --config=force_full_protos //mediapipe/framework/formats:ahwb_gpu_releaser_test && \
# adb push bazel-bin/mediapipe/framework/formats/ahwb_gpu_releaser_test /data/local/tmp && \
# adb shell "/data/local/tmp/ahwb_gpu_releaser_test"
cc_test(
    name = "ahwb_gpu_releaser_test",
    srcs = ["ahwb_gpu_releaser_test.cc"],
    deps = [
        ":tensor",
        "//mediapipe/framework/port:gtest",
        "//mediapipe/gpu:gl_context",
        "//mediapipe/gpu:gpu_service",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "hardware_buffer",
    srcs = ["hardware_buffer_android.cc"],
    hdrs = ["hardware_buffer.h"],
    linkopts = select({
        "//conditions:default": [],
        # Option for vendor binaries to avoid linking libandroid.so.
        "//mediapipe/framework:android_no_jni": [],
        "//mediapipe:android": ["-landroid"],
        ":android_link_native_window": [
            "-lnativewindow",  # Provides <android/hardware_buffer.h> to vendor binaries on Android API >= 26.
        ],
    }),
    visibility = [
        "//mediapipe/framework:__pkg__",
        "//mediapipe/gpu:__pkg__",
    ],
    deps = [
        "//mediapipe/framework/port:ret_check",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
    ],
)

cc_library(
    name = "hardware_buffer_pool",
    hdrs = ["hardware_buffer_pool.h"],
    visibility = ["//mediapipe/framework:__pkg__"],
    deps = [
        ":hardware_buffer",
        "//mediapipe/gpu:multi_pool",
        "//mediapipe/gpu:reusable_pool",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
    ],
)

cc_library(
    name = "image_frame",
    srcs = ["image_frame.cc"],
    hdrs = ["image_frame.h"],
    deps = [
        ":image_format_cc_proto",
        "//mediapipe/framework:port",
        "//mediapipe/framework/port:aligned_malloc_and_free",
        "//mediapipe/framework/port:core_proto",
        "//mediapipe/framework/port:integral_types",
        "//mediapipe/framework/port:source_location",
        "//mediapipe/framework/tool:type_util",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ] + select({
        "//conditions:default": [
        ],
        "//mediapipe/framework:disable_rtti_and_exceptions": [],
    }),
)

cc_library(
    name = "image_frame_opencv",
    srcs = ["image_frame_opencv.cc"],
    hdrs = ["image_frame_opencv.h"],
    deps = [
        ":image_format_cc_proto",
        ":image_frame",
        "//mediapipe/framework/port:opencv_core",
        "@com_google_absl//absl/log:absl_check",
    ],
)

config_setting(
    name = "opencv",
    define_values = {
        "use_opencv": "true",
    },
)

config_setting(
    name = "portable_opencv",
    define_values = {
        "use_portable_opencv": "true",
        "use_opencv": "false",
    },
)

cc_library(
    name = "location",
    srcs = ["location.cc"],
    hdrs = ["location.h"],
    deps = [
        ":location_data_cc_proto",
        "//mediapipe/framework:port",
        "//mediapipe/framework:type_map",
        "//mediapipe/framework/formats/annotation:locus_cc_proto",
        "//mediapipe/framework/formats/annotation:rasterization_cc_proto",
        "//mediapipe/framework/port:integral_types",
        "//mediapipe/framework/port:point",
        "//mediapipe/framework/port:rectangle",
        "//mediapipe/framework/port:ret_check",
        "//mediapipe/framework/tool:status_util",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_protobuf//:protobuf",
    ] + select({
        "//conditions:default": [
        ],
        "//mediapipe:android": [],
        "//mediapipe:ios": [],
    }),
    alwayslink = 1,
)

cc_library(
    name = "location_opencv",
    srcs = ["location_opencv.cc"],
    hdrs = ["location_opencv.h"],
    deps = [
        ":location",
        "//mediapipe/framework/formats/annotation:rasterization_cc_proto",
        "//mediapipe/framework/port:opencv_imgproc",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
    ],
    alwayslink = 1,
)

cc_test(
    name = "location_opencv_test",
    srcs = ["location_opencv_test.cc"],
    deps = [
        ":location",
        ":location_opencv",
        "//mediapipe/framework/formats/annotation:rasterization_cc_proto",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/framework/port:opencv_core",
        "//mediapipe/framework/port:rectangle",
    ],
)

cc_library(
    name = "unique_fd",
    srcs = ["unique_fd.cc"],
    hdrs = ["unique_fd.h"],
    deps = [
        "//mediapipe/framework/port:ret_check",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
    ],
)

cc_test(
    name = "unique_fd_test",
    srcs = ["unique_fd_test.cc"],
    deps = [
        ":unique_fd",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/framework/port:status_matchers",
        "//mediapipe/util:fd_test_util",
    ],
)

cc_library(
    name = "shared_fd",
    hdrs = ["shared_fd.h"],
    deps = [
        ":unique_fd",
        "@com_google_absl//absl/status:statusor",
    ],
)

cc_test(
    name = "shared_fd_test",
    srcs = ["shared_fd_test.cc"],
    deps = [
        ":shared_fd",
        ":unique_fd",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/framework/port:status_matchers",
        "//mediapipe/util:fd_test_util",
    ],
)

cc_library(
    name = "video_stream_header",
    hdrs = ["video_stream_header.h"],
    deps = [
        ":image_format_cc_proto",
    ],
)

cc_library(
    name = "yuv_image",
    hdrs = ["yuv_image.h"],
    deps = [
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/types:span",
        "@libyuv",
    ],
)

cc_test(
    name = "image_frame_opencv_test",
    size = "small",
    srcs = ["image_frame_opencv_test.cc"],
    deps = [
        ":image",
        ":image_format_cc_proto",
        ":image_frame",
        ":image_frame_opencv",
        ":image_opencv",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/framework/port:integral_types",
        "//mediapipe/framework/port:logging",
    ],
)

mediapipe_proto_library(
    name = "rect_proto",
    srcs = ["rect.proto"],
)

mediapipe_register_type(
    base_name = "rect",
    include_headers = ["mediapipe/framework/formats/rect.pb.h"],
    types = [
        "::mediapipe::Rect",
        "::mediapipe::NormalizedRect",
        "::std::vector<::mediapipe::Rect>",
        "::std::vector<::mediapipe::NormalizedRect>",
    ],
    deps = [":rect_cc_proto"],
)

mediapipe_proto_library(
    name = "landmark_proto",
    srcs = ["landmark.proto"],
)

mediapipe_register_type(
    base_name = "landmark",
    include_headers = ["mediapipe/framework/formats/landmark.pb.h"],
    types = [
        "::mediapipe::Landmark",
        "::mediapipe::LandmarkList",
        "::mediapipe::LandmarkListCollection",
        "::mediapipe::NormalizedLandmark",
        "::mediapipe::NormalizedLandmarkList",
        "::mediapipe::NormalizedLandmarkListCollection",
        "::std::vector<::mediapipe::Landmark>",
        "::std::vector<::mediapipe::LandmarkList>",
        "::std::vector<::mediapipe::NormalizedLandmark>",
        "::std::vector<::mediapipe::NormalizedLandmarkList>",
    ],
    deps = [":landmark_cc_proto"],
)

cc_library(
    name = "image",
    srcs = ["image.cc"],
    hdrs = ["image.h"],
    copts = select({
        "//mediapipe:ios": [
            "-x objective-c++",
            "-fobjc-arc",  # enable reference-counting
        ],
        "//conditions:default": [],
    }),
    deps = [
        ":image_format_cc_proto",
        ":image_frame",
        "//mediapipe/framework:port",
        "//mediapipe/framework:type_map",
        "//mediapipe/framework/port:logging",
        "//mediapipe/gpu:gpu_buffer",
        "//mediapipe/gpu:gpu_buffer_format",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/synchronization",
    ] + select({
        "//conditions:default": [
            "//mediapipe/gpu:gl_texture_buffer",
        ],
        "ios_or_disable_gpu": [],
    }) + select({
        "//conditions:default": [],
        "//mediapipe:apple": [
            "//mediapipe/objc:CFHolder",
            "//mediapipe/objc:util",
        ],
    }),
)

cc_library(
    name = "image_header_util",
    hdrs = ["image_header_util.h"],
)

cc_test(
    name = "image_header_util_test",
    srcs = ["image_header_util_test.cc"],
    deps = [
        ":image_header_util",
        "//mediapipe/framework/port:gtest_main",
    ],
)

cc_library(
    name = "image_multi_pool",
    srcs = ["image_multi_pool.cc"],
    hdrs = ["image_multi_pool.h"],
    deps = [
        ":image",
        ":image_frame_pool",
        "//mediapipe/framework:port",
        "//mediapipe/framework/port:logging",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/synchronization",
    ] + select({
        "//conditions:default": [
            "//mediapipe/gpu:gl_base",
            "//mediapipe/gpu:gl_texture_buffer",
            "//mediapipe/gpu:gl_texture_buffer_pool",
            "//mediapipe/gpu:gpu_buffer",
        ],
        "//mediapipe:ios": [
            "//mediapipe/gpu:gl_base",
            "//mediapipe/gpu:gpu_buffer",
        ],
        "//mediapipe/gpu:disable_gpu": [],
    }) + select({
        "//conditions:default": [],
        "//mediapipe:apple": [
            "//mediapipe/gpu:pixel_buffer_pool_util",
            "//mediapipe/objc:CFHolder",
        ],
    }),
)

cc_library(
    name = "image_opencv",
    srcs = [
        "image_opencv.cc",
    ],
    hdrs = [
        "image_opencv.h",
    ],
    deps = [
        ":image",
        ":image_format_cc_proto",
        ":image_frame_opencv",
        "//mediapipe/framework/port:logging",
        "//mediapipe/framework/port:opencv_core",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status:statusor",
    ],
)

cc_library(
    name = "image_frame_pool",
    srcs = ["image_frame_pool.cc"],
    hdrs = ["image_frame_pool.h"],
    deps = [
        ":image_frame",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/synchronization",
    ],
)

cc_test(
    name = "image_frame_pool_test",
    size = "small",
    srcs = ["image_frame_pool_test.cc"],
    tags = ["linux"],
    deps = [
        ":image_frame_pool",
        "//mediapipe/framework/port:gtest_main",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
    ],
)

# Used by vendor processes that don't have access to libandroid.so, but want to use AHardwareBuffer.
config_setting(
    name = "android_link_native_window",
    define_values = {
        "MEDIAPIPE_ANDROID_LINK_NATIVE_WINDOW": "1",
        "MEDIAPIPE_NO_JNI": "1",
    },
    values = {"crosstool_top": "//external:android/crosstool"},
    visibility = [
        "//mediapipe/framework:__pkg__",
        "//mediapipe/gpu:__pkg__",
    ],
)

cc_library(
    name = "tensor",
    srcs =
        select({
            "//mediapipe/gpu/webgpu:use_webgpu": [
                "//mediapipe/gpu/webgpu:tensor_webgpu_texture_view.cc",
            ],
            "//conditions:default": [],
        }) + [
            "tensor.cc",
            "tensor_ahwb.cc",
            "tensor_debugstring.cc",
        ],
    hdrs = [
        "tensor.h",
        "//mediapipe/framework/formats/tensor:internal.h",
    ] + select({
        "//mediapipe:apple": ["tensor_mtl_buffer_view.h"],
        "//conditions:default": [],
    }),
    copts = select({
        "//mediapipe:apple": [
            "-x objective-c++",
            "-fobjc-arc",  # enable reference-counting
        ],
        "//conditions:default": [],
    }),
    linkopts = select({
        "//mediapipe:apple": [
            "-framework CoreVideo",
            "-framework MetalKit",
        ],
        "//conditions:default": [],
        # Option for vendor binaries to avoid linking libandroid.so.
        "//mediapipe/framework:android_no_jni": [],
        "//mediapipe/gpu/webgpu:use_webgpu_emscripten": ["-sUSE_WEBGPU=1"],
    }),
    deps = [
        "//mediapipe/framework:memory_manager",
        "//mediapipe/framework:port",
        "//mediapipe/framework/port:aligned_malloc_and_free",
        "//mediapipe/framework/port:ret_check",
        "//mediapipe/gpu/webgpu:webgpu_check",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
    ] + select({
        "//mediapipe/gpu/webgpu:use_webgpu": [
            "//mediapipe/gpu/webgpu:webgpu_service",
            "//mediapipe/gpu/webgpu:webgpu_utils",
        ],
        "//mediapipe:android": [
            ":ahwb_gpu_releaser",
            ":hardware_buffer",
            ":hardware_buffer_pool",
            ":shared_fd",
            ":tensor_ahwb_usage",
            ":unique_fd",
            "//mediapipe/util:sync_wait",
            "@com_google_absl//absl/base:log_severity",
            "@com_google_absl//absl/time",
        ],
        ":android_link_native_window": [
            ":ahwb_gpu_releaser",
            ":hardware_buffer",
            ":hardware_buffer_pool",
            ":tensor_ahwb_usage",
            ":unique_fd",
        ],
        "//conditions:default": [],
    }) + select({
        "//mediapipe/gpu:disable_gpu": [],
        "//conditions:default": [
            "//mediapipe/gpu:gl_base",
            "//mediapipe/gpu:gl_context",
            "//mediapipe/gpu:gpu_buffer_format",
        ],
    }),
)

cc_library(
    name = "tensor_fd_finished_func",
    srcs = ["tensor_fd_finished_func.cc"],
    hdrs = ["tensor_fd_finished_func.h"],
    deps = [
        ":shared_fd",
        ":unique_fd",
        "//mediapipe/util:sync_wait",
        "@com_google_absl//absl/log:absl_log",
        "@com_google_absl//absl/time",
    ],
)

cc_test(
    name = "tensor_test",
    srcs = ["tensor_test.cc"],
    tags = [
        "angle",
        "not_run:arm",
        "requires-gpu-sm90",
    ],
    deps = [
        ":tensor",
        "//mediapipe/framework:memory_manager",
        "//mediapipe/framework:port",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/framework/port:threadpool",
        "//mediapipe/gpu:multi_pool",
    ] + select({
        "//conditions:default": [
            "//mediapipe/gpu:gl_context",
        ],
        "//mediapipe/gpu:disable_gpu": [],
    }),
)

cc_library(
    name = "frame_buffer",
    srcs = ["frame_buffer.cc"],
    hdrs = ["frame_buffer.h"],
    deps = [
        "//mediapipe/framework/port:integral_types",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
    ],
)

mediapipe_proto_library(
    name = "body_rig_proto",
    srcs = ["body_rig.proto"],
)

mediapipe_register_type(
    base_name = "body_rig",
    include_headers = ["mediapipe/framework/formats/body_rig.pb.h"],
    types = [
        "::mediapipe::Joint",
        "::mediapipe::JointList",
        "::std::vector<::mediapipe::JointList>",
    ],
    deps = [":body_rig_cc_proto"],
)

cc_library(
    name = "tensor_ahwb_usage",
    srcs = ["tensor_ahwb_usage.cc"],
    hdrs = ["tensor_ahwb_usage.h"],
    deps = [
        "//mediapipe/framework/port",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/log:absl_log",
    ],
)

cc_library(
    name = "tensor_opencv",
    srcs = ["tensor_opencv.cc"],
    hdrs = ["tensor_opencv.h"],
    deps = [
        ":tensor",
        "//mediapipe/framework/port:opencv_core",
        "//mediapipe/framework/port:ret_check",
        "@com_google_absl//absl/log:absl_check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
    ],
)

cc_library(
    name = "tensor_test_util",
    testonly = True,
    srcs = ["tensor_test_util.cc"],
    hdrs = ["tensor_test_util.h"],
    deps = [
        ":tensor",
        "//mediapipe/framework/port:gtest",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "tensor_opencv_test",
    srcs = ["tensor_opencv_test.cc"],
    deps = [
        ":tensor",
        ":tensor_opencv",
        "//mediapipe/framework/port:gtest_main",
        "//mediapipe/framework/port:opencv_core",
        "@com_google_absl//absl/status",
    ],
)

cc_test(
    name = "tensor_ahwb_usage_test",
    srcs = ["tensor_ahwb_usage_test.cc"],
    deps = [
        ":tensor_ahwb_usage",
        "//mediapipe/framework/port:gtest_main",
    ],
)

cc_test(
    name = "yuv_image_test",
    srcs = ["yuv_image_test.cc"],
    deps = [
        ":yuv_image",
        "//mediapipe/framework/port:gtest_main",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/types:span",
        "@libyuv",
    ],
)

cc_test(
    name = "tensor_debugstring_test",
    srcs = ["tensor_debugstring_test.cc"],
    deps = [
        ":tensor",
        "//mediapipe/framework/port:gtest_main",
    ],
)
