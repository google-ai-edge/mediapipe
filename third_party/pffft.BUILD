load("@rules_cc//cc:defs.bzl", "cc_library")

package(default_visibility = ["//visibility:public"])

licenses(["notice"])  # FFTPACKv5 License.

exports_files(["LICENSE.txt"])

config_setting(
    name = "android-armv7",
    constraint_values = [
        "@platforms//os:android",
        "@platforms//cpu:armv7",
    ],
)

cc_library(
    name = "pffft",
    srcs = [
        "src/pffft.c",
        "src/pffft_common.c",
        "src/pffft_priv_impl.h",
        "src/sse2neon.h",
    ] + glob([
        "src/simd/*.h",
    ]),
    hdrs = ["include/pffft/pffft.h"],
    copts = select({
        "@bazel_tools//src/conditions:windows": [
            "/D_USE_MATH_DEFINES",
            "/W0",
        ],
        # pffft uses Neon. With NDK 28 and probably onward, we need to
        # pass the flags below to enable Neon on ARM v7.
        ":android-armv7": [
            "-mfpu=neon",
            "-mfloat-abi=softfp",
        ],
        "//conditions:default": [],
    }),
    defines = ["PFFFT_STATIC_DEFINE"],
    includes = [
        "include",
        "include/pffft",
    ],
    visibility = ["//visibility:public"],
)
