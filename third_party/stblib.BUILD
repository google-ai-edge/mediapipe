# Description:
#   Single-file C++ image decoding and encoding libraries

package(
    default_visibility = ["//visibility:public"],
)

exports_files([
    "stb_image.h",
    "stb_image_write.h",
    "stb_image_resize2.h",
])

licenses(["notice"])  # MIT license

COPTS = select({
    "@platforms//os:windows": [],
    "//conditions:default": [
        "-Wno-unused-function",
        "$(STACK_FRAME_UNLIMITED)",
    ],
})

# MediaPipe only loads JPEG/PNG/BMP/TGA via stbi_load(); strip the remaining
# decoders (GIF, HDR, PIC, PNM, PSD) to reduce attack surface and remove known
# memory-corruption issues.
STBI_DISABLED_DECODERS = [
    "-DSTBI_NO_GIF",
    "-DSTBI_NO_HDR",
    "-DSTBI_NO_PIC",
    "-DSTBI_NO_PNM",
    "-DSTBI_NO_PSD",
]

cc_library(
    name = "stb_image",
    srcs = ["stb_image.c"],
    hdrs = ["stb_image.h"],
    copts = COPTS + STBI_DISABLED_DECODERS,
    includes = ["."],
)

cc_library(
    name = "stb_image_write",
    srcs = ["stb_image_write.c"],
    hdrs = ["stb_image_write.h"],
    copts = COPTS,
    includes = ["."],
)

cc_library(
    name = "stb_image_resize",
    srcs = ["stb_image_resize.c"],
    hdrs = ["stb_image_resize2.h"],
    copts = COPTS,
    includes = ["."],
)

cc_library(
    name = "stblib",
    visibility = ["//visibility:public"],
    deps = [
        ":stb_image",
        ":stb_image_resize",
        ":stb_image_write",
    ],
)
