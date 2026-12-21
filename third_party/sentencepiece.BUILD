load("@com_google_protobuf//bazel:cc_proto_library.bzl", "cc_proto_library")
load("@com_google_protobuf//bazel:proto_library.bzl", "proto_library")
load("@flatbuffers//:build_defs.bzl", "flatbuffer_cc_library")
load("@rules_cc//cc:defs.bzl", "cc_library")

package(
    default_visibility = ["//visibility:public"],
    features = [
        "layering_check",
        "parse_headers",
    ],
)

licenses(["notice"])  # Apache 2, BSD, MIT

proto_library(
    name = "sentencepiece_proto",
    srcs = ["sentencepiece/src/sentencepiece.proto"],
)

cc_proto_library(
    name = "sentencepiece_cc_proto",
    deps = [":sentencepiece_proto"],
)

proto_library(
    name = "sentencepiece_model_proto",
    srcs = ["sentencepiece/src/sentencepiece_model.proto"],
)

cc_proto_library(
    name = "sentencepiece_model_cc_proto",
    deps = [":sentencepiece_model_proto"],
)

genrule(
    name = "config_h",
    srcs = ["sentencepiece/config.h.in"],
    outs = ["sentencepiece/config.h"],
    cmd = "sed -e 's/@PROJECT_VERSION@/0.2.3/g' -e 's/@PROJECT_NAME@/sentencepiece/g' -e 's|@INSTALL_DATADIR@||g' $< > $@",
)

cc_library(
    name = "config",
    hdrs = [":config_h"],
    includes = ["sentencepiece"],
)

cc_library(
    name = "darts_clone",
    hdrs = ["sentencepiece/third_party/darts_clone/darts.h"],
    includes = ["sentencepiece/third_party/darts_clone"],
)

cc_library(
    name = "libsais",
    srcs = ["sentencepiece/third_party/libsais/libsais.c"],
    hdrs = ["sentencepiece/third_party/libsais/libsais.h"],
    includes = ["sentencepiece/third_party/libsais"],
)

cc_library(
    name = "sentencepiece_processor",
    srcs = [
        "sentencepiece/src/bpe_model.cc",
        "sentencepiece/src/char_model.cc",
        "sentencepiece/src/filesystem.cc",
        "sentencepiece/src/init.cc",
        "sentencepiece/src/model_factory.cc",
        "sentencepiece/src/model_interface.cc",
        "sentencepiece/src/normalizer.cc",
        "sentencepiece/src/sentencepiece_processor.cc",
        "sentencepiece/src/unigram_model.cc",
        "sentencepiece/src/util.cc",
        "sentencepiece/src/word_model.cc",
    ],
    hdrs = [
        "sentencepiece/src/bpe_model.h",
        "sentencepiece/src/char_model.h",
        "sentencepiece/src/filesystem.h",
        "sentencepiece/src/freelist.h",
        "sentencepiece/src/gtest_prod.h",
        "sentencepiece/src/init.h",
        "sentencepiece/src/model_factory.h",
        "sentencepiece/src/model_interface.h",
        "sentencepiece/src/normalizer.h",
        "sentencepiece/src/ret_check.h",
        "sentencepiece/src/sentencepiece_processor.h",
        "sentencepiece/src/trainer_interface.h",
        "sentencepiece/src/unigram_model.h",
        "sentencepiece/src/util.h",
        "sentencepiece/src/word_model.h",
    ],
    # util.cc includes private absl/base/internal/endian.h.
    features = ["-layering_check"],
    includes = [
        "sentencepiece/",
        "sentencepiece/src",
    ],
    linkstatic = 1,
    deps = [
        ":config",
        ":darts_clone",
        ":sentencepiece_cc_proto",
        ":sentencepiece_model_cc_proto",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:fixed_array",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/flags:config",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/flags:parse",
        "@com_google_absl//absl/flags:usage",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/hash",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/log:flags",
        "@com_google_absl//absl/log:globals",
        "@com_google_absl//absl/log:initialize",
        "@com_google_absl//absl/numeric:bits",
        "@com_google_absl//absl/random",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_builder",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_protobuf//:protobuf_lite",
    ],
)

cc_library(
    name = "sentencepiece_trainer",
    srcs = [
        "sentencepiece/src/bpe_model_trainer.cc",
        "sentencepiece/src/builder.cc",
        "sentencepiece/src/char_model_trainer.cc",
        "sentencepiece/src/sentencepiece_trainer.cc",
        "sentencepiece/src/trainer_factory.cc",
        "sentencepiece/src/trainer_interface.cc",
        "sentencepiece/src/unicode_script.cc",
        "sentencepiece/src/unigram_model_trainer.cc",
        "sentencepiece/src/word_model_trainer.cc",
    ],
    hdrs = [
        "sentencepiece/src/bpe_model_trainer.h",
        "sentencepiece/src/builder.h",
        "sentencepiece/src/char_model_trainer.h",
        "sentencepiece/src/normalization_rule.h",
        "sentencepiece/src/sentencepiece_trainer.h",
        "sentencepiece/src/spec_parser.h",
        "sentencepiece/src/trainer_factory.h",
        "sentencepiece/src/trainer_interface.h",
        "sentencepiece/src/unicode_script.h",
        "sentencepiece/src/unicode_script_map.h",
        "sentencepiece/src/unigram_model_trainer.h",
        "sentencepiece/src/word_model_trainer.h",
    ],
    # spec_parser.h is a non-self-contained header included by sentencepiece_trainer.cc.
    features = ["-parse_headers"],
    includes = [
        "sentencepiece/",
        "sentencepiece/src",
    ],
    deps = [
        ":config",
        ":darts_clone",
        ":libsais",
        ":sentencepiece_cc_proto",
        ":sentencepiece_model_cc_proto",
        ":sentencepiece_processor",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:fixed_array",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/hash",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_builder",
        "@com_google_absl//absl/status:status_macros",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/types:span",
    ],
)

flatbuffer_cc_library(
    name = "sentencepiece_lite_fbs",
    srcs = ["sentencepiece/lite/sentencepiece_lite.fbs"],
)

cc_library(
    name = "sentencepiece_lite",
    srcs = ["sentencepiece/lite/sentencepiece_lite.cc"],
    hdrs = ["sentencepiece/lite/sentencepiece_lite.h"],
    # Must be visible to users of sentencepiece_lite.h, which selects its Span
    # and FunctionRef types based on this macro.
    defines = ["SENTENCEPIECE_LITE_USE_ABSL"],
    includes = [
        "sentencepiece/",
        "sentencepiece/lite",
    ],
    linkstatic = 1,
    deps = [
        ":sentencepiece_lite_fbs",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/types:span",
        "@flatbuffers//:runtime_cc",
    ],
)

cc_library(
    name = "sentencepiece_model_converters",
    srcs = ["sentencepiece/lite/sentencepiece_model_converters.cc"],
    hdrs = ["sentencepiece/lite/sentencepiece_model_converters.h"],
    includes = [
        "sentencepiece/",
        "sentencepiece/lite",
        "sentencepiece/src",
    ],
    linkstatic = 1,
    deps = [
        ":darts_clone",
        ":sentencepiece_lite",
        ":sentencepiece_lite_fbs",
        ":sentencepiece_model_cc_proto",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/numeric:bits",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@flatbuffers//:runtime_cc",
    ],
)
