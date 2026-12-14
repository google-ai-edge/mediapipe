# Copyright 2022 The MediaPipe Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Building MediaPipe Tasks AARs."""

load("@build_bazel_rules_android//android:rules.bzl", "android_binary", "android_library")
load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")

_CORE_TASKS_JAVA_PROTO_LITE_TARGETS = [
    "//mediapipe/gpu:gpu_origin_java_proto_lite",
    "//mediapipe/tasks/cc/components/containers/proto:classifications_java_proto_lite",
    "//mediapipe/tasks/cc/components/containers/proto:embeddings_java_proto_lite",
    "//mediapipe/tasks/cc/components/containers/proto:landmarks_detection_result_java_proto_lite",
    "//mediapipe/tasks/cc/components/processors/proto:classifier_options_java_proto_lite",
    "//mediapipe/tasks/cc/components/processors/proto:embedder_options_java_proto_lite",
    "//mediapipe/tasks/cc/core/proto:acceleration_java_proto_lite",
    "//mediapipe/tasks/cc/core/proto:base_options_java_proto_lite",
    "//mediapipe/tasks/cc/core/proto:external_file_java_proto_lite",
]

_AUDIO_TASKS_JAVA_PROTO_LITE_TARGETS = [
    "//mediapipe/tasks/cc/audio/audio_classifier/proto:audio_classifier_graph_options_java_proto_lite",
]

_VISION_TASKS_JAVA_PROTO_LITE_TARGETS = [
    "//mediapipe/tasks/cc/vision/face_detector/proto:face_detector_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/face_geometry/proto:face_geometry_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/face_geometry/proto:face_geometry_java_proto_lite",
    "//mediapipe/tasks/cc/vision/face_geometry/proto:mesh_3d_java_proto_lite",
    "//mediapipe/tasks/cc/vision/face_landmarker/proto:face_blendshapes_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/face_landmarker/proto:face_landmarker_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/face_landmarker/proto:face_landmarks_detector_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/gesture_recognizer/proto:gesture_classifier_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/gesture_recognizer/proto:gesture_embedder_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/gesture_recognizer/proto:gesture_recognizer_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/gesture_recognizer/proto:hand_gesture_recognizer_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/hand_detector/proto:hand_detector_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/hand_landmarker/proto:hand_landmarker_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/hand_landmarker/proto:hand_landmarks_detector_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/hand_landmarker/proto:hand_roi_refinement_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/holistic_landmarker/proto:holistic_landmarker_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/interactive_segmenter/proto:stroke_java_proto_lite",
    "//mediapipe/tasks/cc/vision/image_classifier/proto:image_classifier_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/image_embedder/proto:image_embedder_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/image_segmenter/proto:image_segmenter_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/image_segmenter/proto:segmenter_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/object_detector/proto:object_detector_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/pose_detector/proto:pose_detector_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/pose_landmarker/proto:pose_landmarker_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/pose_landmarker/proto:pose_landmarks_detector_graph_options_java_proto_lite",
]

_VISION_TASKS_IMAGE_GENERATOR_JAVA_PROTO_LITE_SRC_TARGETS = [
    "//mediapipe/tasks/cc/vision/image_generator/proto:conditioned_image_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/image_generator/proto:control_plugin_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/image_generator/proto:image_generator_graph_options_java_proto_lite",
]

_VISION_TASKS_IMAGE_GENERATOR_JAVA_PROTO_LITE_TARGETS = [
    "//mediapipe/tasks/cc/vision/face_detector/proto:face_detector_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/face_geometry/proto:face_geometry_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/face_geometry/proto:face_geometry_java_proto_lite",
    "//mediapipe/tasks/cc/vision/face_geometry/proto:mesh_3d_java_proto_lite",
    "//mediapipe/tasks/cc/vision/face_landmarker/proto:face_blendshapes_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/face_landmarker/proto:face_landmarker_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/face_landmarker/proto:face_landmarks_detector_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/image_generator/diffuser:stable_diffusion_iterate_calculator_java_proto_lite",
    "//mediapipe/tasks/cc/vision/image_generator/proto:conditioned_image_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/image_generator/proto:control_plugin_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/image_generator/proto:image_generator_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/image_segmenter/proto:image_segmenter_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/image_segmenter/proto:segmenter_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/image_segmenter/calculators:tensors_to_segmentation_calculator_java_proto_lite",
    "//mediapipe/tasks/cc/vision/hand_detector/proto:hand_detector_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/hand_landmarker/proto:hand_landmarker_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/vision/hand_landmarker/proto:hand_landmarks_detector_graph_options_java_proto_lite",
]

_TEXT_TASKS_JAVA_PROTO_LITE_TARGETS = [
    "//mediapipe/tasks/cc/text/text_classifier/proto:text_classifier_graph_options_java_proto_lite",
    "//mediapipe/tasks/cc/text/text_embedder/proto:text_embedder_graph_options_java_proto_lite",
]

_RETRIEVAL_TASKS_JAVA_PROTO_LITE_TARGETS = [
    "//mediapipe/tasks/cc/retrieval/semantic_retriever/proto:memory_java_proto_lite",
    "//mediapipe/tasks/cc/retrieval/semantic_retriever/proto:vector_stores_java_proto_lite",
]

def mediapipe_jni_binary(name, deps, uses_explicit_exports = False, shared_lib_name = None, version_script = None):
    """Builds MediaPipe JNI library. Uses prebuilt libraries if available.

    Creates an .so file at name/shared_lib_name. If shared_lib_name is not provided, it will be
    set to lib{name}.so. Additionally, if shared_lib_name is not provided, this rule asssumes that
    it should create a default library and creates a "lib{name}.so" file in the current package.

    Args:
      name: The name of the library group.
      deps: The cc_binary dependencies.
      uses_explicit_exports: Whethe this library uses JNIEXPORT to mark exported symbols.
      shared_lib_name: The name of the shared library. If not provided, it will be inferred from
        the name argument.
      version_script: The version script to use for the library. If not provided, it will use the
        default version_script.lds.
    """
    version_script = version_script or "//mediapipe/tasks/java:version_script.lds"
    extra_linkopts = []
    if not uses_explicit_exports:
        extra_linkopts = [
            "-Wl,--version-script,$(location " + version_script + ")",
        ]

    target_lib_name = shared_lib_name or "lib" + name + ".so"

    # Target to build the JNI library from source.
    cc_binary(
        name = "lib" + name + "_src",
        defines = [
            "EXCLUDE_OPENCV_SO_LIB=1",
            "ABSL_MIN_LOG_LEVEL=2",
            "libunwind=true",
            "xnnpack_use_latest_ops=true",
        ],
        features = ["-legacy_whole_archive"],
        copts = [
            "-fvisibility=hidden",
            "-ffunction-sections",
            "-fdata-sections",
            "-fstack-protector",
        ],
        linkopts = [
            "-Wl,-soname=lib" + name + ".so",
            "-Wl,--no-undefined",
            "-Wl,--strip-all",
            "-Wl,--gc-sections",
            "-Wl,-z,max-page-size=16384",
        ] + extra_linkopts,
        linkshared = 1,
        deps = deps + [
            version_script,
        ],
    )

    native.filegroup(
        name = "lib" + name + "_files",
        srcs = select({
            "@platforms//cpu:armv7": native.glob(["armeabi-v7a/lib" + name + ".so"]) or [":lib" + name + "_src"],
            "@platforms//cpu:arm64": native.glob(["arm64-v8a/lib" + name + ".so"]) or [":lib" + name + "_src"],
            "@platforms//cpu:x86_32": native.glob(["x86/lib" + name + ".so"]) or [":lib" + name + "_src"],
            "@platforms//cpu:x86_64": native.glob(["x86_64/lib" + name + ".so"]) or [":lib" + name + "_src"],
            "//conditions:default": [":lib" + name + "_src"],
        }),
    )

    native.genrule(
        name = "lib" + name + "_rename",
        srcs = ["lib" + name + "_files"],
        outs = [name + "/" + target_lib_name],
        cmd = "cp $< $@",
    )

    cc_library(
        name = "lib" + name + "_lib",
        srcs = [name + "/" + target_lib_name],
        alwayslink = 1,
    )

    if not shared_lib_name:
        native.genrule(
            name = target_lib_name + "_copy",
            srcs = [name + "/" + target_lib_name],
            outs = [target_lib_name],
            cmd = "cp $< $@",
        )

def mediapipe_tasks_core_aar(name, srcs, manifest, deps = [], proguard_specs = []):
    """Builds mediapipe tasks core AAR.

    Args:
      name: The bazel target name.
      srcs: MediaPipe Tasks' core layer source files.
      manifest: The Android manifest.
      deps: Any native dependencies.
      proguard_specs: Optional ProGuard specs embedded in the AAR.
    """
    mediapipe_tasks_java_proto_srcs = []
    for target in _CORE_TASKS_JAVA_PROTO_LITE_TARGETS:
        mediapipe_tasks_java_proto_srcs.append(
            _mediapipe_tasks_java_proto_src_extractor(target = target),
        )

    for target in _AUDIO_TASKS_JAVA_PROTO_LITE_TARGETS:
        mediapipe_tasks_java_proto_srcs.append(
            _mediapipe_tasks_java_proto_src_extractor(target = target),
        )

    for target in _VISION_TASKS_JAVA_PROTO_LITE_TARGETS:
        mediapipe_tasks_java_proto_srcs.append(
            _mediapipe_tasks_java_proto_src_extractor(target = target),
        )

    for target in _TEXT_TASKS_JAVA_PROTO_LITE_TARGETS:
        mediapipe_tasks_java_proto_srcs.append(
            _mediapipe_tasks_java_proto_src_extractor(target = target),
        )

    for target in _RETRIEVAL_TASKS_JAVA_PROTO_LITE_TARGETS:
        mediapipe_tasks_java_proto_srcs.append(
            _mediapipe_tasks_java_proto_src_extractor(target = target),
        )

    for target in _VISION_TASKS_IMAGE_GENERATOR_JAVA_PROTO_LITE_SRC_TARGETS:
        mediapipe_tasks_java_proto_srcs.append(
            _mediapipe_tasks_java_proto_src_extractor(target = target),
        )

    mediapipe_tasks_java_proto_srcs.append(mediapipe_java_proto_src_extractor(
        target = "//mediapipe/calculators/core:flow_limiter_calculator_java_proto_lite",
        src_out = "com/google/mediapipe/calculator/proto/FlowLimiterCalculatorProto.java",
    ))

    mediapipe_tasks_java_proto_srcs.append(mediapipe_java_proto_src_extractor(
        target = "//mediapipe/calculators/tensor:inference_calculator_java_proto_lite",
        src_out = "com/google/mediapipe/calculator/proto/InferenceCalculatorProto.java",
    ))

    mediapipe_tasks_java_proto_srcs.append(mediapipe_java_proto_src_extractor(
        target = "//mediapipe/tasks/cc/vision/image_segmenter/calculators:tensors_to_segmentation_calculator_java_proto_lite",
        src_out = "com/google/mediapipe/tasks/TensorsToSegmentationCalculatorOptionsProto.java",
    ))

    mediapipe_tasks_java_proto_srcs.append(mediapipe_java_proto_src_extractor(
        target = "//mediapipe/tasks/cc/vision/face_geometry/calculators:geometry_pipeline_calculator_java_proto_lite",
        src_out = "com/google/mediapipe/tasks/vision/facegeometry/calculators/proto/FaceGeometryPipelineCalculatorOptionsProto.java",
    ))

    mediapipe_tasks_java_proto_srcs.append(mediapipe_java_proto_src_extractor(
        target = "//mediapipe/tasks/cc/vision/image_generator/diffuser:stable_diffusion_iterate_calculator_java_proto_lite",
        src_out = "com/google/mediapipe/calculator/proto/StableDiffusionIterateCalculatorOptionsProto.java",
    ))

    android_library_name = name + "_aar_library"
    android_library(
        name = android_library_name,
        srcs = srcs + [
                   "//mediapipe/java/com/google/mediapipe/framework:java_src",
               ] + mediapipe_java_proto_srcs() +
               mediapipe_tasks_java_proto_srcs +
               select({
                   "//conditions:default": [],
                   "//mediapipe/tasks/java/com/google/mediapipe/tasks/core:enable_tasks_usage_logging": mediapipe_logging_java_proto_srcs(),
               }),
        manifest = manifest,
        proguard_specs = proguard_specs,
        deps = deps + [
                   "@com_google_protobuf//:protobuf_javalite",
                   "//mediapipe/calculators/core:flow_limiter_calculator_java_proto_lite",
                   "//mediapipe/calculators/tensor:inference_calculator_java_proto_lite",
                   "//mediapipe/framework:calculator_java_proto_lite",
                   "//mediapipe/framework:calculator_profile_java_proto_lite",
                   "//mediapipe/framework:calculator_options_java_proto_lite",
                   "//mediapipe/framework:mediapipe_options_java_proto_lite",
                   "//mediapipe/framework:packet_factory_java_proto_lite",
                   "//mediapipe/framework:packet_generator_java_proto_lite",
                   "//mediapipe/framework:status_handler_java_proto_lite",
                   "//mediapipe/framework:stream_handler_java_proto_lite",
                   "//mediapipe/framework/formats:classification_java_proto_lite",
                   "//mediapipe/framework/formats:detection_java_proto_lite",
                   "//mediapipe/framework/formats:landmark_java_proto_lite",
                   "//mediapipe/framework/formats:location_data_java_proto_lite",
                   "//mediapipe/framework/formats:rect_java_proto_lite",
                   "//mediapipe/java/com/google/mediapipe/framework:android_framework",
                   "//mediapipe/java/com/google/mediapipe/framework/image",
                   "//mediapipe/tasks/cc/vision/image_segmenter/calculators:tensors_to_segmentation_calculator_java_proto_lite",
                   "//mediapipe/tasks/java/com/google/mediapipe/tasks/core/jni:base_options_utils_jni",
                   "//mediapipe/tasks/java/com/google/mediapipe/tasks/core/jni:model_resources_cache_jni",
                   "//third_party:autovalue",
                   "@maven//:androidx_annotation_annotation",
                   "@maven//:com_google_flogger_flogger",
                   "@maven//:com_google_guava_guava",
                   "@maven//:com_google_code_findbugs_jsr305",
               ] +
               _AUDIO_TASKS_JAVA_PROTO_LITE_TARGETS +
               _CORE_TASKS_JAVA_PROTO_LITE_TARGETS +
               _RETRIEVAL_TASKS_JAVA_PROTO_LITE_TARGETS +
               _TEXT_TASKS_JAVA_PROTO_LITE_TARGETS +
               _VISION_TASKS_JAVA_PROTO_LITE_TARGETS +
               select({
                   "//conditions:default": [],
                   "//mediapipe/tasks/java/com/google/mediapipe/tasks/core:enable_tasks_usage_logging": [
                       "@maven//:com_google_android_datatransport_transport_api",
                       "@maven//:com_google_android_datatransport_transport_backend_cct",
                       "@maven//:com_google_android_datatransport_transport_runtime",
                   ],
               }),
    )
    mediapipe_build_aar_with_jni(
        name = name,
        android_library = ":" + android_library_name,
    )

def _mediapipe_tasks_java_proto_src_extractor(target):
    proto_path = "com/google/" + target.split(":")[0].replace("cc/", "").replace("//", "").replace("third_party/", "").replace("_", "") + "/"
    proto_name = target.split(":")[-1].replace("_java_proto_lite", "").replace("_", " ").title().replace(" ", "") + "Proto.java"
    return mediapipe_java_proto_src_extractor(
        target = target,
        src_out = proto_path + proto_name,
    )

def mediapipe_build_aar(name, android_library):
    """Builds MediaPipe AAR without jni.

    This target is used for building AAR packages from the list of sources, while also adding the
    NOTICE file to the META-INF directory.

    Args:
      name: The bazel target name.
      android_library: the android library to build aar from.
    """
    native.genrule(
        name = name,
        srcs = [android_library + ".aar", "//mediapipe/tasks/internal/release/android:NOTICE"],
        outs = [name + ".aar"],
        tags = ["manual"],
        cmd = """
cp $(location {}.aar) $(location :{}.aar)
chmod +w $(location :{}.aar)
origdir=$$PWD
cd $$(mktemp -d)
mkdir -p META-INF
cp $$origdir/$(location //mediapipe/tasks/internal/release/android:NOTICE) META-INF/NOTICE
zip -r $$origdir/$(location :{}.aar) META-INF/NOTICE
""".format(android_library, name, name, name),
    )

def mediapipe_build_aar_with_jni(name, android_library, extra_classes_jars = [], excluded_jni_libs = []):
    """Builds MediaPipe AAR with jni.

    This target is used for building AAR packages from the list of sources, while also adding the
    NOTICE file to the META-INF directory.

    Args:
      name: The bazel target name.
      android_library: the android library that contains jni.
      extra_classes_jars: Optional list of jar targets whose classes are merged into the AAR's
        classes.jar. The .aar output of an android_library only contains the classes compiled from
        its own srcs, so classes that are only reachable through `exports` (e.g. Kotlin classes
        compiled by kt_android_library) need to be added explicitly.
      excluded_jni_libs: Optional list of shared library filename patterns (e.g.
        "liblitertlm_jni.so") to exclude from the packaged AAR, for native libraries provided by
        external Maven dependencies.
    """

    # Generates dummy AndroidManifest.xml for dummy apk usage
    # (dummy apk is generated by <name>_dummy_app target below)
    native.genrule(
        name = name + "_binary_manifest_generator",
        outs = [name + "_generated_AndroidManifest.xml"],
        cmd = """
cat > $(OUTS) <<EOF
<manifest
  xmlns:android="http://schemas.android.com/apk/res/android"
  package="dummy.package.for.so">
  <uses-sdk android:minSdkVersion="28"/>
</manifest>
EOF
""",
    )

    # Generates dummy apk including .so files.
    # We extract out .so files and throw away the apk.
    android_binary(
        name = name + "_dummy_app",
        manifest = name + "_generated_AndroidManifest.xml",
        custom_package = "dummy.package.for.so",
        dexopts = ["--min-api", "28"],
        deps = [android_library],
    )

    merge_classes_cmd = ""
    if extra_classes_jars:
        merge_classes_cmd = """
mkdir -p classes
unzip -q -o $$origdir/$(location {android_library}.aar) classes.jar -d orig_classes
unzip -q -o orig_classes/classes.jar -d classes
""".format(android_library = android_library)
        for jar in extra_classes_jars:
            merge_classes_cmd += "unzip -q -n $$origdir/$(location {jar}) -d classes\n".format(jar = jar)
        merge_classes_cmd += """
rm -f classes/META-INF/*.SF classes/META-INF/*.RSA classes/META-INF/*.DSA
(cd classes && zip -q -r ../classes.jar .)
zip -q $$origdir/$(location :{name}.aar) classes.jar
""".format(name = name)

    exclude_jni_cmd = "\n".join([
        "find lib -name '{}' -delete".format(lib)
        for lib in excluded_jni_libs
    ])

    native.genrule(
        name = name,
        srcs = [android_library + ".aar", name + "_dummy_app_unsigned.apk", "//mediapipe/tasks/internal/release/android:NOTICE"] + extra_classes_jars,
        outs = [name + ".aar"],
        tags = ["manual"],
        cmd = """
cp $(location {android_library}.aar) $(location :{name}.aar)
chmod +w $(location :{name}.aar)
origdir=$$PWD
cd $$(mktemp -d)
unzip $$origdir/$(location :{name}_dummy_app_unsigned.apk) "lib/*"
find lib -name *_dummy_app.so -delete
find lib -name 'libLiteRt*.so' -delete
{exclude_jni_cmd}
cp -r lib jni
mkdir -p META-INF
cp $$origdir/$(location //mediapipe/tasks/internal/release/android:NOTICE) META-INF/NOTICE
zip -r $$origdir/$(location :{name}.aar) jni/*/*.so META-INF/NOTICE
{merge_classes_cmd}
""".format(
            android_library = android_library,
            name = name,
            exclude_jni_cmd = exclude_jni_cmd,
            merge_classes_cmd = merge_classes_cmd,
        ),
    )

def mediapipe_java_proto_src_extractor(target, src_out, name = ""):
    """Extracts the generated MediaPipe java proto source code from the target.

    Args:
      target: The java proto lite target to be built and extracted.
      src_out: The output java proto src code path.
      name: The optional bazel target name.

    Returns:
      The output java proto src code path.
    """
    if not name:
        name = target.split(":")[-1] + "_proto_java_src_extractor"

    src_jar = target.replace("_java_proto_lite", "_proto-lite-src.jar").replace(":", "/").replace("//", "")

    native.genrule(
        name = name,
        srcs = [target],
        outs = [src_out],
        cmd = """
        for FILE in $(SRCS); do
          if [[ "$$FILE" == *{0} ]]; then
            unzip -p "$$FILE" {1} > $@
            break
          fi
        done
        """.format(src_jar, src_out),
    )
    return src_out

def mediapipe_java_proto_srcs(name = ""):
    """Extracts the generated MediaPipe framework java proto source code.

    Args:
      name: The optional bazel target name.

    Returns:
      The list of the extrated MediaPipe java proto source code.
    """

    proto_src_list = []

    proto_src_list.append(mediapipe_java_proto_src_extractor(
        target = "//mediapipe/framework:calculator_java_proto_lite",
        src_out = "com/google/mediapipe/proto/CalculatorProto.java",
    ))

    proto_src_list.append(mediapipe_java_proto_src_extractor(
        target = "//mediapipe/framework:calculator_options_java_proto_lite",
        src_out = "com/google/mediapipe/proto/CalculatorOptionsProto.java",
    ))

    proto_src_list.append(mediapipe_java_proto_src_extractor(
        target = "//mediapipe/framework:stream_handler_java_proto_lite",
        src_out = "com/google/mediapipe/proto/StreamHandlerProto.java",
    ))

    proto_src_list.append(mediapipe_java_proto_src_extractor(
        target = "//mediapipe/framework:packet_factory_java_proto_lite",
        src_out = "com/google/mediapipe/proto/PacketFactoryProto.java",
    ))

    proto_src_list.append(mediapipe_java_proto_src_extractor(
        target = "//mediapipe/framework:packet_generator_java_proto_lite",
        src_out = "com/google/mediapipe/proto/PacketGeneratorProto.java",
    ))

    proto_src_list.append(mediapipe_java_proto_src_extractor(
        target = "//mediapipe/framework:status_handler_java_proto_lite",
        src_out = "com/google/mediapipe/proto/StatusHandlerProto.java",
    ))

    proto_src_list.append(mediapipe_java_proto_src_extractor(
        target = "//mediapipe/framework:mediapipe_options_java_proto_lite",
        src_out = "com/google/mediapipe/proto/MediaPipeOptionsProto.java",
    ))

    proto_src_list.append(mediapipe_java_proto_src_extractor(
        target = "//mediapipe/framework/formats/annotation:rasterization_java_proto_lite",
        src_out = "com/google/mediapipe/formats/annotation/proto/RasterizationProto.java",
    ))

    proto_src_list.append(mediapipe_java_proto_src_extractor(
        target = "//mediapipe/framework/formats:classification_java_proto_lite",
        src_out = "com/google/mediapipe/formats/proto/ClassificationProto.java",
    ))

    proto_src_list.append(mediapipe_java_proto_src_extractor(
        target = "//mediapipe/framework/formats:detection_java_proto_lite",
        src_out = "com/google/mediapipe/formats/proto/DetectionProto.java",
    ))

    proto_src_list.append(mediapipe_java_proto_src_extractor(
        target = "//mediapipe/framework/formats:landmark_java_proto_lite",
        src_out = "com/google/mediapipe/formats/proto/LandmarkProto.java",
    ))

    proto_src_list.append(mediapipe_java_proto_src_extractor(
        target = "//mediapipe/framework/formats:location_data_java_proto_lite",
        src_out = "com/google/mediapipe/formats/proto/LocationDataProto.java",
    ))

    proto_src_list.append(mediapipe_java_proto_src_extractor(
        target = "//mediapipe/framework/formats:matrix_data_java_proto_lite",
        src_out = "com/google/mediapipe/formats/proto/MatrixDataProto.java",
    ))

    proto_src_list.append(mediapipe_java_proto_src_extractor(
        target = "//mediapipe/framework/formats:rect_java_proto_lite",
        src_out = "com/google/mediapipe/formats/proto/RectProto.java",
    ))

    proto_src_list.append(mediapipe_java_proto_src_extractor(
        target = "//mediapipe/util:color_java_proto_lite",
        src_out = "com/google/mediapipe/util/proto/ColorProto.java",
    ))

    proto_src_list.append(mediapipe_java_proto_src_extractor(
        target = "//mediapipe/util:label_map_java_proto_lite",
        src_out = "com/google/mediapipe/util/proto/LabelMapProto.java",
    ))

    proto_src_list.append(mediapipe_java_proto_src_extractor(
        target = "//mediapipe/util:render_data_java_proto_lite",
        src_out = "com/google/mediapipe/util/proto/RenderDataProto.java",
    ))

    return proto_src_list

def mediapipe_logging_java_proto_srcs(name = ""):
    """Extracts the generated logging-related MediaPipe java proto source code.

    Args:
      name: The optional bazel target name.

    Returns:
      The list of the extrated MediaPipe logging-related java proto source code.
    """

    proto_src_list = []

    proto_src_list.append(mediapipe_java_proto_src_extractor(
        target = "//mediapipe/util/analytics:mediapipe_log_extension_java_proto_lite",
        src_out = "com/google/mediapipe/proto/MediaPipeLoggingProto.java",
    ))

    proto_src_list.append(mediapipe_java_proto_src_extractor(
        target = "//mediapipe/util/analytics:mediapipe_logging_enums_java_proto_lite",
        src_out = "com/google/mediapipe/proto/MediaPipeLoggingEnumsProto.java",
    ))
    return proto_src_list
