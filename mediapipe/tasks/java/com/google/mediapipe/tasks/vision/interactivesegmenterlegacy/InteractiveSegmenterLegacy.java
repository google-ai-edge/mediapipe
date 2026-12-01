// Copyright 2023 The MediaPipe Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package com.google.mediapipe.tasks.vision.interactivesegmenterlegacy;

import android.content.Context;
import com.google.auto.value.AutoValue;
import com.google.mediapipe.proto.CalculatorOptionsProto.CalculatorOptions;
import com.google.mediapipe.proto.CalculatorProto.CalculatorGraphConfig;
import com.google.mediapipe.framework.AndroidPacketGetter;
import com.google.mediapipe.framework.MediaPipeException;
import com.google.mediapipe.framework.Packet;
import com.google.mediapipe.framework.PacketGetter;
import com.google.mediapipe.framework.ProtoUtil;
import com.google.mediapipe.framework.image.BitmapImageBuilder;
import com.google.mediapipe.framework.image.ByteBufferImageBuilder;
import com.google.mediapipe.framework.image.MPImage;
import com.google.mediapipe.tasks.TensorsToSegmentationCalculatorOptionsProto;
import com.google.mediapipe.tasks.components.containers.NormalizedKeypoint;
import com.google.mediapipe.tasks.core.BaseOptions;
import com.google.mediapipe.tasks.core.ErrorListener;
import com.google.mediapipe.tasks.core.OutputHandler;
import com.google.mediapipe.tasks.core.OutputHandler.ResultListener;
import com.google.mediapipe.tasks.core.TaskInfo;
import com.google.mediapipe.tasks.core.TaskOptions;
import com.google.mediapipe.tasks.core.TaskRunner;
import com.google.mediapipe.tasks.core.proto.BaseOptionsProto;
import com.google.mediapipe.tasks.vision.core.BaseVisionTaskApi;
import com.google.mediapipe.tasks.vision.core.ImageProcessingOptions;
import com.google.mediapipe.tasks.vision.core.RunningMode;
import com.google.mediapipe.tasks.vision.imagesegmenter.ImageSegmenterResult;
import com.google.mediapipe.tasks.vision.imagesegmenter.proto.ImageSegmenterGraphOptionsProto;
import com.google.mediapipe.tasks.vision.imagesegmenter.proto.SegmenterOptionsProto;
import com.google.mediapipe.tasks.vision.interactivesegmenterlegacy.proto.RegionOfInterestProto;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/**
 * Performs interactive segmentation on images.
 *
 * <p>Note that, in addition to the standard segmentation API {@link segment} that takes an input
 * image and returns the outputs, but involves deep copy of the returns, InteractiveSegmenterLegacy
 * also supports the callback API, {@link segmentWithResultListener}, which allows you to access the
 * outputs through zero copy. Set {@link ResultListener} in {@link
 * InteractiveSegmenterLegacyOptions} properly to use the callback API.
 *
 * <p>The API expects a TFLite model with,<a
 * href="https://www.tensorflow.org/lite/convert/metadata">TFLite Model Metadata.</a>. The model
 * expects input with 4 channels, where the first 3 channels represent RGB image, and the last
 * channel represents the user's region of interest.
 *
 * <ul>
 *   <li>Input image {@link MPImage}
 *       <ul>
 *         <li>The image that image segmenter runs on.
 *       </ul>
 *   <li>Input roi {@link RegionOfInterest}
 *       <ul>
 *         <li>Region of interest based on user interaction.
 *       </ul>
 *   <li>Output ImageSegmenterResult {@link ImageSegmenterResult}
 *       <ul>
 *         <li>An ImageSegmenterResult containing segmented masks.
 *       </ul>
 * </ul>
 */
public final class InteractiveSegmenterLegacy extends BaseVisionTaskApi {
  private static final String TAG = InteractiveSegmenterLegacy.class.getSimpleName();
  private static final String IMAGE_IN_STREAM_NAME = "image_in";
  private static final String ROI_IN_STREAM_NAME = "roi_in";
  private static final String NORM_RECT_IN_STREAM_NAME = "norm_rect_in";
  private static final List<String> INPUT_STREAMS =
      Collections.unmodifiableList(
          Arrays.asList(
              "IMAGE:" + IMAGE_IN_STREAM_NAME,
              "ROI:" + ROI_IN_STREAM_NAME,
              "NORM_RECT:" + NORM_RECT_IN_STREAM_NAME));
  private static final String TASK_GRAPH_NAME =
      "mediapipe.tasks.vision.interactive_segmenter_legacy.InteractiveSegmenterLegacyGraph";

  private static final String TENSORS_TO_SEGMENTATION_CALCULATOR_NAME =
      "mediapipe.tasks.TensorsToSegmentationCalculator";
  private boolean hasResultListener = false;
  private List<String> labels = new ArrayList<>();

  static {
    System.loadLibrary("mediapipe_tasks_jni");
    ProtoUtil.registerTypeName(
        RegionOfInterestProto.RegionOfInterest.class,
        "mediapipe.tasks.vision.interactive_segmenter_legacy.proto.RegionOfInterest");
  }

  /**
   * Creates an {@link InteractiveSegmenterLegacy} instance from an {@link
   * InteractiveSegmenterLegacyOptions}.
   *
   * @param context an Android {@link Context}.
   * @param segmenterOptions an {@link InteractiveSegmenterLegacyOptions} instance.
   * @throws MediaPipeException if there is an error during {@link InteractiveSegmenterLegacy}
   *     creation.
   */
  public static InteractiveSegmenterLegacy createFromOptions(
      Context context, InteractiveSegmenterLegacyOptions segmenterOptions) {
    if (!segmenterOptions.outputConfidenceMasks() && !segmenterOptions.outputCategoryMask()) {
      throw new IllegalArgumentException(
          "At least one of `outputConfidenceMasks` and `outputCategoryMask` must be set.");
    }
    List<String> outputStreams = new ArrayList<>();
    if (segmenterOptions.outputConfidenceMasks()) {
      outputStreams.add("CONFIDENCE_MASKS:confidence_masks");
    }
    final int confidenceMasksOutStreamIndex = outputStreams.size() - 1;
    if (segmenterOptions.outputCategoryMask()) {
      outputStreams.add("CATEGORY_MASK:category_mask");
    }
    final int categoryMaskOutStreamIndex = outputStreams.size() - 1;

    outputStreams.add("QUALITY_SCORES:quality_scores");
    final int qualityScoresOutStreamIndex = outputStreams.size() - 1;

    outputStreams.add("IMAGE:image_out");
    // TODO: add test for stream indices.
    final int imageOutStreamIndex = outputStreams.size() - 1;

    // TODO: Consolidate OutputHandler and TaskRunner.
    OutputHandler<ImageSegmenterResult, MPImage> handler = new OutputHandler<>();
    handler.setOutputPacketConverter(
        new OutputHandler.OutputPacketConverter<ImageSegmenterResult, MPImage>() {
          @Override
          public ImageSegmenterResult convertToTaskResult(List<Packet> packets)
              throws MediaPipeException {
            if (packets.get(imageOutStreamIndex).isEmpty()) {
              return ImageSegmenterResult.create(
                  Optional.empty(),
                  Optional.empty(),
                  new ArrayList<>(),
                  packets.get(imageOutStreamIndex).getTimestamp());
            }
            // If resultListener is not provided, the resulted MPImage is deep copied from
            // mediapipe graph. If provided, the result MPImage is wrapping the mediapipe packet
            // memory.
            boolean copyImage = !segmenterOptions.resultListener().isPresent();
            Optional<List<MPImage>> confidenceMasks = Optional.empty();
            if (segmenterOptions.outputConfidenceMasks()) {
              confidenceMasks = Optional.of(new ArrayList<>());
              int width =
                  PacketGetter.getImageWidthFromImageList(
                      packets.get(confidenceMasksOutStreamIndex));
              int height =
                  PacketGetter.getImageHeightFromImageList(
                      packets.get(confidenceMasksOutStreamIndex));
              int imageListSize =
                  PacketGetter.getImageListSize(packets.get(confidenceMasksOutStreamIndex));
              ByteBuffer[] buffersArray = new ByteBuffer[imageListSize];
              // confidence masks are float type image.
              final int numBytes = 4;
              if (copyImage) {
                for (int i = 0; i < imageListSize; i++) {
                  buffersArray[i] = ByteBuffer.allocateDirect(width * height * numBytes);
                }
              }
              if (!PacketGetter.getImageList(
                  packets.get(confidenceMasksOutStreamIndex), buffersArray, copyImage)) {
                throw new MediaPipeException(
                    MediaPipeException.StatusCode.INTERNAL,
                    "There is an error getting confidence masks.");
              }
              for (ByteBuffer buffer : buffersArray) {
                ByteBufferImageBuilder builder =
                    new ByteBufferImageBuilder(buffer, width, height, MPImage.IMAGE_FORMAT_VEC32F1);
                confidenceMasks.get().add(builder.build());
              }
            }
            Optional<MPImage> categoryMask = Optional.empty();
            if (segmenterOptions.outputCategoryMask()) {
              categoryMask =
                  Optional.of(getCategoryMask(packets.get(categoryMaskOutStreamIndex), copyImage));
            }

            float[] qualityScores =
                PacketGetter.getFloat32Vector(packets.get(qualityScoresOutStreamIndex));
            List<Float> qualityScoresList = new ArrayList<>(qualityScores.length);
            for (float score : qualityScores) {
              qualityScoresList.add(score);
            }

            return ImageSegmenterResult.create(
                confidenceMasks,
                categoryMask,
                qualityScoresList,
                BaseVisionTaskApi.generateResultTimestampMs(
                    RunningMode.IMAGE, packets.get(imageOutStreamIndex)));
          }

          @Override
          public MPImage convertToTaskInput(List<Packet> packets) {
            return new BitmapImageBuilder(
                    AndroidPacketGetter.getBitmap(packets.get(imageOutStreamIndex)))
                .build();
          }
        });
    segmenterOptions.resultListener().ifPresent(handler::setResultListener);
    segmenterOptions.errorListener().ifPresent(handler::setErrorListener);
    TaskRunner runner =
        TaskRunner.create(
            context,
            TaskInfo.<InteractiveSegmenterLegacyOptions>builder()
                // Logged as TASKS_INTERACTIVESEGMENTER, the usage-logging enum
                // value of this single-input (legacy) API.
                .setTaskName("InteractiveSegmenter")
                .setTaskRunningModeName(RunningMode.IMAGE.name())
                .setTaskGraphName(TASK_GRAPH_NAME)
                .setInputStreams(INPUT_STREAMS)
                .setOutputStreams(outputStreams)
                .setTaskOptions(segmenterOptions)
                .setEnableFlowLimiting(false)
                .build(),
            handler);
    return new InteractiveSegmenterLegacy(runner, segmenterOptions.resultListener().isPresent());
  }

  /**
   * Constructor to initialize an {@link InteractiveSegmenterLegacy} from a {@link TaskRunner}.
   *
   * @param taskRunner a {@link TaskRunner}.
   */
  private InteractiveSegmenterLegacy(TaskRunner taskRunner, boolean hasResultListener) {
    super(taskRunner, RunningMode.IMAGE, IMAGE_IN_STREAM_NAME, NORM_RECT_IN_STREAM_NAME);
    this.hasResultListener = hasResultListener;
    populateLabels();
  }

  /**
   * Populate the labelmap in TensorsToSegmentationCalculator to labels field.
   *
   * @throws MediaPipeException if there is an error during finding TensorsToSegmentationCalculator.
   */
  private void populateLabels() {
    CalculatorGraphConfig graphConfig = this.runner.getCalculatorGraphConfig();

    boolean foundTensorsToSegmentation = false;
    for (CalculatorGraphConfig.Node node : graphConfig.getNodeList()) {
      if (node.getName().contains(TENSORS_TO_SEGMENTATION_CALCULATOR_NAME)) {
        if (foundTensorsToSegmentation) {
          throw new MediaPipeException(
              MediaPipeException.StatusCode.INTERNAL,
              "The graph has more than one mediapipe.tasks.TensorsToSegmentationCalculator.");
        }
        foundTensorsToSegmentation = true;
        TensorsToSegmentationCalculatorOptionsProto.TensorsToSegmentationCalculatorOptions options =
            node.getOptions()
                .getExtension(
                    TensorsToSegmentationCalculatorOptionsProto
                        .TensorsToSegmentationCalculatorOptions.ext);
        for (int i = 0; i < options.getLabelItemsMap().size(); i++) {
          Long labelKey = Long.valueOf(i);
          if (!options.getLabelItemsMap().containsKey(labelKey)) {
            throw new MediaPipeException(
                MediaPipeException.StatusCode.INTERNAL,
                "The lablemap have no expected key: " + labelKey);
          }
          labels.add(options.getLabelItemsMap().get(labelKey).getName());
        }
      }
    }
  }

  /**
   * Performs segmentation on the provided single image with default image processing options, given
   * user's region-of-interest, i.e. without any rotation applied. TODO update java doc
   * for input image format.
   *
   * <p>Users can represent user interaction through {@link RegionOfInterest}, which gives a hint to
   * perform segmentation focusing on the given region of interest.
   *
   * <p>{@link InteractiveSegmenterLegacy} supports the following color space types:
   *
   * <ul>
   *   <li>{@link Bitmap.Config.ARGB_8888}
   * </ul>
   *
   * @param image a MediaPipe {@link MPImage} object for processing.
   * @param roi a {@link RegionOfInterest} object to represent user interaction.
   * @throws MediaPipeException if there is an internal error. Or if {@link
   *     InteractiveSegmenterLegacy} is created with a {@link ResultListener}.
   */
  public ImageSegmenterResult segment(MPImage image, RegionOfInterest roi) {
    return segment(image, roi, ImageProcessingOptions.builder().build());
  }

  /**
   * Performs segmentation on the provided single image, given user's region-of-interest.
   * TODO update java doc for input image format.
   *
   * <p>Users can represent user interaction through {@link RegionOfInterest}, which gives a hint to
   * perform segmentation focusing on the given region of interest.
   *
   * <p>{@link InteractiveSegmenterLegacy} supports the following color space types:
   *
   * <ul>
   *   <li>{@link Bitmap.Config.ARGB_8888}
   * </ul>
   *
   * @param image a MediaPipe {@link MPImage} object for processing.
   * @param roi a {@link RegionOfInterest} object to represent user interaction.
   * @param imageProcessingOptions the {@link ImageProcessingOptions} specifying how to process the
   *     input image before running inference. Note that region-of-interest is <b>not</b> supported
   *     by this task: specifying {@link ImageProcessingOptions#regionOfInterest()} will result in
   *     this method throwing an IllegalArgumentException.
   * @throws IllegalArgumentException if the {@link ImageProcessingOptions} specify a
   *     region-of-interest.
   * @throws MediaPipeException if there is an internal error. Or if {@link
   *     InteractiveSegmenterLegacy} is created with a {@link ResultListener}.
   */
  public ImageSegmenterResult segment(
      MPImage image, RegionOfInterest roi, ImageProcessingOptions imageProcessingOptions) {
    if (hasResultListener) {
      throw new MediaPipeException(
          MediaPipeException.StatusCode.FAILED_PRECONDITION,
          "ResultListener is provided in the InteractiveSegmenterLegacyOptions, but this method"
              + " will return an ImageSegmentationResult.");
    }
    validateImageProcessingOptions(imageProcessingOptions);
    return processImageWithRoi(image, roi, imageProcessingOptions);
  }

  /**
   * Performs segmentation on the provided single image with default image processing options, given
   * user's region-of-interest, i.e. without any rotation applied, and provides zero-copied results
   * via {@link ResultListener} in {@link InteractiveSegmenterLegacyOptions}.
   *
   * <p>TODO update java doc for input image format.
   *
   * <p>Users can represent user interaction through {@link RegionOfInterest}, which gives a hint to
   * perform segmentation focusing on the given region of interest.
   *
   * <p>{@link InteractiveSegmenterLegacy} supports the following color space types:
   *
   * <ul>
   *   <li>{@link Bitmap.Config.ARGB_8888}
   * </ul>
   *
   * @param image a MediaPipe {@link MPImage} object for processing.
   * @param roi a {@link RegionOfInterest} object to represent user interaction.
   * @throws IllegalArgumentException if the {@link ImageProcessingOptions} specify a
   *     region-of-interest.
   * @throws MediaPipeException if there is an internal error. Or if {@link
   *     InteractiveSegmenterLegacy} is not created with {@link ResultListener} set in {@link
   *     InteractiveSegmenterLegacyOptions}.
   */
  public void segmentWithResultListener(MPImage image, RegionOfInterest roi) {
    segmentWithResultListener(image, roi, ImageProcessingOptions.builder().build());
  }

  /**
   * Performs segmentation on the provided single image given user's region-of-interest, and
   * provides zero-copied results via {@link ResultListener} in {@link
   * InteractiveSegmenterLegacyOptions}.
   *
   * <p>TODO update java doc for input image format.
   *
   * <p>Users can represent user interaction through {@link RegionOfInterest}, which gives a hint to
   * perform segmentation focusing on the given region of interest.
   *
   * <p>{@link InteractiveSegmenterLegacy} supports the following color space types:
   *
   * <ul>
   *   <li>{@link Bitmap.Config.ARGB_8888}
   * </ul>
   *
   * @param image a MediaPipe {@link MPImage} object for processing.
   * @param roi a {@link RegionOfInterest} object to represent user interaction.
   * @param imageProcessingOptions the {@link ImageProcessingOptions} specifying how to process the
   *     input image before running inference. Note that region-of-interest is <b>not</b> supported
   *     by this task: specifying {@link ImageProcessingOptions#regionOfInterest()} will result in
   *     this method throwing an IllegalArgumentException.
   * @throws IllegalArgumentException if the {@link ImageProcessingOptions} specify a
   *     region-of-interest.
   * @throws MediaPipeException if there is an internal error. Or if {@link
   *     InteractiveSegmenterLegacy} is not created with {@link ResultListener} set in {@link
   *     InteractiveSegmenterLegacyOptions}.
   */
  public void segmentWithResultListener(
      MPImage image, RegionOfInterest roi, ImageProcessingOptions imageProcessingOptions) {
    if (!hasResultListener) {
      throw new MediaPipeException(
          MediaPipeException.StatusCode.FAILED_PRECONDITION,
          "ResultListener is not set in the InteractiveSegmenterLegacyOptions, but this method"
              + " expects a ResultListener to process ImageSegmentationResult.");
    }
    validateImageProcessingOptions(imageProcessingOptions);
    ImageSegmenterResult unused = processImageWithRoi(image, roi, imageProcessingOptions);
  }

  /**
   * Get the category label list of the ImageSegmenter can recognize. For CATEGORY_MASK type, the
   * index in the category mask corresponds to the category in the label list. For CONFIDENCE_MASK
   * type, the output mask list at index corresponds to the category in the label list.
   *
   * <p>If there is no labelmap provided in the model file, empty label list is returned.
   */
  List<String> getLabels() {
    return labels;
  }

  /** Options for setting up an {@link InteractiveSegmenterLegacy}. */
  @AutoValue
  public abstract static class InteractiveSegmenterLegacyOptions extends TaskOptions {

    /** Builder for {@link InteractiveSegmenterLegacyOptions}. */
    @AutoValue.Builder
    public abstract static class Builder {
      /** Sets the base options for the image segmenter task. */
      public abstract Builder setBaseOptions(BaseOptions value);

      /** Sets whether to output confidence masks. Default to true. */
      public abstract Builder setOutputConfidenceMasks(boolean value);

      /** Sets whether to output category mask. Default to false. */
      public abstract Builder setOutputCategoryMask(boolean value);

      /**
       * Sets an optional {@link ResultListener} to receive the segmentation results when the graph
       * pipeline is done processing an image.
       */
      public abstract Builder setResultListener(
          ResultListener<ImageSegmenterResult, MPImage> value);

      /** Sets an optional {@link ErrorListener}}. */
      public abstract Builder setErrorListener(ErrorListener value);

      abstract InteractiveSegmenterLegacyOptions autoBuild();

      /** Builds the {@link InteractiveSegmenterLegacyOptions} instance. */
      public final InteractiveSegmenterLegacyOptions build() {
        return autoBuild();
      }
    }

    abstract BaseOptions baseOptions();

    abstract boolean outputConfidenceMasks();

    abstract boolean outputCategoryMask();

    abstract Optional<ResultListener<ImageSegmenterResult, MPImage>> resultListener();

    abstract Optional<ErrorListener> errorListener();

    public static Builder builder() {
      return new AutoValue_InteractiveSegmenterLegacy_InteractiveSegmenterLegacyOptions.Builder()
          .setOutputConfidenceMasks(true)
          .setOutputCategoryMask(false);
    }

    /**
     * Converts an {@link InteractiveSegmenterLegacyOptions} to a {@link CalculatorOptions} protobuf
     * message.
     */
    @Override
    public CalculatorOptions convertToCalculatorOptionsProto() {
      ImageSegmenterGraphOptionsProto.ImageSegmenterGraphOptions.Builder taskOptionsBuilder =
          ImageSegmenterGraphOptionsProto.ImageSegmenterGraphOptions.newBuilder()
              .setBaseOptions(
                  BaseOptionsProto.BaseOptions.newBuilder()
                      .setUseStreamMode(false)
                      .mergeFrom(convertBaseOptionsToProto(baseOptions()))
                      .build());

      SegmenterOptionsProto.SegmenterOptions.Builder segmenterOptionsBuilder =
          SegmenterOptionsProto.SegmenterOptions.newBuilder();
      taskOptionsBuilder.setSegmenterOptions(segmenterOptionsBuilder);
      return CalculatorOptions.newBuilder()
          .setExtension(
              ImageSegmenterGraphOptionsProto.ImageSegmenterGraphOptions.ext,
              taskOptionsBuilder.build())
          .build();
    }
  }

  /**
   * Validates that the provided {@link ImageProcessingOptions} doesn't contain a
   * region-of-interest.
   */
  private static void validateImageProcessingOptions(
      ImageProcessingOptions imageProcessingOptions) {
    if (imageProcessingOptions.regionOfInterest().isPresent()) {
      throw new IllegalArgumentException(
          "InteractiveSegmenterLegacy doesn't support region-of-interest.");
    }
  }

  /** The Region-Of-Interest (ROI) to interact with. */
  public static class RegionOfInterest {
    private NormalizedKeypoint keypoint;
    private List<NormalizedKeypoint> scribble;

    private RegionOfInterest() {}

    /**
     * Creates a {@link RegionOfInterest} instance representing a single point pointing to the
     * object that the user wants to segment.
     */
    public static RegionOfInterest create(NormalizedKeypoint keypoint) {
      RegionOfInterest roi = new RegionOfInterest();
      roi.keypoint = keypoint;
      return roi;
    }

    /**
     * Creates a {@link RegionOfInterest} instance representing scribbles over the object that the
     * user wants to segment.
     */
    public static RegionOfInterest create(List<NormalizedKeypoint> scribble) {
      RegionOfInterest roi = new RegionOfInterest();
      roi.scribble = scribble;
      return roi;
    }
  }

  /**
   * Converts a {@link RegionOfInterest} instance into a {@link
   * RegionOfInterestProto.RegionOfInterest} protobuf message.
   *
   * @param roi a {@link RegionOfInterest} object to represent user interaction.
   * @throws IllegalArgumentException if {@link RegionOfInterest} does not represent a valid user
   *     interaction.
   */
  private static RegionOfInterestProto.RegionOfInterest convertToRegionOfInterest(
      RegionOfInterest roi) {
    RegionOfInterestProto.RegionOfInterest.Builder builder =
        RegionOfInterestProto.RegionOfInterest.newBuilder();
    // TODO: Set "normalized=true" to match other platforms and update tests.
    if (roi.keypoint != null) {
      return builder
          .setKeypoint(
              RegionOfInterestProto.Point.newBuilder()
                  .setX(roi.keypoint.x())
                  .setY(roi.keypoint.y()))
          .build();
    } else if (roi.scribble != null) {
      RegionOfInterestProto.Scribble.Builder scribbleBuilder =
          RegionOfInterestProto.Scribble.newBuilder();
      for (NormalizedKeypoint p : roi.scribble) {
        scribbleBuilder.addPoint(RegionOfInterestProto.Point.newBuilder().setX(p.x()).setY(p.y()));
      }
      return builder.setScribble(scribbleBuilder).build();
    }

    throw new IllegalArgumentException(
        "RegionOfInterest does not include a valid user interaction");
  }

  /**
   * A synchronous method to process single image inputs. The call blocks the current thread until a
   * failure status or a successful result is returned.
   *
   * <p>This is almost the same as {@link BaseVisionTaskApi.processImageData} except accepting an
   * additional {@link RegionOfInterest}.
   *
   * @param image a MediaPipe {@link MPImage} object for processing.
   * @param roi a {@link RegionOfInterest} object to represent user interaction.
   * @param imageProcessingOptions the {@link ImageProcessingOptions} specifying how to process the
   *     input image before running inference.
   * @throws MediaPipeException if the task is not in the image mode.
   */
  private ImageSegmenterResult processImageWithRoi(
      MPImage image, RegionOfInterest roi, ImageProcessingOptions imageProcessingOptions) {
    if (runningMode != RunningMode.IMAGE) {
      throw new MediaPipeException(
          MediaPipeException.StatusCode.FAILED_PRECONDITION,
          "Task is not initialized with the image mode. Current running mode:"
              + runningMode.name());
    }
    Map<String, Packet> inputPackets = new HashMap<>();
    inputPackets.put(IMAGE_IN_STREAM_NAME, runner.getPacketCreator().createImage(image));
    RegionOfInterestProto.RegionOfInterest renderData = convertToRegionOfInterest(roi);
    inputPackets.put(ROI_IN_STREAM_NAME, runner.getPacketCreator().createProto(renderData));
    inputPackets.put(
        NORM_RECT_IN_STREAM_NAME,
        runner
            .getPacketCreator()
            .createProto(convertToNormalizedRect(imageProcessingOptions, image)));
    return (ImageSegmenterResult) runner.process(inputPackets);
  }

  private static MPImage getCategoryMask(Packet categoryMaskPacket, boolean copyImage) {
    int width = PacketGetter.getImageWidth(categoryMaskPacket);
    int height = PacketGetter.getImageHeight(categoryMaskPacket);
    int expectedBytes = Math.multiplyExact(width, height);
    ByteBuffer buffer = null;
    if (!copyImage) {
      ByteBuffer directBuffer = PacketGetter.getImageDataDirectly(categoryMaskPacket);
      // Only reuse the native buffer zero-copy when it is already contiguous uint8 (1 byte/pixel).
      // GPU category masks are float32 (4 bytes/pixel) and must be converted to uint8 via
      // PacketGetter.getImageData.
      if (directBuffer != null && directBuffer.capacity() == expectedBytes) {
        buffer = directBuffer;
      }
    }
    if (buffer == null) {
      buffer = ByteBuffer.allocateDirect(expectedBytes);
      if (!PacketGetter.getImageData(categoryMaskPacket, buffer)) {
        throw new MediaPipeException(
            MediaPipeException.StatusCode.INTERNAL, "There is an error getting category mask.");
      }
    }
    return new ByteBufferImageBuilder(buffer, width, height, MPImage.IMAGE_FORMAT_ALPHA).build();
  }
}
