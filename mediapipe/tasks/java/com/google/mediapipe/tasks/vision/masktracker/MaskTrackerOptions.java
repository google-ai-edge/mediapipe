// Copyright 2026 The MediaPipe Authors.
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

package com.google.mediapipe.tasks.vision.masktracker;

import com.google.auto.value.AutoValue;
import com.google.common.collect.ImmutableList;
import com.google.mediapipe.framework.image.MPImage;
import com.google.mediapipe.tasks.core.BaseOptions;
import com.google.mediapipe.tasks.core.ErrorListener;
import com.google.mediapipe.tasks.core.OutputHandler.ResultListener;
import com.google.mediapipe.tasks.vision.core.RunningMode;
import java.util.List;
import java.util.Optional;

/** Options for setting up a {@link MaskTracker}. */
@AutoValue
public abstract class MaskTrackerOptions {

  /** Output mask type. */
  public enum MaskType {
    /** No masks, only per-object metadata ({@link MaskTrackerResult#masks()} is empty). */
    NONE,
    /**
     * One binary RGBA mask per tracked object (255 = object, R channel). {@code masks().get(i)}
     * corresponds to {@code trackedObjects().get(i)}.
     */
    OBJECT_MASKS,
    /**
     * A single color-coded RGBA mask for all objects in {@code masks().get(0)} (empty when no
     * objects are tracked). Background pixels are opaque black; object colors come from {@link
     * #maskColors()} or a default palette.
     */
    CATEGORY_MASK,
    /**
     * Packs up to 4 binary masks into the R, G, B, A channels of each RGBA image, outputting {@code
     * (N + 3) / 4} images in {@code masks()}.
     */
    PACKED_BINARY_MASKS,
    /**
     * Advanced: raw low-res mask logits from the mask decoder as one {@link
     * MPImage#IMAGE_FORMAT_VEC32F1} (float32) image per tracked object in {@code masks()}. Logits
     * are relative to {@link MaskTrackerResult#prevRoi()}, not {@link MaskTrackerResult#roi()}.
     */
    RAW_LOGITS,
  }

  /** RGBA color with components in [0.0, 1.0], used for {@link #maskColors()}. */
  @AutoValue
  public abstract static class MaskColor {
    public abstract float r();

    public abstract float g();

    public abstract float b();

    public abstract float a();

    public static MaskColor create(float r, float g, float b, float a) {
      return new AutoValue_MaskTrackerOptions_MaskColor(r, g, b, a);
    }
  }

  /**
   * Base options. The model must be a {@code .xpak} model package or a MediaPipe {@code .task}
   * bundle that contains it as {@code mask_tracker.xpak}, given as an absolute file path, an
   * Android asset path, a file descriptor, or a {@link java.nio.ByteBuffer}. The delegate selects
   * CPU, GPU or NPU. Within {@link BaseOptions.Builder#setDelegateOptions}, the GPU backend,
   * serialized model directory, model token, and NPU dispatch library directory are applied; other
   * CPU/GPU delegate options are currently ignored.
   */
  public abstract BaseOptions baseOptions();

  /** {@link RunningMode#VIDEO} (default) or {@link RunningMode#LIVE_STREAM}. */
  public abstract RunningMode runningMode();

  public abstract MaskType maskType();

  /**
   * Optional per-object RGBA colors in [0.0, 1.0] for {@link MaskType#CATEGORY_MASK}. Colors repeat
   * if fewer than the number of tracked objects; when empty, a default palette is used. Ignored for
   * other mask types.
   */
  public abstract ImmutableList<MaskColor> maskColors();

  /** Tracks a region of interest around the objects. Recommended. */
  public abstract boolean enableRoiTracking();

  /**
   * Advanced: native EGL context handle (for example from {@code EglManager#getNativeContext()} or
   * {@code EGLContext#getNativeHandle()}) to share a GL context with the tracker. When non-zero,
   * the tracker runs in a shared GL context and accepts GPU texture inputs via {@link
   * MaskTracker#trackForVideo(int, int, int, long)} and {@link MaskTracker#trackAsync(int, int,
   * int, long, Runnable)} without copying pixels to the CPU.
   */
  public abstract long glContextHandle();

  /**
   * Advanced: when {@code true}, returns GPU-resident output masks as {@link
   * com.google.mediapipe.framework.TextureFrame} instances in {@link
   * MaskTrackerResult#maskTextures()} (leaving {@link MaskTrackerResult#masks()} empty) instead of
   * reading mask pixels back to CPU memory. Requires a non-zero {@link #glContextHandle()} and a
   * {@link #maskType()} other than {@link MaskType#RAW_LOGITS}. Callers must call {@link
   * com.google.mediapipe.framework.TextureFrame#release()} on each returned frame (on the consuming
   * GL thread after sampling) before closing the tracker or tearing down the EGL context.
   */
  public abstract boolean outputMaskAsTexture();

  /** LIVE_STREAM only: receives results on an internal thread. */
  public abstract Optional<ResultListener<MaskTrackerResult, MPImage>> resultListener();

  /**
   * LIVE_STREAM only: receives errors on an internal thread. Without an error listener, errors of
   * {@link MaskTracker#trackAsync} frames are only logged.
   */
  public abstract Optional<ErrorListener> errorListener();

  public static Builder builder() {
    return new AutoValue_MaskTrackerOptions.Builder()
        .setRunningMode(RunningMode.VIDEO)
        .setMaskType(MaskType.OBJECT_MASKS)
        .setMaskColors(ImmutableList.of())
        .setEnableRoiTracking(true)
        .setGlContextHandle(0L)
        .setOutputMaskAsTexture(false);
  }

  /** Builder for {@link MaskTrackerOptions}. */
  @AutoValue.Builder
  public abstract static class Builder {
    public abstract Builder setBaseOptions(BaseOptions baseOptions);

    public abstract Builder setRunningMode(RunningMode runningMode);

    public abstract Builder setMaskType(MaskType maskType);

    public abstract Builder setMaskColors(List<MaskColor> maskColors);

    public abstract Builder setEnableRoiTracking(boolean enableRoiTracking);

    public abstract Builder setGlContextHandle(long glContextHandle);

    public abstract Builder setOutputMaskAsTexture(boolean outputMaskAsTexture);

    public abstract Builder setResultListener(
        ResultListener<MaskTrackerResult, MPImage> resultListener);

    public abstract Builder setErrorListener(ErrorListener errorListener);

    abstract MaskTrackerOptions autoBuild();

    /**
     * Validates and builds the options.
     *
     * @throws IllegalArgumentException if the options are inconsistent.
     */
    public final MaskTrackerOptions build() {
      MaskTrackerOptions options = autoBuild();
      if (options.runningMode() == RunningMode.IMAGE) {
        throw new IllegalArgumentException("MaskTracker does not support the IMAGE running mode.");
      }
      if ((options.runningMode() == RunningMode.LIVE_STREAM)
          != options.resultListener().isPresent()) {
        throw new IllegalArgumentException(
            "A result listener must be set if and only if the running mode is LIVE_STREAM.");
      }
      if (options.runningMode() != RunningMode.LIVE_STREAM && options.errorListener().isPresent()) {
        throw new IllegalArgumentException(
            "An error listener can only be set if the running mode is LIVE_STREAM.");
      }
      if (options.outputMaskAsTexture() && options.glContextHandle() == 0L) {
        throw new IllegalArgumentException(
            "outputMaskAsTexture requires a non-zero glContextHandle.");
      }
      if (options.outputMaskAsTexture() && options.maskType() == MaskType.RAW_LOGITS) {
        throw new IllegalArgumentException(
            "outputMaskAsTexture is not supported with MaskType.RAW_LOGITS.");
      }
      return options;
    }
  }
}
