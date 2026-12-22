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

import android.graphics.RectF;
import androidx.annotation.Keep;
import androidx.annotation.Nullable;
import com.google.auto.value.AutoValue;
import com.google.common.collect.ImmutableList;
import com.google.mediapipe.framework.GraphTextureFrame;
import com.google.mediapipe.framework.TextureFrame;
import com.google.mediapipe.framework.image.ByteBufferImageBuilder;
import com.google.mediapipe.framework.image.MPImage;
import com.google.mediapipe.tasks.core.TaskResult;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/** The result of tracking objects in a frame with {@link MaskTracker}. */
@AutoValue
public abstract class MaskTrackerResult implements TaskResult {

  /** Metadata for a single tracked object. */
  @AutoValue
  public abstract static class TrackedObject {
    /** The id passed to {@link MaskTracker#addObject}. */
    public abstract int id();

    /** Object score logit. Higher is better; negative means the object is lost. */
    public abstract float score();

    /** Predicted IoU of the mask, in [0, 1]. */
    public abstract float iouPrediction();

    /**
     * Bounding box in normalized coordinates (origin top-left). All zeros ({@code (0, 0, 0, 0)})
     * when the object is lost or not yet decoded.
     */
    public RectF boundingBox() {
      return new RectF(rawBoundingBox());
    }

    abstract RectF rawBoundingBox();

    static TrackedObject create(int id, float score, float iouPrediction, RectF boundingBox) {
      return new AutoValue_MaskTrackerResult_TrackedObject(id, score, iouPrediction, boundingBox);
    }
  }

  public abstract ImmutableList<TrackedObject> trackedObjects();

  /**
   * Output masks in the format configured by {@link MaskTrackerOptions#maskType()} (empty when
   * {@code maskType} is {@code NONE} or when no objects are tracked).
   */
  public abstract ImmutableList<MPImage> masks();

  /**
   * GPU-resident output masks when {@link MaskTrackerOptions#outputMaskAsTexture()} is {@code true}
   * and masks are produced on the GPU (empty otherwise). Each frame uses deferred GPU sync: call
   * {@link TextureFrame#getTextureName()} on the consuming GL thread to wait on the producer fence,
   * then call {@link TextureFrame#release()} on that GL thread once drawing is submitted (or on any
   * thread if {@code getTextureName()} was never called).
   */
  public abstract ImmutableList<TextureFrame> maskTextures();

  /** Region of interest used for tracking the next frame, in normalized coordinates. */
  public RectF roi() {
    return new RectF(rawRoi());
  }

  abstract RectF rawRoi();

  /**
   * Region of interest used to process this frame, in normalized coordinates. {@code RAW_LOGITS}
   * masks are relative to {@code prevRoi}.
   */
  public RectF prevRoi() {
    return new RectF(rawPrevRoi());
  }

  abstract RectF rawPrevRoi();

  /** Timestamp of the frame this result belongs to. */
  @Override
  public abstract long timestampMs();

  /**
   * Called from JNI. {@code boxes}, {@code roi}, and {@code prevRoi} are (left, top, right, bottom)
   * tuples. {@code masks} are direct ByteBuffers of size {@code maskWidth} x {@code maskHeight} in
   * {@code maskFormat} ({@link MPImage#IMAGE_FORMAT_RGBA} or {@link MPImage#IMAGE_FORMAT_VEC32F1}),
   * or null.
   */
  @Keep
  static MaskTrackerResult createFromNative(
      int[] ids,
      float[] scores,
      float[] ious,
      float[] boxes,
      @Nullable ByteBuffer[] maskBuffers,
      @Nullable long[] maskTextureHandles,
      int maskWidth,
      int maskHeight,
      int maskFormat,
      float[] roi,
      float[] prevRoi,
      long timestampMs) {
    ImmutableList.Builder<TextureFrame> maskTextures =
        ImmutableList.builderWithExpectedSize(
            maskTextureHandles != null ? maskTextureHandles.length : 0);
    boolean ownershipTransferred = false;
    int wrappedCount = 0;
    try {
      if (maskTextureHandles != null) {
        long timestampUs = timestampMs * 1000L;
        for (long handle : maskTextureHandles) {
          GraphTextureFrame frame =
              new GraphTextureFrame(handle, timestampUs, /* deferredSync= */ true);
          maskTextures.add(frame);
          wrappedCount++;
        }
      }
      ImmutableList.Builder<TrackedObject> objects =
          ImmutableList.builderWithExpectedSize(ids.length);
      for (int i = 0; i < ids.length; ++i) {
        objects.add(
            TrackedObject.create(
                ids[i],
                scores[i],
                ious[i],
                new RectF(boxes[4 * i], boxes[4 * i + 1], boxes[4 * i + 2], boxes[4 * i + 3])));
      }
      ImmutableList.Builder<MPImage> masks = ImmutableList.builder();
      if (maskBuffers != null) {
        for (ByteBuffer buffer : maskBuffers) {
          buffer.order(ByteOrder.nativeOrder());
          masks.add(new ByteBufferImageBuilder(buffer, maskWidth, maskHeight, maskFormat).build());
        }
      }
      MaskTrackerResult result =
          new AutoValue_MaskTrackerResult(
              objects.build(),
              masks.build(),
              maskTextures.build(),
              new RectF(roi[0], roi[1], roi[2], roi[3]),
              new RectF(prevRoi[0], prevRoi[1], prevRoi[2], prevRoi[3]),
              timestampMs);
      ownershipTransferred = true;
      return result;
    } finally {
      if (!ownershipTransferred && maskTextureHandles != null) {
        for (TextureFrame frame : maskTextures.build()) {
          frame.release();
        }
        for (int i = wrappedCount; i < maskTextureHandles.length; ++i) {
          MaskTracker.nativeReleaseMaskTexture(maskTextureHandles[i]);
        }
      }
    }
  }
}
