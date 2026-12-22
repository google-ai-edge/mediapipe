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

import android.content.Context;
import android.graphics.Bitmap;
import androidx.annotation.GuardedBy;
import androidx.annotation.Keep;
import androidx.annotation.Nullable;
import androidx.annotation.VisibleForTesting;
import com.google.common.base.Preconditions;
import com.google.common.collect.ImmutableList;
import com.google.mediapipe.calculator.proto.InferenceCalculatorProto;
import com.google.mediapipe.framework.MediaPipeException;
import com.google.mediapipe.framework.image.BitmapExtractor;
import com.google.mediapipe.framework.image.ByteBufferExtractor;
import com.google.mediapipe.framework.image.MPImage;
import com.google.mediapipe.tasks.components.containers.NormalizedKeypoint;
import com.google.mediapipe.tasks.core.BaseOptionsUtils;
import com.google.mediapipe.tasks.core.JniConfig;
import com.google.mediapipe.tasks.core.proto.AccelerationProto;
import com.google.mediapipe.tasks.core.proto.BaseOptionsProto;
import com.google.mediapipe.tasks.core.proto.ExternalFileProto;
import com.google.mediapipe.tasks.vision.core.RunningMode;
import com.google.protobuf.ByteString;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.HashSet;
import java.util.Objects;
import java.util.Set;

/**
 * Tracks objects in videos. Objects are selected with points, a box, or a binary mask.
 *
 * <p>Usage (VIDEO mode):
 *
 * <pre>{@code
 * MaskTrackerOptions options =
 *     MaskTrackerOptions.builder()
 *         .setBaseOptions(
 *             BaseOptions.builder().setModelAssetPath("model.task").build())
 *         .build();
 * try (MaskTracker tracker = MaskTracker.createFromOptions(context, options)) {
 *   tracker.addObject(1, ObjectSelection.ofBox(new RectF(0.25f, 0.1f, 0.7f, 0.8f)));
 *   for (...) {
 *     MaskTrackerResult result = tracker.trackForVideo(frame, timestampMs);
 *   }
 * }
 * }</pre>
 *
 * <p>Input frames are copied to native memory as RGBA. Selection and result coordinates are
 * normalized to [0, 1] with the origin at the top-left corner.
 *
 * <p>This class is thread-safe: all methods may be called from any thread. In LIVE_STREAM mode the
 * result and error listeners run on an internal worker thread. They may call any method of the
 * tracker except {@link #close()}.
 */
public final class MaskTracker implements AutoCloseable {
  static {
    System.loadLibrary(JniConfig.INSTANCE.getVisionJniLib());
  }

  private final MaskTrackerOptions options;

  // Guards `nativeHandle`, `closing`, `closeFinished`, `inFlightCalls`, and
  // `activeCallbackThreads`. Never held across JNI calls or user callbacks, so callbacks calling
  // tracker methods while `reset()` or `close()` is in progress never deadlock.
  private final Object stateLock = new Object();

  @GuardedBy("stateLock")
  private long nativeHandle;

  @GuardedBy("stateLock")
  private boolean closing;

  @GuardedBy("stateLock")
  private boolean closeFinished;

  @GuardedBy("stateLock")
  private int inFlightCalls;

  @GuardedBy("stateLock")
  private final Set<Thread> activeCallbackThreads = new HashSet<>();

  private MaskTracker(MaskTrackerOptions options) {
    this.options = options;
  }

  /**
   * Creates a {@link MaskTracker}. Relative model paths are loaded from the app's assets.
   *
   * @throws MediaPipeException if the tracker cannot be created.
   */
  public static MaskTracker createFromOptions(Context context, MaskTrackerOptions options) {
    Objects.requireNonNull(context, "context must not be null");
    Objects.requireNonNull(options, "options must not be null");
    BaseOptionsProto.BaseOptions baseOptions =
        resolveModelAsset(
            context,
            withDefaultNpuDispatchLibraryPath(
                context,
                BaseOptionsUtils.convertBaseOptionsToProto(
                    options.baseOptions(), /* useLiteRt= */ true)));
    String appId = BaseOptionsUtils.getAppId(context);
    String appVersion = BaseOptionsUtils.getAppVersion(context);
    MaskTracker tracker = new MaskTracker(options);
    long handle =
        nativeCreate(
            tracker,
            baseOptions.toByteArray(),
            appId,
            appVersion,
            BaseOptionsUtils.HOST_ENVIRONMENT_ANDROID,
            BaseOptionsUtils.HOST_SYSTEM_ANDROID,
            toNativeRunningMode(options.runningMode()),
            toNativeMaskType(options.maskType()),
            toMaskColorFloats(options.maskColors()),
            options.enableRoiTracking(),
            options.glContextHandle(),
            options.outputMaskAsTexture());
    if (handle == 0) {
      throw new MediaPipeException(
          MediaPipeException.StatusCode.INTERNAL, "Error creating MaskTracker.");
    }
    synchronized (tracker.stateLock) {
      tracker.nativeHandle = handle;
    }
    return tracker;
  }

  private static int toNativeRunningMode(RunningMode runningMode) {
    switch (runningMode) {
      case VIDEO:
        return 2;
      case LIVE_STREAM:
        return 3;
      default:
        throw new IllegalArgumentException(
            "Unsupported running mode for MaskTracker: " + runningMode);
    }
  }

  private static int toNativeMaskType(MaskTrackerOptions.MaskType maskType) {
    switch (maskType) {
      case NONE:
        return 0;
      case OBJECT_MASKS:
        return 1;
      case CATEGORY_MASK:
        return 2;
      case PACKED_BINARY_MASKS:
        return 3;
      case RAW_LOGITS:
        return 4;
    }
    throw new IllegalArgumentException("Unsupported mask type for MaskTracker: " + maskType);
  }

  @Nullable
  private static float[] toMaskColorFloats(ImmutableList<MaskTrackerOptions.MaskColor> colors) {
    if (colors.isEmpty()) {
      return null;
    }
    float[] flat = new float[4 * colors.size()];
    for (int i = 0; i < colors.size(); ++i) {
      MaskTrackerOptions.MaskColor c = colors.get(i);
      flat[4 * i] = c.r();
      flat[4 * i + 1] = c.g();
      flat[4 * i + 2] = c.b();
      flat[4 * i + 3] = c.a();
    }
    return flat;
  }

  private static float[] toPointCoords(ImmutableList<NormalizedKeypoint> points) {
    float[] coords = new float[2 * points.size()];
    for (int i = 0; i < points.size(); ++i) {
      coords[2 * i] = points.get(i).x();
      coords[2 * i + 1] = points.get(i).y();
    }
    return coords;
  }

  private static int[] toStrokeCounts(ImmutableList<StrokeSelection.Stroke> strokes) {
    int[] counts = new int[strokes.size()];
    for (int i = 0; i < strokes.size(); ++i) {
      counts[i] = strokes.get(i).points().size();
    }
    return counts;
  }

  private static float[] toStrokeCoords(ImmutableList<StrokeSelection.Stroke> strokes) {
    long totalPoints = 0;
    for (StrokeSelection.Stroke stroke : strokes) {
      totalPoints += stroke.points().size();
    }
    Preconditions.checkArgument(
        totalPoints <= Integer.MAX_VALUE / 2, "Too many stroke points: %s", totalPoints);
    float[] coords = new float[(int) (totalPoints * 2)];
    int offset = 0;
    for (StrokeSelection.Stroke stroke : strokes) {
      for (NormalizedKeypoint pt : stroke.points()) {
        coords[offset++] = pt.x();
        coords[offset++] = pt.y();
      }
    }
    return coords;
  }

  @Nullable
  private static float[] toBoxFloats(ObjectSelection selection) {
    return selection.box().map(b -> new float[] {b.left, b.top, b.right, b.bottom}).orElse(null);
  }

  /**
   * Starts tracking a new object with the given unique {@code id}, from the next frame on, using
   * points and/or a bounding box.
   */
  public void addObject(int id, ObjectSelection selection) {
    Objects.requireNonNull(selection, "selection must not be null");
    float[] positiveCoords = toPointCoords(selection.positivePoints());
    float[] negativeCoords = toPointCoords(selection.negativePoints());
    float[] box = toBoxFloats(selection);
    long handle = acquireHandle();
    try {
      nativeAddObject(handle, id, positiveCoords, negativeCoords, box);
    } finally {
      releaseHandle();
    }
  }

  /**
   * Starts tracking a new object with the given unique {@code id}, from the next frame on, using an
   * 8-bit binary mask (non-zero values in the first channel mark the object).
   */
  public void addObject(int id, MPImage mask) {
    Objects.requireNonNull(mask, "mask must not be null");
    ByteBuffer maskBuffer = toDirectMaskRgba(mask);
    long handle = acquireHandle();
    try {
      nativeAddObjectFromMask(handle, id, maskBuffer, mask.getWidth(), mask.getHeight());
    } finally {
      releaseHandle();
    }
  }

  /**
   * Starts tracking a new object with the given unique {@code id}, from the next frame on, using
   * strokes.
   *
   * <p>Always requires at least one positive stroke with a point, even when {@link
   * #supportsStrokes()} is {@code true}. Models without stroke inputs emulate strokes with points
   * sampled along the positive strokes and ignore negative strokes.
   */
  public void addObject(int id, StrokeSelection strokes) {
    Objects.requireNonNull(strokes, "strokes must not be null");
    float[] positiveCoords = toStrokeCoords(strokes.positiveStrokes());
    int[] positiveCounts = toStrokeCounts(strokes.positiveStrokes());
    float[] negativeCoords = toStrokeCoords(strokes.negativeStrokes());
    int[] negativeCounts = toStrokeCounts(strokes.negativeStrokes());
    long handle = acquireHandle();
    try {
      nativeAddObjectFromStrokes(
          handle, id, positiveCoords, positiveCounts, negativeCoords, negativeCounts);
    } finally {
      releaseHandle();
    }
  }

  /**
   * Restarts tracking the object with the given {@code id} from a new point and/or box selection,
   * keeping its {@code id} and position in the results.
   */
  public void updateObject(int id, ObjectSelection selection) {
    Objects.requireNonNull(selection, "selection must not be null");
    float[] positiveCoords = toPointCoords(selection.positivePoints());
    float[] negativeCoords = toPointCoords(selection.negativePoints());
    float[] box = toBoxFloats(selection);
    long handle = acquireHandle();
    try {
      nativeUpdateObject(handle, id, positiveCoords, negativeCoords, box);
    } finally {
      releaseHandle();
    }
  }

  /**
   * Restarts tracking the object with the given {@code id} from a new 8-bit binary mask, keeping
   * its {@code id} and position in the results.
   */
  public void updateObject(int id, MPImage mask) {
    Objects.requireNonNull(mask, "mask must not be null");
    ByteBuffer maskBuffer = toDirectMaskRgba(mask);
    long handle = acquireHandle();
    try {
      nativeUpdateObjectFromMask(handle, id, maskBuffer, mask.getWidth(), mask.getHeight());
    } finally {
      releaseHandle();
    }
  }

  /**
   * Updates tracking of the object with the given {@code id} using strokes, keeping its {@code id}
   * and position in the results.
   *
   * <p>With a model that has stroke inputs (see {@link #supportsStrokes()}), strokes refine the
   * latest mask of the object: positive strokes add to it, negative strokes remove from it. Pass
   * all strokes of the current gesture (e.g. a stroke as it grows while the user draws it), not
   * only its new part. Models without stroke inputs restart tracking from points sampled along the
   * positive strokes.
   */
  public void updateObject(int id, StrokeSelection strokes) {
    Objects.requireNonNull(strokes, "strokes must not be null");
    float[] positiveCoords = toStrokeCoords(strokes.positiveStrokes());
    int[] positiveCounts = toStrokeCounts(strokes.positiveStrokes());
    float[] negativeCoords = toStrokeCoords(strokes.negativeStrokes());
    int[] negativeCounts = toStrokeCounts(strokes.negativeStrokes());
    long handle = acquireHandle();
    try {
      nativeUpdateObjectFromStrokes(
          handle, id, positiveCoords, positiveCounts, negativeCoords, negativeCounts);
    } finally {
      releaseHandle();
    }
  }

  /**
   * Returns whether the loaded model has stroke inputs. If {@code true}, strokes are used as drawn
   * and {@link #updateObject(int, StrokeSelection)} refines the latest mask; otherwise strokes are
   * emulated with points sampled along the positive strokes.
   */
  public boolean supportsStrokes() {
    long handle = acquireHandle();
    try {
      return nativeSupportsStrokes(handle);
    } finally {
      releaseHandle();
    }
  }

  /** Stops tracking the object with the given {@code id}. */
  public void removeObject(int id) {
    long handle = acquireHandle();
    try {
      nativeRemoveObject(handle, id);
    } finally {
      releaseHandle();
    }
  }

  /**
   * Stops tracking all objects and resets the internal tracking state, including the timestamp
   * monotonicity watermark so a new clip can start from timestamp 0.
   */
  public void reset() {
    long handle = acquireHandle();
    try {
      nativeReset(handle);
    } finally {
      releaseHandle();
    }
  }

  /** VIDEO mode: tracks the objects in {@code frame}. Timestamps must increase monotonically. */
  public MaskTrackerResult trackForVideo(MPImage frame, long timestampMs) {
    Objects.requireNonNull(frame, "frame must not be null");
    if (options.runningMode() != RunningMode.VIDEO) {
      throw new IllegalStateException("trackForVideo() requires the VIDEO running mode.");
    }
    ByteBuffer rgba = toDirectRgba(frame);
    long handle = acquireHandle();
    try {
      return nativeTrackForVideo(handle, rgba, frame.getWidth(), frame.getHeight(), timestampMs);
    } finally {
      releaseHandle();
    }
  }

  /**
   * VIDEO mode: tracks the objects in an external OpenGL {@code GL_TEXTURE_2D} RGBA texture without
   * copying pixels to the CPU. Timestamps must increase monotonically.
   *
   * <p>Requires {@link MaskTrackerOptions#glContextHandle()} to be set to a shared EGL context, and
   * the caller's GL context must be current on the calling thread so a GPU sync fence can be
   * attached before the tracker reads the texture.
   */
  public MaskTrackerResult trackForVideo(int textureName, int width, int height, long timestampMs) {
    if (options.runningMode() != RunningMode.VIDEO) {
      throw new IllegalStateException("trackForVideo() requires the VIDEO running mode.");
    }
    if (options.glContextHandle() == 0L) {
      throw new IllegalStateException(
          "MaskTrackerOptions.glContextHandle() must be set to use GPU texture input.");
    }
    long handle = acquireHandle();
    try {
      return nativeTrackForVideoTexture(handle, textureName, width, height, timestampMs);
    } finally {
      releaseHandle();
    }
  }

  /**
   * LIVE_STREAM mode: queues {@code frame}. Frames that arrive while the tracker is busy replace
   * older pending frames, which are dropped without a result.
   *
   * <p>The result listener receives each result together with the {@code frame} it was computed
   * from, and {@link MaskTrackerResult#timestampMs()} is the {@code timestampMs} given here. Use
   * either of them to draw the masks on the matching frame: results arrive with a delay, so the
   * latest camera frame is usually newer than the frame of the result.
   */
  public void trackAsync(MPImage frame, long timestampMs) {
    Objects.requireNonNull(frame, "frame must not be null");
    if (options.runningMode() != RunningMode.LIVE_STREAM) {
      throw new IllegalStateException("trackAsync() requires the LIVE_STREAM running mode.");
    }
    ByteBuffer rgba = toDirectRgba(frame);
    long handle = acquireHandle();
    try {
      nativeTrackAsync(handle, rgba, frame.getWidth(), frame.getHeight(), timestampMs, frame);
    } finally {
      releaseHandle();
    }
  }

  /**
   * LIVE_STREAM mode: queues an external OpenGL {@code GL_TEXTURE_2D} RGBA texture without copying
   * pixels to the CPU. Frames that arrive while the tracker is busy replace older pending frames,
   * which are dropped without a result.
   *
   * <p>Requires {@link MaskTrackerOptions#glContextHandle()} to be set to a shared EGL context, and
   * the caller's GL context must be current on the calling thread so a GPU sync fence can be
   * attached before the tracker reads the texture.
   *
   * <p>When {@code releaseCallback} is non-null, it is invoked on an internal thread once the GPU
   * has finished reading the texture (including when a queued frame is dropped). It is not invoked
   * if this method throws. In the result listener, the {@code MPImage} input argument is {@code
   * null}; use {@link MaskTrackerResult#timestampMs()} to match the result to the frame.
   */
  public void trackAsync(
      int textureName,
      int width,
      int height,
      long timestampMs,
      @Nullable Runnable releaseCallback) {
    if (options.runningMode() != RunningMode.LIVE_STREAM) {
      throw new IllegalStateException("trackAsync() requires the LIVE_STREAM running mode.");
    }
    if (options.glContextHandle() == 0L) {
      throw new IllegalStateException(
          "MaskTrackerOptions.glContextHandle() must be set to use GPU texture input.");
    }
    Runnable trackedReleaseCallback =
        releaseCallback == null
            ? null
            : () -> {
              Thread current = Thread.currentThread();
              synchronized (stateLock) {
                activeCallbackThreads.add(current);
              }
              try {
                releaseCallback.run();
              } finally {
                synchronized (stateLock) {
                  activeCallbackThreads.remove(current);
                }
              }
            };
    long handle = acquireHandle();
    try {
      nativeTrackAsyncTexture(
          handle, textureName, width, height, timestampMs, trackedReleaseCallback);
    } finally {
      releaseHandle();
    }
  }

  /**
   * Shuts down the tracker. Returns once the tracker is shut down, also when another thread is
   * already closing it. Must not be called from the result or error listener.
   */
  @Override
  public void close() {
    long handleToClose;
    synchronized (stateLock) {
      if (activeCallbackThreads.contains(Thread.currentThread())) {
        throw new MediaPipeException(
            MediaPipeException.StatusCode.FAILED_PRECONDITION,
            "close() cannot be called from a tracker callback.");
      }
      boolean interrupted = false;
      try {
        if (closing) {
          // Another thread is closing the tracker: wait until it is shut down.
          while (!closeFinished) {
            try {
              stateLock.wait();
            } catch (InterruptedException e) {
              interrupted = true;
            }
          }
          return;
        }
        if (nativeHandle == 0) {
          return;
        }
        closing = true;
        while (inFlightCalls > 0) {
          try {
            stateLock.wait();
          } catch (InterruptedException e) {
            interrupted = true;
          }
        }
        handleToClose = nativeHandle;
        nativeHandle = 0;
      } finally {
        if (interrupted) {
          Thread.currentThread().interrupt();
        }
      }
    }
    try {
      // Waits for the frame that is being processed and for its callbacks.
      nativeClose(handleToClose);
    } finally {
      synchronized (stateLock) {
        closeFinished = true;
        stateLock.notifyAll();
      }
    }
  }

  // Called from JNI on the tracker's worker thread (LIVE_STREAM mode).
  @Keep
  @SuppressWarnings("unused")
  private void onResult(MaskTrackerResult result, @Nullable MPImage frame) {
    Thread current = Thread.currentThread();
    synchronized (stateLock) {
      activeCallbackThreads.add(current);
    }
    try {
      options.resultListener().ifPresent(listener -> listener.run(result, frame));
    } finally {
      synchronized (stateLock) {
        activeCallbackThreads.remove(current);
      }
    }
  }

  // Called from JNI on the tracker's worker thread (LIVE_STREAM mode).
  @Keep
  @SuppressWarnings("unused")
  private void onError(int statusCode, byte[] message) {
    RuntimeException e =
        new MediaPipeException(statusCode, new String(message, StandardCharsets.UTF_8));
    Thread current = Thread.currentThread();
    synchronized (stateLock) {
      activeCallbackThreads.add(current);
    }
    try {
      if (options.errorListener().isPresent()) {
        options.errorListener().get().onError(e);
      } else {
        throw e;
      }
    } finally {
      synchronized (stateLock) {
        activeCallbackThreads.remove(current);
      }
    }
  }

  private long acquireHandle() {
    synchronized (stateLock) {
      if (closing || nativeHandle == 0) {
        throw new IllegalStateException("MaskTracker is closed.");
      }
      inFlightCalls++;
      return nativeHandle;
    }
  }

  private void releaseHandle() {
    synchronized (stateLock) {
      inFlightCalls--;
      if (closing && inFlightCalls == 0) {
        stateLock.notifyAll();
      }
    }
  }

  /**
   * Expands a single-channel {@code width} x {@code height} image, with rows of {@code rowBytes}
   * bytes, to a direct RGBA buffer.
   */
  private static ByteBuffer expandAlphaToDirectRgba(
      ByteBuffer alpha, int width, int height, int rowBytes) {
    ByteBuffer src = alpha.duplicate();
    long pixelCount = (long) width * height;
    Preconditions.checkArgument(
        width > 0 && height > 0 && pixelCount <= Integer.MAX_VALUE / 4,
        "Unsupported mask size: %s x %s",
        width,
        height);
    Preconditions.checkArgument(
        rowBytes >= width && src.remaining() >= (long) rowBytes * (height - 1) + width,
        "Expected a single-channel mask buffer of %s x %s pixels, got %s bytes",
        width,
        height,
        src.remaining());
    int start = src.position();
    ByteBuffer direct =
        ByteBuffer.allocateDirect((int) (pixelCount * 4)).order(ByteOrder.nativeOrder());
    for (int y = 0; y < height; ++y) {
      int row = start + y * rowBytes;
      for (int x = 0; x < width; ++x) {
        byte v = src.get(row + x);
        direct.put(v).put(v).put(v).put((byte) 255);
      }
    }
    direct.rewind();
    return direct;
  }

  private static ByteBuffer toDirectMaskRgba(MPImage image) {
    Bitmap bitmap = null;
    try {
      bitmap = BitmapExtractor.extract(image);
    } catch (IllegalArgumentException e) {
      // Not backed by a Bitmap.
    }
    if (bitmap != null && bitmap.getConfig() == Bitmap.Config.ALPHA_8) {
      ByteBuffer alpha = ByteBuffer.allocate(bitmap.getByteCount()).order(ByteOrder.nativeOrder());
      bitmap.copyPixelsToBuffer(alpha);
      alpha.rewind();
      return expandAlphaToDirectRgba(
          alpha, bitmap.getWidth(), bitmap.getHeight(), bitmap.getRowBytes());
    }
    if (bitmap == null) {
      try {
        ByteBuffer alpha = ByteBufferExtractor.extract(image, MPImage.IMAGE_FORMAT_ALPHA);
        return expandAlphaToDirectRgba(
            alpha, image.getWidth(), image.getHeight(), image.getWidth());
      } catch (IllegalArgumentException e) {
        // Fall through to RGBA extraction.
      }
    }
    return toDirectRgba(image);
  }

  private static ByteBuffer toDirectRgba(MPImage image) {
    // Bitmaps (e.g. camera frames) are premultiplied, which ByteBufferExtractor rejects. Copy the
    // pixels directly; ARGB_8888 bitmaps are laid out as RGBA in memory.
    Bitmap bitmap = null;
    try {
      bitmap = BitmapExtractor.extract(image);
    } catch (IllegalArgumentException e) {
      // Not backed by a Bitmap.
    }
    if (bitmap != null) {
      Bitmap rgbaBitmap = bitmap;
      boolean copied = false;
      if (bitmap.getConfig() != Bitmap.Config.ARGB_8888) {
        rgbaBitmap = bitmap.copy(Bitmap.Config.ARGB_8888, /* isMutable= */ false);
        if (rgbaBitmap == null) {
          throw new IllegalArgumentException(
              "Unsupported or recycled Bitmap config: " + bitmap.getConfig());
        }
        copied = true;
      }
      try {
        ByteBuffer direct =
            ByteBuffer.allocateDirect(rgbaBitmap.getByteCount()).order(ByteOrder.nativeOrder());
        rgbaBitmap.copyPixelsToBuffer(direct);
        direct.rewind();
        return direct;
      } finally {
        if (copied) {
          rgbaBitmap.recycle();
        }
      }
    }
    ByteBuffer buffer = ByteBufferExtractor.extract(image, MPImage.IMAGE_FORMAT_RGBA);
    long requiredBytes = (long) image.getWidth() * image.getHeight() * 4L;
    if (buffer.remaining() < requiredBytes) {
      throw new IllegalArgumentException(
          "Expected an RGBA ByteBuffer with at least "
              + requiredBytes
              + " remaining bytes, got "
              + buffer.remaining());
    }
    if (buffer.isDirect() && buffer.position() == 0) {
      return buffer;
    }
    ByteBuffer direct =
        ByteBuffer.allocateDirect(buffer.remaining()).order(ByteOrder.nativeOrder());
    direct.put(buffer.duplicate());
    direct.rewind();
    return direct;
  }

  @VisibleForTesting
  static BaseOptionsProto.BaseOptions withDefaultNpuDispatchLibraryPath(
      Context context, BaseOptionsProto.BaseOptions baseOptions) {
    if (!baseOptions.getAcceleration().getLitert().hasNpu()
        || !baseOptions.getAcceleration().getLitert().getNpu().getDispatchLibraryPath().isEmpty()) {
      return baseOptions;
    }
    if (context == null || context.getApplicationInfo() == null) {
      return baseOptions;
    }
    String nativeLibraryDir = context.getApplicationInfo().nativeLibraryDir;
    if (nativeLibraryDir == null || nativeLibraryDir.isEmpty()) {
      return baseOptions;
    }
    AccelerationProto.Acceleration acceleration = baseOptions.getAcceleration();
    InferenceCalculatorProto.InferenceCalculatorOptions.Delegate.LiteRt liteRt =
        acceleration.getLitert();
    return baseOptions.toBuilder()
        .setAcceleration(
            acceleration.toBuilder()
                .setLitert(
                    liteRt.toBuilder()
                        .setNpu(
                            liteRt.getNpu().toBuilder().setDispatchLibraryPath(nativeLibraryDir))))
        .build();
  }

  private static BaseOptionsProto.BaseOptions resolveModelAsset(
      Context context, BaseOptionsProto.BaseOptions baseOptions) {
    ExternalFileProto.ExternalFile modelAsset = baseOptions.getModelAsset();
    if (!modelAsset.hasFileName() || modelAsset.getFileName().startsWith("/")) {
      return baseOptions;
    }
    // The JNI library has no access to Android assets, so load them here.
    try (InputStream stream = context.getAssets().open(modelAsset.getFileName())) {
      ByteString content = ByteString.readFrom(stream);
      return baseOptions.toBuilder()
          .setModelAsset(modelAsset.toBuilder().clearFileName().setFileContent(content))
          .build();
    } catch (IOException e) {
      throw new IllegalArgumentException(
          "Failed to load model asset " + modelAsset.getFileName() + ": " + e.getMessage(), e);
    }
  }

  private static native long nativeCreate(
      MaskTracker tracker,
      byte[] baseOptionsBytes,
      String appId,
      String appVersion,
      int hostEnvironment,
      int hostSystem,
      int runningMode,
      int maskType,
      float[] maskColors,
      boolean enableRoiTracking,
      long glContextHandle,
      boolean outputMaskAsTexture);

  static native void nativeReleaseMaskTexture(long nativeHandle);

  private static native void nativeAddObject(
      long handle, int id, float[] positiveCoords, float[] negativeCoords, float[] box);

  private static native void nativeAddObjectFromMask(
      long handle, int id, ByteBuffer mask, int maskWidth, int maskHeight);

  private static native void nativeAddObjectFromStrokes(
      long handle,
      int id,
      float[] positiveCoords,
      int[] positiveCounts,
      float[] negativeCoords,
      int[] negativeCounts);

  private static native void nativeUpdateObject(
      long handle, int id, float[] positiveCoords, float[] negativeCoords, float[] box);

  private static native void nativeUpdateObjectFromMask(
      long handle, int id, ByteBuffer mask, int maskWidth, int maskHeight);

  private static native void nativeUpdateObjectFromStrokes(
      long handle,
      int id,
      float[] positiveCoords,
      int[] positiveCounts,
      float[] negativeCoords,
      int[] negativeCounts);

  private static native boolean nativeSupportsStrokes(long handle);

  private static native void nativeRemoveObject(long handle, int id);

  private static native void nativeReset(long handle);

  private static native MaskTrackerResult nativeTrackForVideo(
      long handle, ByteBuffer rgba, int width, int height, long timestampMs);

  private static native MaskTrackerResult nativeTrackForVideoTexture(
      long handle, int textureName, int width, int height, long timestampMs);

  private static native void nativeTrackAsync(
      long handle, ByteBuffer rgba, int width, int height, long timestampMs, MPImage frame);

  private static native void nativeTrackAsyncTexture(
      long handle,
      int textureName,
      int width,
      int height,
      long timestampMs,
      @Nullable Runnable releaseCallback);

  private static native void nativeClose(long handle);
}
