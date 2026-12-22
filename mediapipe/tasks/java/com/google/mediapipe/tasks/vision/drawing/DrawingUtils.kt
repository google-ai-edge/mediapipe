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

package com.google.mediapipe.tasks.vision.drawing

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import androidx.annotation.ColorInt
import com.google.mediapipe.framework.image.BitmapExtractor
import com.google.mediapipe.framework.image.ByteBufferExtractor
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.components.containers.Connection
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.jvm.optionals.getOrDefault
import kotlin.math.roundToInt

/** Rendering style for binary or foreground segmentation and tracking masks. */
enum class MaskStyle {
  /** Solid translucent fill over foreground pixels. */
  OVERLAY,

  /** Soft-edge feathered fill over foreground pixels. */
  SOFT_OVERLAY,

  /** Anti-aliased contour outline around foreground mask boundaries. */
  OUTLINE,
}

/**
 * Styling options for drawing landmarks, connectors, and bounding boxes with [DrawingUtils].
 *
 * Mirrors the MediaPipe Tasks Web `DrawingOptions` configuration.
 */
data class DrawingSpec
@JvmOverloads
constructor(
  @param:ColorInt val color: Int = Color.WHITE,
  val lineWidth: Float = 4f,
  val radius: Float = 6f,
  @param:ColorInt val fillColor: Int? = null,
)

/**
 * Lightweight, decoupled Android drawing utility for MediaPipe Vision Tasks outputs (segmentation
 * masks, tracker overlays/outlines, landmarks, connectors, and bounding boxes).
 *
 * Mirrors the Web `DrawingUtils` helper while keeping zero native (`.so`) or task runtime
 * dependencies. A single instance may be reused across frames (for example, across `View.onDraw` or
 * `SurfaceHolder.lockCanvas` calls). On software canvases (`!canvas.isHardwareAccelerated`),
 * internal scratch buffers and bitmaps are reused across draws; on hardware-accelerated canvases, a
 * fresh [Bitmap] is allocated per mask draw so deferred display-list execution never observes
 * mutated or recycled pixel memory. Call [close] when done. Not thread-safe.
 */
class DrawingUtils : AutoCloseable {

  private val bitmapPaint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)
  private val strokePaint =
    Paint(Paint.ANTI_ALIAS_FLAG).apply {
      style = Paint.Style.STROKE
      strokeCap = Paint.Cap.ROUND
      strokeJoin = Paint.Join.ROUND
    }
  private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }

  private var scratchBitmap: Bitmap? = null
  @Suppress("KotlinArray") // Bitmap.setPixels requires an IntArray.
  private var scratchPixels: IntArray = IntArray(0)

  /**
   * Draws an RGBA8 (`IMAGE_FORMAT_RGBA`) or [Bitmap]-backed overlay mask directly onto [canvas]
   * with standard alpha blending (for example, pre-colorized RGBA masks or `MaskTracker`
   * `CATEGORY_MASK` outputs).
   */
  @JvmOverloads
  fun drawOverlayMask(canvas: Canvas, mask: MPImage, targetRect: RectF? = null, alpha: Float = 1f) {
    val clampedAlpha = (alpha.clampUnit() * 255f).roundToInt()
    if (clampedAlpha == 0 || mask.width <= 0 || mask.height <= 0) return

    bitmapPaint.alpha = clampedAlpha
    val dst = targetRect ?: RectF(0f, 0f, canvas.width.toFloat(), canvas.height.toFloat())
    val hasBitmapStorage =
      mask.containedImageProperties.any { it.storageType == MPImage.STORAGE_TYPE_BITMAP }
    if (hasBitmapStorage) {
      canvas.drawBitmap(BitmapExtractor.extract(mask), /* src= */ null, dst, bitmapPaint)
      return
    }

    val width = mask.width
    val height = mask.height
    val rgba = ByteBufferExtractor.extract(mask, MPImage.IMAGE_FORMAT_RGBA).duplicate()
    rgba.rewind()
    requireBufferCapacity(rgba, width, height, bytesPerPixel = 4)
    val pixelCount = width * height
    val pixels = acquireScratchPixels(pixelCount)
    for (i in 0 until pixelCount) {
      val base = i * 4
      val r = rgba.get(base).toInt() and 0xFF
      val g = rgba.get(base + 1).toInt() and 0xFF
      val b = rgba.get(base + 2).toInt() and 0xFF
      val a = rgba.get(base + 3).toInt() and 0xFF
      pixels[i] = Color.argb(a, r, g, b)
    }
    val bitmap = acquireBitmap(canvas, width, height)
    bitmap.setPixels(pixels, /* offset= */ 0, width, /* x= */ 0, /* y= */ 0, width, height)
    canvas.drawBitmap(bitmap, /* src= */ null, dst, bitmapPaint)
  }

  /**
   * Draws a byte-backed foreground mask (`STORAGE_TYPE_BYTEBUFFER` in `IMAGE_FORMAT_ALPHA`,
   * `IMAGE_FORMAT_RGB`, or `IMAGE_FORMAT_RGBA`, where the first/R channel encodes foreground
   * intensity, such as `MaskTracker` `OBJECT_MASKS`) onto [canvas] using [style] and [color].
   *
   * Unlike [drawOverlayMask], this method works directly on raw binary/foreground masks without
   * requiring the inference graph to pre-render soft overlays or outlines.
   */
  @JvmOverloads
  fun drawMask(
    canvas: Canvas,
    mask: MPImage,
    style: MaskStyle,
    @ColorInt color: Int,
    targetRect: RectF? = null,
    alpha: Float = 1f,
  ) {
    val width = mask.width
    val height = mask.height
    val clampedAlpha = alpha.clampUnit()
    if (width <= 0 || height <= 0 || clampedAlpha <= 0f) return

    val (buffer, stride) = requirePixelBuffer(mask, BYTE_MASK_STRIDES)
    val pixelCount = width * height
    val pixels = acquireScratchPixels(pixelCount)
    val baseA = (Color.alpha(color) / 255f) * clampedAlpha
    val r = Color.red(color)
    val g = Color.green(color)
    val b = Color.blue(color)

    if (style == MaskStyle.OVERLAY) {
      for (i in 0 until pixelCount) {
        val m = (buffer.get(i * stride).toInt() and 0xFF) / 255f
        val outA = (baseA * m * 255f).roundToInt().coerceIn(0, 255)
        pixels[i] = if (outA > 0) Color.argb(outA, r, g, b) else Color.TRANSPARENT
      }
      drawPixels(canvas, pixels, width, height, targetRect)
      return
    }

    fun sample(x: Int, y: Int): Float {
      val cx = x.coerceIn(0, width - 1)
      val cy = y.coerceIn(0, height - 1)
      return (buffer.get((cy * width + cx) * stride).toInt() and 0xFF) / 255f
    }

    for (y in 0 until height) {
      val rowOffset = y * width
      for (x in 0 until width) {
        val m =
          sample(x, y) * 0.25f +
            (sample(x - 1, y) + sample(x + 1, y) + sample(x, y - 1) + sample(x, y + 1)) * 0.125f +
            (sample(x - 1, y - 1) +
              sample(x + 1, y - 1) +
              sample(x - 1, y + 1) +
              sample(x + 1, y + 1)) * 0.0625f
        val weight =
          if (style == MaskStyle.SOFT_OVERLAY) {
            m
          } else {
            (4f * m * (1f - m) * 2f - 0.2f).coerceIn(0f, 1f)
          }
        val outA = (baseA * weight * 255f).roundToInt().coerceIn(0, 255)
        pixels[rowOffset + x] = if (outA > 0) Color.argb(outA, r, g, b) else Color.TRANSPARENT
      }
    }
    drawPixels(canvas, pixels, width, height, targetRect)
  }

  /**
   * Draws a byte-backed category mask (`STORAGE_TYPE_BYTEBUFFER` in `IMAGE_FORMAT_ALPHA`,
   * `IMAGE_FORMAT_RGB`, or `IMAGE_FORMAT_RGBA`, where the first channel stores `uint8` class
   * indices) onto [canvas] using [categoryColors].
   *
   * Mirrors Web `DrawingUtils.drawCategoryMask` for `ImageSegmenter` category masks. For
   * `InteractiveSegmenter` (`IMAGE_FORMAT_VEC32F1`), use [drawConfidenceMask]; for pre-colorized
   * `MaskTracker` `CATEGORY_MASK` outputs (RGBA8), use [drawOverlayMask].
   */
  @JvmOverloads
  fun drawCategoryMask(
    canvas: Canvas,
    mask: MPImage,
    categoryColors: Map<Int, Int>,
    @ColorInt backgroundColor: Int = Color.TRANSPARENT,
    targetRect: RectF? = null,
  ) {
    val width = mask.width
    val height = mask.height
    if (width <= 0 || height <= 0) return

    val (buffer, stride) = requirePixelBuffer(mask, BYTE_MASK_STRIDES)
    val pixelCount = width * height
    val pixels = acquireScratchPixels(pixelCount)
    @Suppress("KotlinArray") // 256-entry primitive LUT avoids per-pixel map lookup and Int boxing.
    val colorLut = IntArray(256) { backgroundColor }
    for ((category, color) in categoryColors) {
      if (category in 0..255) {
        colorLut[category] = color
      }
    }
    for (i in 0 until pixelCount) {
      val category = buffer.get(i * stride).toInt() and 0xFF
      pixels[i] = colorLut[category]
    }
    drawPixels(canvas, pixels, width, height, targetRect)
  }

  /**
   * Blends [backgroundColor] and [overlayColor] onto [canvas] using a byte-buffer-backed float32
   * (`STORAGE_TYPE_BYTEBUFFER`, `IMAGE_FORMAT_VEC32F1`) confidence mask.
   *
   * Mirrors Web `DrawingUtils.drawConfidenceMask` and works with `ImageSegmenter`,
   * `InteractiveSegmenter`, and `PoseLandmarker` confidence masks.
   */
  @JvmOverloads
  fun drawConfidenceMask(
    canvas: Canvas,
    mask: MPImage,
    @ColorInt overlayColor: Int,
    @ColorInt backgroundColor: Int = Color.TRANSPARENT,
    targetRect: RectF? = null,
  ) {
    val width = mask.width
    val height = mask.height
    if (width <= 0 || height <= 0) return

    val (rawBuffer, _) = requirePixelBuffer(mask, CONFIDENCE_MASK_STRIDES)
    val floatBuffer = rawBuffer.order(ByteOrder.nativeOrder()).asFloatBuffer()
    val pixelCount = width * height
    val pixels = acquireScratchPixels(pixelCount)

    val bgA = Color.alpha(backgroundColor) / 255f
    val bgR = (Color.red(backgroundColor) / 255f) * bgA
    val bgG = (Color.green(backgroundColor) / 255f) * bgA
    val bgB = (Color.blue(backgroundColor) / 255f) * bgA
    val fgA = Color.alpha(overlayColor) / 255f
    val fgR = (Color.red(overlayColor) / 255f) * fgA
    val fgG = (Color.green(overlayColor) / 255f) * fgA
    val fgB = (Color.blue(overlayColor) / 255f) * fgA

    // Interpolate in premultiplied RGBA space and unpremultiply so semi-confident pixels are not
    // darkened by c^2 when Bitmap.setPixels() premultiplies into ARGB_8888.
    for (i in 0 until pixelCount) {
      val c = floatBuffer.get(i).clampUnit()
      val inv = 1f - c
      val outA = bgA * inv + fgA * c
      if (outA <= 0f) {
        pixels[i] = Color.TRANSPARENT
      } else {
        val a = (outA * 255f).roundToInt().coerceIn(0, 255)
        val r = (((bgR * inv + fgR * c) / outA) * 255f).roundToInt().coerceIn(0, 255)
        val g = (((bgG * inv + fgG * c) / outA) * 255f).roundToInt().coerceIn(0, 255)
        val b = (((bgB * inv + fgB * c) / outA) * 255f).roundToInt().coerceIn(0, 255)
        pixels[i] = Color.argb(a, r, g, b)
      }
    }
    drawPixels(canvas, pixels, width, height, targetRect)
  }

  /** Draws normalized landmarks as circles onto [canvas]. */
  @JvmOverloads
  fun drawLandmarks(
    canvas: Canvas,
    landmarks: List<NormalizedLandmark>,
    spec: DrawingSpec = DrawingSpec(),
    imageWidth: Int = canvas.width,
    imageHeight: Int = canvas.height,
    minVisibility: Float = 0f,
    minPresence: Float = 0f,
  ) {
    if (landmarks.isEmpty() || !(spec.radius > 0f) || imageWidth <= 0 || imageHeight <= 0) return

    val fillColor = spec.fillColor ?: spec.color
    fillPaint.color = fillColor
    strokePaint.color = spec.color
    strokePaint.strokeWidth = spec.lineWidth

    for (landmark in landmarks) {
      if (!isLandmarkDrawable(landmark, minVisibility, minPresence)) continue
      val cx = landmark.x() * imageWidth
      val cy = landmark.y() * imageHeight
      canvas.drawCircle(cx, cy, spec.radius, fillPaint)
      if (spec.lineWidth > 0f && spec.fillColor != null) {
        canvas.drawCircle(cx, cy, spec.radius, strokePaint)
      }
    }
  }

  /** Draws lines connecting pairs of [landmarks] specified by [connections] onto [canvas]. */
  @JvmOverloads
  fun drawConnectors(
    canvas: Canvas,
    landmarks: List<NormalizedLandmark>,
    connections: Collection<Connection>,
    spec: DrawingSpec = DrawingSpec(),
    imageWidth: Int = canvas.width,
    imageHeight: Int = canvas.height,
    minVisibility: Float = 0f,
    minPresence: Float = 0f,
  ) {
    if (
      landmarks.isEmpty() ||
        connections.isEmpty() ||
        !(spec.lineWidth > 0f) ||
        imageWidth <= 0 ||
        imageHeight <= 0
    ) {
      return
    }

    strokePaint.color = spec.color
    strokePaint.strokeWidth = spec.lineWidth

    for (connection in connections) {
      val startIdx = connection.start()
      val endIdx = connection.end()
      if (startIdx !in landmarks.indices || endIdx !in landmarks.indices) continue
      val start = landmarks[startIdx]
      val end = landmarks[endIdx]
      if (!isLandmarkDrawable(start, minVisibility, minPresence)) continue
      if (!isLandmarkDrawable(end, minVisibility, minPresence)) continue
      canvas.drawLine(
        start.x() * imageWidth,
        start.y() * imageHeight,
        end.x() * imageWidth,
        end.y() * imageHeight,
        strokePaint,
      )
    }
  }

  /** Draws a bounding box rectangle in canvas pixel coordinates onto [canvas]. */
  @JvmOverloads
  fun drawBoundingBox(canvas: Canvas, boundingBox: RectF, spec: DrawingSpec = DrawingSpec()) {
    val fill = spec.fillColor
    if (fill != null) {
      fillPaint.color = fill
      canvas.drawRect(boundingBox, fillPaint)
    }
    if (spec.lineWidth > 0f) {
      strokePaint.color = spec.color
      strokePaint.strokeWidth = spec.lineWidth
      canvas.drawRect(boundingBox, strokePaint)
    }
  }

  @Suppress("KotlinArray") // Bitmap.setPixels requires an IntArray.
  override fun close() {
    scratchBitmap?.recycle()
    scratchBitmap = null
    scratchPixels = IntArray(0)
  }

  private fun drawPixels(
    canvas: Canvas,
    pixels: IntArray,
    width: Int,
    height: Int,
    targetRect: RectF?,
  ) {
    val bitmap = acquireBitmap(canvas, width, height)
    bitmap.setPixels(pixels, /* offset= */ 0, width, /* x= */ 0, /* y= */ 0, width, height)
    bitmapPaint.alpha = 255
    val dst = targetRect ?: RectF(0f, 0f, canvas.width.toFloat(), canvas.height.toFloat())
    canvas.drawBitmap(bitmap, /* src= */ null, dst, bitmapPaint)
  }

  @Suppress("UseKtx") // Avoids adding an androidx.core:core-ktx dependency.
  private fun acquireBitmap(canvas: Canvas, width: Int, height: Int): Bitmap {
    // Hardware-accelerated RecordingCanvas defers drawBitmap to RenderThread without copying
    // pixels, so reusing or recycling a single mutable scratch bitmap would corrupt earlier draws.
    if (canvas.isHardwareAccelerated) {
      return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
    }
    val existing = scratchBitmap
    if (
      existing != null &&
        !existing.isRecycled &&
        existing.width == width &&
        existing.height == height
    ) {
      return existing
    }
    existing?.recycle()
    return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).also { scratchBitmap = it }
  }

  @Suppress("KotlinArray") // Bitmap.setPixels requires an IntArray.
  private fun acquireScratchPixels(size: Int): IntArray {
    if (scratchPixels.size < size) {
      scratchPixels = IntArray(size)
    }
    return scratchPixels
  }

  private fun isLandmarkDrawable(
    landmark: NormalizedLandmark,
    minVisibility: Float,
    minPresence: Float,
  ): Boolean {
    val visibility = landmark.visibility().getOrDefault(1f)
    val presence = landmark.presence().getOrDefault(1f)
    return visibility >= minVisibility && presence >= minPresence
  }

  private fun requirePixelBuffer(
    mask: MPImage,
    allowedFormats: Map<Int, Int>,
  ): Pair<ByteBuffer, Int> {
    val properties = mask.containedImageProperties
    val format =
      properties.firstOrNull { it.storageType == MPImage.STORAGE_TYPE_BYTEBUFFER }?.imageFormat
        ?: properties.firstOrNull()?.imageFormat
        ?: MPImage.IMAGE_FORMAT_UNKNOWN
    val stride =
      requireNotNull(allowedFormats[format]) {
        "Unsupported MPImage format $format; expected one of ${allowedFormats.keys}."
      }
    val buffer = ByteBufferExtractor.extract(mask).duplicate()
    buffer.rewind()
    requireBufferCapacity(buffer, mask.width, mask.height, bytesPerPixel = stride)
    return buffer to stride
  }

  private fun requireBufferCapacity(
    buffer: ByteBuffer,
    width: Int,
    height: Int,
    bytesPerPixel: Int,
  ) {
    val requiredBytes = width.toLong() * height.toLong() * bytesPerPixel.toLong()
    require(requiredBytes <= Int.MAX_VALUE && buffer.remaining().toLong() >= requiredBytes) {
      "Mask buffer too small for ${width}x${height} (${bytesPerPixel}B/px): need $requiredBytes bytes, got ${buffer.remaining()}."
    }
  }

  companion object {
    private val BYTE_MASK_STRIDES =
      mapOf(
        MPImage.IMAGE_FORMAT_ALPHA to 1,
        MPImage.IMAGE_FORMAT_RGB to 3,
        MPImage.IMAGE_FORMAT_RGBA to 4,
      )
    private val CONFIDENCE_MASK_STRIDES = mapOf(MPImage.IMAGE_FORMAT_VEC32F1 to 4)
  }
}

/** Clamps a [Float] to `[0f, 1f]`, mapping `NaN` to `0f` so callers can safely round to `Int`. */
internal fun Float.clampUnit(): Float = if (isNaN()) 0f else coerceIn(0f, 1f)
