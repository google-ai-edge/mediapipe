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
import android.graphics.Rect
import android.graphics.RectF
import androidx.test.ext.junit.runners.AndroidJUnit4
import com.google.common.truth.Truth.assertThat
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.ByteBufferImageBuilder
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.components.containers.Connection
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Optional
import kotlin.test.assertFailsWith
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class DrawingUtilsTest {

  @Test
  fun drawOverlayMask_blendsRgbaByteBufferMaskOverBackground() {
    val target = Bitmap.createBitmap(2, 2, Bitmap.Config.ARGB_8888)
    target.eraseColor(Color.BLACK)
    val canvas = Canvas(target)

    // Top-left opaque blue, top-right transparent, bottom-left 50% green, bottom-right opaque red.
    val bytes =
      byteArrayOf(
        0,
        0,
        255.toByte(),
        255.toByte(),
        0,
        0,
        0,
        0,
        0,
        255.toByte(),
        0,
        128.toByte(),
        255.toByte(),
        0,
        0,
        255.toByte(),
      )
    val mask =
      ByteBufferImageBuilder(ByteBuffer.wrap(bytes), 2, 2, MPImage.IMAGE_FORMAT_RGBA).build()

    DrawingUtils().use { utils -> utils.drawOverlayMask(canvas, mask) }

    assertThat(target.getPixel(0, 0)).isEqualTo(Color.BLUE)
    assertThat(target.getPixel(1, 0)).isEqualTo(Color.BLACK)
    assertThat(Color.green(target.getPixel(0, 1))).isAtLeast(120)
    assertThat(target.getPixel(1, 1)).isEqualTo(Color.RED)
  }

  @Test
  fun drawOverlayMask_partialAlphaScalesMaskOpacity() {
    val target = Bitmap.createBitmap(2, 2, Bitmap.Config.ARGB_8888)
    target.eraseColor(Color.BLACK)
    val canvas = Canvas(target)

    val rgba = ByteArray(2 * 2 * 4)
    for (i in 0 until 4) {
      rgba[i * 4] = 255.toByte()
      rgba[i * 4 + 3] = 255.toByte()
    }
    val mask =
      ByteBufferImageBuilder(ByteBuffer.wrap(rgba), 2, 2, MPImage.IMAGE_FORMAT_RGBA).build()

    DrawingUtils().use { utils -> utils.drawOverlayMask(canvas, mask, alpha = 0.5f) }

    val red = Color.red(target.getPixel(0, 0))
    assertThat(red).isIn(115..140)
    assertThat(Color.green(target.getPixel(0, 0))).isEqualTo(0)
    assertThat(Color.blue(target.getPixel(0, 0))).isEqualTo(0)
  }

  @Test
  fun drawCategoryMask_mapsCategoryIndicesToConfiguredColors() {
    val target = Bitmap.createBitmap(2, 1, Bitmap.Config.ARGB_8888)
    target.eraseColor(Color.BLACK)
    val canvas = Canvas(target)

    val maskBytes = byteArrayOf(0, 1)
    val mask =
      ByteBufferImageBuilder(ByteBuffer.wrap(maskBytes), 2, 1, MPImage.IMAGE_FORMAT_ALPHA).build()

    DrawingUtils().use { utils ->
      utils.drawCategoryMask(
        canvas = canvas,
        mask = mask,
        categoryColors = mapOf(1 to Color.RED),
        backgroundColor = Color.TRANSPARENT,
      )
    }

    assertThat(target.getPixel(0, 0)).isEqualTo(Color.BLACK)
    assertThat(target.getPixel(1, 0)).isEqualTo(Color.RED)
  }

  @Test
  fun drawConfidenceMask_interpolatesBackgroundAndOverlayColors() {
    val target = Bitmap.createBitmap(3, 1, Bitmap.Config.ARGB_8888)
    target.eraseColor(Color.BLACK)
    val canvas = Canvas(target)

    val buffer = ByteBuffer.allocateDirect(3 * 4).order(ByteOrder.nativeOrder())
    buffer.asFloatBuffer().put(floatArrayOf(0.0f, 0.5f, 1.0f))
    val mask = ByteBufferImageBuilder(buffer, 3, 1, MPImage.IMAGE_FORMAT_VEC32F1).build()

    DrawingUtils().use { utils ->
      utils.drawConfidenceMask(
        canvas = canvas,
        mask = mask,
        overlayColor = Color.rgb(200, 0, 0),
        backgroundColor = Color.rgb(0, 100, 200),
      )
    }

    assertThat(target.getPixel(0, 0)).isEqualTo(Color.rgb(0, 100, 200))
    val mid = target.getPixel(1, 0)
    assertThat(Color.red(mid)).isIn(95..105)
    assertThat(Color.green(mid)).isIn(45..55)
    assertThat(Color.blue(mid)).isIn(95..105)
    assertThat(target.getPixel(2, 0)).isEqualTo(Color.rgb(200, 0, 0))
  }

  @Test
  fun drawLandmarksConnectorsAndBoundingBox_drawsExpectedPixels() {
    val target = Bitmap.createBitmap(20, 20, Bitmap.Config.ARGB_8888)
    target.eraseColor(Color.BLACK)
    val canvas = Canvas(target)

    val landmarks =
      listOf(
        NormalizedLandmark.create(0.25f, 0.5f, 0f, Optional.of(1f), Optional.of(1f)),
        NormalizedLandmark.create(0.75f, 0.5f, 0f, Optional.of(1f), Optional.of(1f)),
      )
    DrawingUtils().use { utils ->
      utils.drawConnectors(
        canvas = canvas,
        landmarks = landmarks,
        connections = listOf(Connection.create(0, 1)),
        spec = DrawingSpec(color = Color.RED, lineWidth = 2f),
      )
      utils.drawLandmarks(
        canvas = canvas,
        landmarks = landmarks,
        spec = DrawingSpec(color = Color.GREEN, radius = 1.5f),
      )
      utils.drawBoundingBox(
        canvas = canvas,
        boundingBox = RectF(1f, 1f, 18f, 18f),
        spec = DrawingSpec(color = Color.BLUE, lineWidth = 2f),
      )
    }

    // Midpoint on connector line is red; landmark center (5, 10) is green with symmetric edges
    // around x = 5 (radius 1.5 covers pixels 3..6 and excludes pixel 2, catching +/-1 px shifts);
    // border is blue.
    assertThat(Color.red(target.getPixel(10, 10))).isGreaterThan(200)
    assertThat(Color.green(target.getPixel(5, 10))).isGreaterThan(200)
    assertThat(Color.green(target.getPixel(2, 10))).isEqualTo(0)
    assertThat(Color.green(target.getPixel(3, 10))).isGreaterThan(50)
    assertThat(Color.green(target.getPixel(6, 10))).isGreaterThan(50)
    assertThat(Color.blue(target.getPixel(1, 10))).isGreaterThan(200)
  }

  @Test
  fun drawConnectors_skipsOutOfBoundsConnectionIndices() {
    val target = Bitmap.createBitmap(20, 20, Bitmap.Config.ARGB_8888)
    target.eraseColor(Color.BLACK)
    val canvas = Canvas(target)
    val landmarks =
      listOf(
        NormalizedLandmark.create(0.25f, 0.5f, 0f, Optional.of(1f), Optional.of(1f)),
        NormalizedLandmark.create(0.75f, 0.5f, 0f, Optional.of(1f), Optional.of(1f)),
      )

    DrawingUtils().use { utils ->
      utils.drawConnectors(
        canvas = canvas,
        landmarks = landmarks,
        connections =
          listOf(Connection.create(-1, 1), Connection.create(0, 5), Connection.create(0, 1)),
        spec = DrawingSpec(color = Color.RED, lineWidth = 2f),
      )
    }

    assertThat(Color.red(target.getPixel(10, 10))).isGreaterThan(200)
  }

  @Test
  fun drawMask_outlineDrawsContourAndLeavesInteriorAndBackgroundUnchanged() {
    val size = 9
    val target = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
    target.eraseColor(Color.BLACK)
    val canvas = Canvas(target)

    // Solid 5x5 foreground square at [2..6, 2..6] in RGBA8 (R=255 foreground).
    val rgba = ByteArray(size * size * 4)
    for (y in 2..6) {
      for (x in 2..6) {
        val offset = (y * size + x) * 4
        rgba[offset] = 255.toByte()
        rgba[offset + 3] = 255.toByte()
      }
    }
    val mask =
      ByteBufferImageBuilder(ByteBuffer.wrap(rgba), size, size, MPImage.IMAGE_FORMAT_RGBA).build()

    DrawingUtils().use { utils ->
      utils.drawMask(canvas = canvas, mask = mask, style = MaskStyle.OUTLINE, color = Color.BLUE)
    }

    // Background corner and deep interior remain black; boundary pixel (2, 4) is blue.
    assertThat(target.getPixel(0, 0)).isEqualTo(Color.BLACK)
    assertThat(target.getPixel(4, 4)).isEqualTo(Color.BLACK)
    assertThat(Color.blue(target.getPixel(2, 4))).isGreaterThan(150)
  }

  @Test
  fun drawOverlayMask_drawsBitmapBackedImageAndIgnoresNaNAlpha() {
    val src = Bitmap.createBitmap(2, 2, Bitmap.Config.ARGB_8888)
    src.eraseColor(Color.RED)
    val mask = BitmapImageBuilder(src).build()

    val target = Bitmap.createBitmap(2, 2, Bitmap.Config.ARGB_8888)
    target.eraseColor(Color.BLACK)
    val canvas = Canvas(target)
    DrawingUtils().use { utils ->
      utils.drawOverlayMask(canvas, mask, alpha = Float.NaN)
      assertThat(target.getPixel(0, 0)).isEqualTo(Color.BLACK)
      utils.drawOverlayMask(canvas, mask, alpha = 1f)
    }
    assertThat(target.getPixel(0, 0)).isEqualTo(Color.RED)
  }

  @Test
  fun drawMask_supportsOverlaySoftOverlayAndNaNAlpha() {
    val size = 7
    val rgba = ByteArray(size * size * 4)
    for (y in 2..4) {
      for (x in 2..4) {
        val offset = (y * size + x) * 4
        rgba[offset] = 255.toByte()
        rgba[offset + 3] = 255.toByte()
      }
    }
    val mask =
      ByteBufferImageBuilder(ByteBuffer.wrap(rgba), size, size, MPImage.IMAGE_FORMAT_RGBA).build()

    val target = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
    target.eraseColor(Color.BLACK)
    val canvas = Canvas(target)
    DrawingUtils().use { utils ->
      utils.drawMask(
        canvas = canvas,
        mask = mask,
        style = MaskStyle.OVERLAY,
        color = Color.RED,
        alpha = Float.NaN,
      )
      assertThat(target.getPixel(3, 3)).isEqualTo(Color.BLACK)

      utils.drawMask(canvas = canvas, mask = mask, style = MaskStyle.OVERLAY, color = Color.RED)
      assertThat(target.getPixel(0, 0)).isEqualTo(Color.BLACK)
      assertThat(target.getPixel(3, 3)).isEqualTo(Color.RED)

      target.eraseColor(Color.BLACK)
      utils.drawMask(
        canvas = canvas,
        mask = mask,
        style = MaskStyle.SOFT_OVERLAY,
        color = Color.GREEN,
      )
      assertThat(target.getPixel(0, 0)).isEqualTo(Color.BLACK)
      assertThat(target.getPixel(3, 3)).isEqualTo(Color.GREEN)
      assertThat(Color.green(target.getPixel(1, 3))).isGreaterThan(0)
      assertThat(Color.green(target.getPixel(1, 3))).isLessThan(255)
    }
  }

  @Test
  fun drawingUtils_reusableAcrossFramesAndSafeOnHardwareAcceleratedCanvas() {
    val frame1 =
      Bitmap.createBitmap(2, 2, Bitmap.Config.ARGB_8888).apply { eraseColor(Color.BLACK) }
    val frame2 =
      Bitmap.createBitmap(2, 2, Bitmap.Config.ARGB_8888).apply { eraseColor(Color.BLACK) }
    val maskA =
      ByteBufferImageBuilder(
          ByteBuffer.wrap(byteArrayOf(255.toByte(), 0, 0, 0)),
          2,
          2,
          MPImage.IMAGE_FORMAT_ALPHA,
        )
        .build()
    val maskB =
      ByteBufferImageBuilder(
          ByteBuffer.wrap(byteArrayOf(0, 0, 0, 255.toByte())),
          2,
          2,
          MPImage.IMAGE_FORMAT_ALPHA,
        )
        .build()

    val recordedBitmaps = mutableListOf<Bitmap>()
    val hardwareCanvas =
      object : Canvas(Bitmap.createBitmap(2, 2, Bitmap.Config.ARGB_8888)) {
        override fun isHardwareAccelerated(): Boolean = true

        override fun drawBitmap(bitmap: Bitmap, src: Rect?, dst: RectF, paint: Paint?) {
          recordedBitmaps.add(bitmap)
        }
      }

    DrawingUtils().use { utils ->
      // Software reuse across distinct per-frame canvases.
      utils.drawMask(Canvas(frame1), maskA, MaskStyle.OVERLAY, Color.RED)
      utils.drawMask(Canvas(frame2), maskB, MaskStyle.OVERLAY, Color.BLUE)
      assertThat(frame1.getPixel(0, 0)).isEqualTo(Color.RED)
      assertThat(frame1.getPixel(1, 1)).isEqualTo(Color.BLACK)
      assertThat(frame2.getPixel(0, 0)).isEqualTo(Color.BLACK)
      assertThat(frame2.getPixel(1, 1)).isEqualTo(Color.BLUE)

      // Hardware-accelerated canvas allocates distinct, non-recycled bitmaps per draw.
      utils.drawMask(hardwareCanvas, maskA, MaskStyle.OVERLAY, Color.RED)
      utils.drawMask(hardwareCanvas, maskB, MaskStyle.OVERLAY, Color.BLUE)
      val rgbaMask =
        ByteBufferImageBuilder(
            ByteBuffer.wrap(
              byteArrayOf(0, 255.toByte(), 0, 255.toByte(), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
            ),
            2,
            2,
            MPImage.IMAGE_FORMAT_RGBA,
          )
          .build()
      utils.drawOverlayMask(hardwareCanvas, rgbaMask)
    }

    assertThat(recordedBitmaps).hasSize(3)
    assertThat(recordedBitmaps[0]).isNotSameInstanceAs(recordedBitmaps[1])
    assertThat(recordedBitmaps[1]).isNotSameInstanceAs(recordedBitmaps[2])
    assertThat(recordedBitmaps.none { it.isRecycled }).isTrue()
    assertThat(recordedBitmaps[0].getPixel(0, 0)).isEqualTo(Color.RED)
    assertThat(recordedBitmaps[0].getPixel(1, 1)).isEqualTo(Color.TRANSPARENT)
    assertThat(recordedBitmaps[1].getPixel(1, 1)).isEqualTo(Color.BLUE)
    assertThat(recordedBitmaps[2].getPixel(0, 0)).isEqualTo(Color.GREEN)
  }

  @Test
  fun drawMaskAndCategoryMask_supportRgbStrideTargetRectOutOfRangeKeysAndReuseAfterClose() {
    val target =
      Bitmap.createBitmap(4, 4, Bitmap.Config.ARGB_8888).apply { eraseColor(Color.BLACK) }
    val canvas = Canvas(target)
    // 2x1 RGB mask: pixel 0 has R=255 (category 1), pixel 1 has R=2 (unmapped).
    val rgbMask =
      ByteBufferImageBuilder(
          ByteBuffer.wrap(byteArrayOf(255.toByte(), 0, 0, 2, 0, 0)),
          2,
          1,
          MPImage.IMAGE_FORMAT_RGB,
        )
        .build()

    val utils = DrawingUtils()
    utils.drawMask(
      canvas = canvas,
      mask = rgbMask,
      style = MaskStyle.OVERLAY,
      color = Color.RED,
      targetRect = RectF(0f, 0f, 2f, 2f),
      alpha = 0.5f,
    )
    assertThat(Color.red(target.getPixel(0, 0))).isIn(115..140)
    assertThat(target.getPixel(3, 3)).isEqualTo(Color.BLACK)

    // Close recycles scratchBitmap; subsequent reuse allocates a fresh bitmap safely.
    utils.close()
    target.eraseColor(Color.BLACK)
    val catMask =
      ByteBufferImageBuilder(ByteBuffer.wrap(byteArrayOf(1, 2)), 2, 1, MPImage.IMAGE_FORMAT_ALPHA)
        .build()
    utils.drawCategoryMask(
      canvas = canvas,
      mask = catMask,
      categoryColors = mapOf(-1 to Color.WHITE, 1 to Color.GREEN, 256 to Color.YELLOW),
      backgroundColor = Color.BLUE,
      targetRect = RectF(2f, 2f, 4f, 4f),
    )
    utils.close()

    assertThat(target.getPixel(0, 0)).isEqualTo(Color.BLACK)
    assertThat(target.getPixel(2, 2)).isEqualTo(Color.GREEN)
    assertThat(target.getPixel(3, 2)).isEqualTo(Color.BLUE)
  }

  @Test
  fun drawLandmarksConnectorsAndBoundingBox_filterVisibilityPresenceAndDrawFill() {
    val target =
      Bitmap.createBitmap(20, 20, Bitmap.Config.ARGB_8888).apply { eraseColor(Color.BLACK) }
    val canvas = Canvas(target)
    val landmarks =
      listOf(
        NormalizedLandmark.create(0.25f, 0.5f, 0f, Optional.of(0.9f), Optional.of(0.9f)),
        NormalizedLandmark.create(0.75f, 0.5f, 0f, Optional.of(0.2f), Optional.of(0.9f)),
        NormalizedLandmark.create(0.5f, 0.25f, 0f, Optional.of(0.9f), Optional.of(0.2f)),
      )

    DrawingUtils().use { utils ->
      // Only landmark 0 passes both minVisibility=0.5 and minPresence=0.5; connectors skipped.
      utils.drawConnectors(
        canvas = canvas,
        landmarks = landmarks,
        connections = listOf(Connection.create(0, 1), Connection.create(0, 2)),
        spec = DrawingSpec(color = Color.RED, lineWidth = 2f),
        minVisibility = 0.5f,
        minPresence = 0.5f,
      )
      assertThat(target.getPixel(10, 10)).isEqualTo(Color.BLACK)

      // Fill + stroke circle on landmark 0 only.
      utils.drawLandmarks(
        canvas = canvas,
        landmarks = landmarks,
        spec = DrawingSpec(color = Color.RED, lineWidth = 2f, radius = 3f, fillColor = Color.GREEN),
        minVisibility = 0.5f,
        minPresence = 0.5f,
      )
      assertThat(Color.green(target.getPixel(5, 10))).isGreaterThan(200)
      assertThat(Color.red(target.getPixel(8, 10))).isGreaterThan(100)
      assertThat(target.getPixel(15, 10)).isEqualTo(Color.BLACK)
      assertThat(target.getPixel(10, 5)).isEqualTo(Color.BLACK)

      // Fill-only bounding box (lineWidth = 0f).
      utils.drawBoundingBox(
        canvas = canvas,
        boundingBox = RectF(12f, 12f, 18f, 18f),
        spec = DrawingSpec(color = Color.RED, lineWidth = 0f, fillColor = Color.BLUE),
      )
      assertThat(target.getPixel(15, 15)).isEqualTo(Color.BLUE)
    }
  }

  @Test
  fun drawConfidenceMask_halfConfidence_avoidsDoublePremultiplicationAndHandlesNaN() {
    val target = Bitmap.createBitmap(2, 1, Bitmap.Config.ARGB_8888)
    target.eraseColor(Color.BLACK)

    val buffer = ByteBuffer.allocateDirect(2 * 4).order(ByteOrder.nativeOrder())
    buffer.asFloatBuffer().put(floatArrayOf(0.5f, Float.NaN))
    val mask = ByteBufferImageBuilder(buffer, 2, 1, MPImage.IMAGE_FORMAT_VEC32F1).build()

    DrawingUtils().use { utils ->
      utils.drawConfidenceMask(
        canvas = Canvas(target),
        mask = mask,
        overlayColor = Color.GREEN,
        backgroundColor = Color.TRANSPARENT,
      )
    }

    // Without premultiplied interpolation, c = 0.5 darkens to c^2 (~64 instead of ~128).
    assertThat(Color.green(target.getPixel(0, 0))).isIn(115..140)
    assertThat(target.getPixel(1, 0)).isEqualTo(Color.BLACK)
  }

  @Test
  fun drawConnectors_nonPositiveLineWidthDrawsNothingAndDiagonalDrawsMidpoint() {
    val target = Bitmap.createBitmap(20, 20, Bitmap.Config.ARGB_8888)
    target.eraseColor(Color.BLACK)
    val canvas = Canvas(target)
    val landmarks =
      listOf(
        NormalizedLandmark.create(0.25f, 0.25f, 0f, Optional.of(1f), Optional.of(1f)),
        NormalizedLandmark.create(0.75f, 0.75f, 0f, Optional.of(1f), Optional.of(1f)),
      )
    val connections = listOf(Connection.create(0, 1))

    DrawingUtils().use { utils ->
      for (width in listOf(0f, -2f, Float.NaN)) {
        utils.drawConnectors(
          canvas = canvas,
          landmarks = landmarks,
          connections = connections,
          spec = DrawingSpec(color = Color.RED, lineWidth = width),
        )
      }
      for (y in 0 until target.height) {
        for (x in 0 until target.width) {
          assertThat(target.getPixel(x, y)).isEqualTo(Color.BLACK)
        }
      }

      utils.drawConnectors(
        canvas = canvas,
        landmarks = landmarks,
        connections = connections,
        spec = DrawingSpec(color = Color.RED, lineWidth = 2f),
      )
    }
    assertThat(Color.red(target.getPixel(10, 10))).isGreaterThan(200)
  }

  @Test
  fun maskDrawing_rejectsUnsupportedFormatsAndUndersizedBuffers() {
    val target = Bitmap.createBitmap(2, 2, Bitmap.Config.ARGB_8888)
    val canvas = Canvas(target)
    val floatMask =
      ByteBufferImageBuilder(
          ByteBuffer.allocateDirect(2 * 2 * 4),
          2,
          2,
          MPImage.IMAGE_FORMAT_VEC32F1,
        )
        .build()
    val alphaMask =
      ByteBufferImageBuilder(ByteBuffer.wrap(ByteArray(2 * 2)), 2, 2, MPImage.IMAGE_FORMAT_ALPHA)
        .build()
    val shortAlpha =
      ByteBufferImageBuilder(ByteBuffer.wrap(ByteArray(2)), 2, 2, MPImage.IMAGE_FORMAT_ALPHA)
        .build()
    val shortRgba =
      ByteBufferImageBuilder(ByteBuffer.wrap(ByteArray(4)), 2, 2, MPImage.IMAGE_FORMAT_RGBA).build()
    val shortFloat =
      ByteBufferImageBuilder(ByteBuffer.allocateDirect(4), 2, 2, MPImage.IMAGE_FORMAT_VEC32F1)
        .build()

    DrawingUtils().use { utils ->
      assertFailsWith<IllegalArgumentException> {
        utils.drawMask(canvas, floatMask, MaskStyle.OVERLAY, Color.RED)
      }
      assertFailsWith<IllegalArgumentException> {
        utils.drawMask(canvas, shortAlpha, MaskStyle.OVERLAY, Color.RED)
      }
      assertFailsWith<IllegalArgumentException> {
        utils.drawCategoryMask(canvas, floatMask, mapOf(1 to Color.RED))
      }
      assertFailsWith<IllegalArgumentException> {
        utils.drawConfidenceMask(canvas, alphaMask, Color.GREEN)
      }
      assertFailsWith<IllegalArgumentException> {
        utils.drawConfidenceMask(canvas, shortFloat, Color.GREEN)
      }
      assertFailsWith<IllegalArgumentException> { utils.drawOverlayMask(canvas, shortRgba) }
    }
  }

  @Test
  fun drawLandmarks_nonPositiveOrNaNRadius_drawsNothing() {
    val target = Bitmap.createBitmap(20, 20, Bitmap.Config.ARGB_8888)
    target.eraseColor(Color.BLACK)
    val canvas = Canvas(target)
    val landmarks =
      listOf(NormalizedLandmark.create(0.5f, 0.5f, 0f, Optional.of(1f), Optional.of(1f)))

    DrawingUtils().use { utils ->
      for (radius in listOf(0f, -3f, Float.NaN)) {
        utils.drawLandmarks(
          canvas,
          landmarks,
          spec = DrawingSpec(color = Color.GREEN, radius = radius),
        )
      }
    }
    for (y in 0 until target.height) {
      for (x in 0 until target.width) {
        assertThat(target.getPixel(x, y)).isEqualTo(Color.BLACK)
      }
    }
  }

  @Test
  fun glMaskOverlayRenderer_renderBeforeInit_throwsIllegalStateException() {
    val renderer = GlMaskOverlayRenderer()
    assertFailsWith<IllegalStateException> {
      renderer.render(
        videoTextureId = 1,
        origin = TextureOrigin.BOTTOM_LEFT,
        maskOrigin = TextureOrigin.TOP_LEFT,
      )
    }
  }

  @Test
  fun glMaskOverlayRenderer_validateMaskBuffer_checksBoundsAndOverflow() {
    val exact = ByteBuffer.allocateDirect(2 * 2 * 4).apply { position(8) }
    val validated = GlMaskOverlayRenderer.validateMaskBuffer(exact, width = 2, height = 2)
    assertThat(validated.position()).isEqualTo(0)
    assertThat(validated.remaining()).isEqualTo(16)

    val undersized = ByteBuffer.allocateDirect(2 * 2)
    assertFailsWith<IllegalArgumentException> {
      GlMaskOverlayRenderer.validateMaskBuffer(undersized, width = 2, height = 2)
    }
    assertFailsWith<IllegalArgumentException> {
      GlMaskOverlayRenderer.validateMaskBuffer(exact, width = Int.MAX_VALUE, height = 1)
    }
    assertFailsWith<IllegalArgumentException> {
      GlMaskOverlayRenderer.validateMaskBuffer(exact, width = 65536, height = 65536)
    }
    assertFailsWith<IllegalArgumentException> {
      GlMaskOverlayRenderer.validateMaskBuffer(exact, width = 0, height = 2)
    }
    assertFailsWith<IllegalArgumentException> {
      GlMaskOverlayRenderer.validateMaskBuffer(exact, width = 2, height = -1)
    }
  }

  @Test
  fun glMaskOverlayRenderer_blurHelpers_computeHalfResolutionAndSafeStepScale() {
    assertThat(GlMaskOverlayRenderer.blurDimensions(1080, 1920))
      .isEqualTo(GlMaskOverlayRenderer.BlurSize(540, 960))
    assertThat(GlMaskOverlayRenderer.blurDimensions(35, 37))
      .isEqualTo(GlMaskOverlayRenderer.BlurSize(18, 19))
    assertThat(GlMaskOverlayRenderer.blurDimensions(1, 1))
      .isEqualTo(GlMaskOverlayRenderer.BlurSize(1, 1))
    assertThat(GlMaskOverlayRenderer.blurDimensions(Int.MAX_VALUE, 2))
      .isEqualTo(GlMaskOverlayRenderer.BlurSize(1073741824, 1))

    assertThat(GlMaskOverlayRenderer.blurStepScale(4.0f)).isWithin(1e-6f).of(1.0f)
    assertThat(GlMaskOverlayRenderer.blurStepScale(GlMaskOverlayRenderer.DEFAULT_BLUR_RADIUS_PX))
      .isWithin(1e-6f)
      .of(0.875f)
    assertThat(GlMaskOverlayRenderer.blurStepScale(0f)).isWithin(1e-6f).of(0.125f)
    assertThat(GlMaskOverlayRenderer.blurStepScale(Float.NaN)).isWithin(1e-6f).of(0.125f)
    assertThat(GlMaskOverlayRenderer.blurStepScale(Float.POSITIVE_INFINITY))
      .isWithin(1e-6f)
      .of(0.125f)
  }

  @Test
  fun glMaskOverlayRenderer_renderTextureOverload_requiresInit() {
    val renderer = GlMaskOverlayRenderer()
    assertFailsWith<IllegalStateException> {
      renderer.render(videoTextureId = 1, maskTextureId = 2, maskWidth = 16, maskHeight = 16)
    }
    assertFailsWith<IllegalStateException> {
      renderer.render(videoTextureId = 1, maskTextureId = 0, maskWidth = 0, maskHeight = 0)
    }
  }
}
