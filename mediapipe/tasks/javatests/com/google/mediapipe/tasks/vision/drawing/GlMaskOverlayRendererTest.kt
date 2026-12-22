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

import android.graphics.Color
import android.graphics.RectF
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLSurface
import android.opengl.GLES20
import androidx.test.ext.junit.runners.AndroidJUnit4
import com.google.common.truth.Truth.assertThat
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.After
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith

/** Headless EGL/GLES 2.0 regression tests for [GlMaskOverlayRenderer] shaders and FBO passes. */
@RunWith(AndroidJUnit4::class)
class GlMaskOverlayRendererTest {

  private var display: EGLDisplay = EGL14.EGL_NO_DISPLAY
  private var eglContext: EGLContext = EGL14.EGL_NO_CONTEXT
  private var surface: EGLSurface = EGL14.EGL_NO_SURFACE
  private var videoTexId: Int = 0
  private var maskTexId: Int = 0

  @Before
  fun setUp() {
    display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
    assertThat(display).isNotEqualTo(EGL14.EGL_NO_DISPLAY)
    val version = IntArray(2)
    assertThat(EGL14.eglInitialize(display, version, 0, version, 1)).isTrue()

    val configAttribs =
      intArrayOf(
        EGL14.EGL_RENDERABLE_TYPE,
        EGL14.EGL_OPENGL_ES2_BIT,
        EGL14.EGL_SURFACE_TYPE,
        EGL14.EGL_PBUFFER_BIT,
        EGL14.EGL_RED_SIZE,
        8,
        EGL14.EGL_GREEN_SIZE,
        8,
        EGL14.EGL_BLUE_SIZE,
        8,
        EGL14.EGL_ALPHA_SIZE,
        8,
        EGL14.EGL_NONE,
      )
    val configs = arrayOfNulls<EGLConfig>(1)
    val numConfigs = IntArray(1)
    assertThat(EGL14.eglChooseConfig(display, configAttribs, 0, configs, 0, 1, numConfigs, 0))
      .isTrue()
    assertThat(numConfigs[0]).isGreaterThan(0)

    val contextAttribs = intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE)
    eglContext =
      EGL14.eglCreateContext(display, configs[0], EGL14.EGL_NO_CONTEXT, contextAttribs, 0)
    assertThat(eglContext).isNotEqualTo(EGL14.EGL_NO_CONTEXT)

    val surfaceAttribs = intArrayOf(EGL14.EGL_WIDTH, SIZE, EGL14.EGL_HEIGHT, SIZE, EGL14.EGL_NONE)
    surface = EGL14.eglCreatePbufferSurface(display, configs[0], surfaceAttribs, 0)
    assertThat(surface).isNotEqualTo(EGL14.EGL_NO_SURFACE)
    assertThat(EGL14.eglMakeCurrent(display, surface, surface, eglContext)).isTrue()

    GLES20.glViewport(0, 0, SIZE, SIZE)
    videoTexId = createRgbaTexture(SIZE, SIZE, ByteBuffer.allocateDirect(SIZE * SIZE * 4))
    maskTexId = createRgbaTexture(SIZE, SIZE, createSquareMaskBuffer(SIZE))
  }

  @After
  fun tearDown() {
    if (videoTexId != 0) {
      GLES20.glDeleteTextures(1, intArrayOf(videoTexId), 0)
      videoTexId = 0
    }
    if (maskTexId != 0) {
      GLES20.glDeleteTextures(1, intArrayOf(maskTexId), 0)
      maskTexId = 0
    }
    if (display != EGL14.EGL_NO_DISPLAY) {
      EGL14.eglMakeCurrent(
        display,
        EGL14.EGL_NO_SURFACE,
        EGL14.EGL_NO_SURFACE,
        EGL14.EGL_NO_CONTEXT,
      )
      if (surface != EGL14.EGL_NO_SURFACE) {
        EGL14.eglDestroySurface(display, surface)
        surface = EGL14.EGL_NO_SURFACE
      }
      if (eglContext != EGL14.EGL_NO_CONTEXT) {
        EGL14.eglDestroyContext(display, eglContext)
        eglContext = EGL14.EGL_NO_CONTEXT
      }
      EGL14.eglTerminate(display)
      display = EGL14.EGL_NO_DISPLAY
    }
  }

  @Test
  fun render_overlaySoftOverlayAndOutline_producesExpectedPixelsWithTextureId() {
    GlMaskOverlayRenderer().use { renderer ->
      renderer.init()
      assertThat(GLES20.glGetError()).isEqualTo(GLES20.GL_NO_ERROR)

      // OVERLAY: corner black, interior blue.
      renderer.render(
        videoTextureId = videoTexId,
        maskTextureId = maskTexId,
        maskWidth = SIZE,
        maskHeight = SIZE,
        style = MaskStyle.OVERLAY,
        maskColor = Color.BLUE,
      )
      assertThat(GLES20.glGetError()).isEqualTo(GLES20.GL_NO_ERROR)
      val overlayPixels = readPixels(SIZE, SIZE)
      assertThat(blueAt(overlayPixels, 0, 0)).isLessThan(10)
      assertThat(blueAt(overlayPixels, 17, 17)).isGreaterThan(240)

      // SOFT_OVERLAY: corner black, interior blue, outer halo feathered.
      renderer.render(
        videoTextureId = videoTexId,
        maskTextureId = maskTexId,
        maskWidth = SIZE,
        maskHeight = SIZE,
        style = MaskStyle.SOFT_OVERLAY,
        maskColor = Color.BLUE,
      )
      assertThat(GLES20.glGetError()).isEqualTo(GLES20.GL_NO_ERROR)
      val softPixels = readPixels(SIZE, SIZE)
      assertThat(blueAt(softPixels, 0, 0)).isLessThan(10)
      assertThat(blueAt(softPixels, 17, 17)).isGreaterThan(240)
      val haloBlue = blueAt(softPixels, 6, 17)
      assertThat(haloBlue).isGreaterThan(0)
      assertThat(haloBlue).isLessThan(240)

      // OUTLINE: corner black, deep interior black, square boundary blue.
      renderer.render(
        videoTextureId = videoTexId,
        maskTextureId = maskTexId,
        maskWidth = SIZE,
        maskHeight = SIZE,
        style = MaskStyle.OUTLINE,
        maskColor = Color.BLUE,
      )
      assertThat(GLES20.glGetError()).isEqualTo(GLES20.GL_NO_ERROR)
      val outlinePixels = readPixels(SIZE, SIZE)
      assertThat(blueAt(outlinePixels, 0, 0)).isLessThan(10)
      assertThat(blueAt(outlinePixels, 17, 17)).isLessThan(10)
      assertThat(blueAt(outlinePixels, 8, 17)).isGreaterThan(120)
    }
    assertThat(GLES20.glGetError()).isEqualTo(GLES20.GL_NO_ERROR)
  }

  @Test
  fun render_preservesSharedContextArrayBufferAndUnpackAlignmentWithOddMaskWidth() {
    val vbos = IntArray(1)
    GLES20.glGenBuffers(1, vbos, 0)
    val callerVbo = vbos[0]
    assertThat(callerVbo).isGreaterThan(0)
    GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, callerVbo)
    GLES20.glBufferData(
      GLES20.GL_ARRAY_BUFFER,
      16,
      ByteBuffer.allocateDirect(16),
      GLES20.GL_STATIC_DRAW,
    )
    GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 8)

    try {
      val oddMask = createSquareMaskBuffer(SIZE)
      GlMaskOverlayRenderer().use { renderer ->
        renderer.init()
        renderer.render(
          videoTextureId = videoTexId,
          maskRgba = oddMask,
          maskWidth = SIZE,
          maskHeight = SIZE,
          style = MaskStyle.OUTLINE,
          maskColor = Color.GREEN,
        )
        assertThat(GLES20.glGetError()).isEqualTo(GLES20.GL_NO_ERROR)

        val boundVbo = IntArray(1)
        GLES20.glGetIntegerv(GLES20.GL_ARRAY_BUFFER_BINDING, boundVbo, 0)
        assertThat(boundVbo[0]).isEqualTo(callerVbo)

        val alignment = IntArray(1)
        GLES20.glGetIntegerv(GLES20.GL_UNPACK_ALIGNMENT, alignment, 0)
        assertThat(alignment[0]).isEqualTo(8)

        val pixels = readPixels(SIZE, SIZE)
        assertThat(greenAt(pixels, 0, 0)).isLessThan(10)
        assertThat(greenAt(pixels, 17, 17)).isLessThan(10)
        assertThat(greenAt(pixels, 8, 17)).isGreaterThan(120)
      }
    } finally {
      GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 4)
      GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
      GLES20.glDeleteBuffers(1, vbos, 0)
    }
  }

  @Test
  fun render_videoOnlyUvRectCropsSourceAndRestoresCullFace() {
    val splitVideoTex = createSplitRedGreenVideoTexture()
    GLES20.glEnable(GLES20.GL_CULL_FACE)
    GLES20.glCullFace(GLES20.GL_FRONT_AND_BACK)
    try {
      GlMaskOverlayRenderer().use { renderer ->
        renderer.init()
        renderer.render(
          videoTextureId = splitVideoTex,
          uvRect = RectF(0.5f, 0f, 1f, 1f),
          maskTextureId = 0,
          maskWidth = 0,
          maskHeight = 0,
        )
        assertThat(GLES20.glGetError()).isEqualTo(GLES20.GL_NO_ERROR)
        assertThat(GLES20.glIsEnabled(GLES20.GL_CULL_FACE)).isTrue()
        val croppedPixels = readPixels(SIZE, SIZE)
        assertThat(redAt(croppedPixels, 5, 5)).isLessThan(10)
        assertThat(greenAt(croppedPixels, 5, 5)).isGreaterThan(240)
      }
    } finally {
      GLES20.glCullFace(GLES20.GL_BACK)
      GLES20.glDisable(GLES20.GL_CULL_FACE)
      GLES20.glDeleteTextures(1, intArrayOf(splitVideoTex), 0)
    }
  }

  @Test
  fun render_originFlipWithPartialOpacityBlendsTopHalfMask() {
    val splitVideoTex = createSplitRedGreenVideoTexture()
    val topHalfMaskTex = createTopHalfMaskTexture()
    try {
      GlMaskOverlayRenderer().use { renderer ->
        renderer.init()
        // BOTTOM_LEFT video + TOP_LEFT mask matches Android Gallery convention: top half of screen
        // (glReadPixels high y) receives the blue mask; bottom half stays red.
        renderer.render(
          videoTextureId = splitVideoTex,
          maskTextureId = topHalfMaskTex,
          maskWidth = SIZE,
          maskHeight = SIZE,
          style = MaskStyle.OVERLAY,
          maskColor = Color.BLUE,
          opacity = 0.5f,
          origin = TextureOrigin.BOTTOM_LEFT,
          maskOrigin = TextureOrigin.TOP_LEFT,
        )
        assertThat(GLES20.glGetError()).isEqualTo(GLES20.GL_NO_ERROR)
        val flippedPixels = readPixels(SIZE, SIZE)
        // Bottom-left in glReadPixels (y = 2, x = 2) -> unmasked red video.
        assertThat(redAt(flippedPixels, 2, 2)).isGreaterThan(240)
        assertThat(blueAt(flippedPixels, 2, 2)).isLessThan(10)
        // Top-left in glReadPixels (y = SIZE - 3, x = 2) -> 50% blue blended over red video.
        assertThat(redAt(flippedPixels, 2, SIZE - 3)).isIn(115..140)
        assertThat(blueAt(flippedPixels, 2, SIZE - 3)).isIn(115..140)

        // Asymmetric top-half uvRect with BOTTOM_LEFT video crops the masked top half everywhere.
        renderer.render(
          videoTextureId = splitVideoTex,
          uvRect = RectF(0f, 0f, 1f, 0.5f),
          maskTextureId = topHalfMaskTex,
          maskWidth = SIZE,
          maskHeight = SIZE,
          style = MaskStyle.OVERLAY,
          maskColor = Color.BLUE,
          opacity = 0.5f,
          origin = TextureOrigin.BOTTOM_LEFT,
          maskOrigin = TextureOrigin.TOP_LEFT,
        )
        assertThat(GLES20.glGetError()).isEqualTo(GLES20.GL_NO_ERROR)
        val croppedTopPixels = readPixels(SIZE, SIZE)
        assertThat(redAt(croppedTopPixels, 2, 2)).isIn(115..140)
        assertThat(blueAt(croppedTopPixels, 2, 2)).isIn(115..140)
        assertThat(redAt(croppedTopPixels, 2, SIZE - 3)).isIn(115..140)
        assertThat(blueAt(croppedTopPixels, 2, SIZE - 3)).isIn(115..140)
      }
    } finally {
      GLES20.glDeleteTextures(2, intArrayOf(splitVideoTex, topHalfMaskTex), 0)
    }
  }

  @Test
  fun render_zeroOpacityLeavesVideoUntouched() {
    val splitVideoTex = createSplitRedGreenVideoTexture()
    val topHalfMaskTex = createTopHalfMaskTexture()
    try {
      GlMaskOverlayRenderer().use { renderer ->
        renderer.init()
        renderer.render(
          videoTextureId = splitVideoTex,
          maskTextureId = topHalfMaskTex,
          maskWidth = SIZE,
          maskHeight = SIZE,
          style = MaskStyle.OVERLAY,
          maskColor = Color.BLUE,
          opacity = 0f,
          origin = TextureOrigin.BOTTOM_LEFT,
          maskOrigin = TextureOrigin.TOP_LEFT,
        )
        assertThat(GLES20.glGetError()).isEqualTo(GLES20.GL_NO_ERROR)
        val zeroOpacityPixels = readPixels(SIZE, SIZE)
        assertThat(redAt(zeroOpacityPixels, 2, SIZE - 3)).isGreaterThan(240)
        assertThat(blueAt(zeroOpacityPixels, 2, SIZE - 3)).isLessThan(10)
      }
    } finally {
      GLES20.glDeleteTextures(2, intArrayOf(splitVideoTex, topHalfMaskTex), 0)
    }
  }

  @Test
  fun render_maskResizeReallocatesMaskTextureAndBlurTargets() {
    // Enable aggressive front-and-back culling to verify blur and composite restore GL_CULL_FACE.
    GLES20.glEnable(GLES20.GL_CULL_FACE)
    GLES20.glCullFace(GLES20.GL_FRONT_AND_BACK)
    try {
      GlMaskOverlayRenderer().use { renderer ->
        renderer.init()
        // Same-size glTexSubImage2D upload followed by a mask resize (35x35 -> 48x48) exercises
        // texture reallocation and blur FBO resizing.
        val sameSizeMask = createSquareMaskBuffer(SIZE)
        renderer.render(
          videoTextureId = videoTexId,
          maskRgba = sameSizeMask,
          maskWidth = SIZE,
          maskHeight = SIZE,
          style = MaskStyle.OUTLINE,
          maskColor = Color.BLUE,
        )
        renderer.render(
          videoTextureId = videoTexId,
          maskRgba = sameSizeMask,
          maskWidth = SIZE,
          maskHeight = SIZE,
          style = MaskStyle.OUTLINE,
          maskColor = Color.BLUE,
        )
        val resizedSize = 48
        val resizedMask =
          ByteBuffer.allocateDirect(resizedSize * resizedSize * 4).order(ByteOrder.nativeOrder())
        for (y in 0 until resizedSize) {
          for (x in 0 until resizedSize) {
            val fg = if (x in 11..36 && y in 11..36) 255.toByte() else 0.toByte()
            resizedMask.put(fg).put(0).put(0).put(255.toByte())
          }
        }
        resizedMask.rewind()
        renderer.render(
          videoTextureId = videoTexId,
          maskRgba = resizedMask,
          maskWidth = resizedSize,
          maskHeight = resizedSize,
          style = MaskStyle.OUTLINE,
          maskColor = Color.GREEN,
        )
        assertThat(GLES20.glGetError()).isEqualTo(GLES20.GL_NO_ERROR)
        assertThat(GLES20.glIsEnabled(GLES20.GL_CULL_FACE)).isTrue()
        val resizedPixels = readPixels(SIZE, SIZE)
        assertThat(greenAt(resizedPixels, 0, 0)).isLessThan(10)
        assertThat(greenAt(resizedPixels, 17, 17)).isLessThan(10)
        // Resized mask boundary x=11/48 (~8 in 35px viewport) has green outline.
        assertThat(greenAt(resizedPixels, 8, 17)).isGreaterThan(100)
      }
    } finally {
      GLES20.glCullFace(GLES20.GL_BACK)
      GLES20.glDisable(GLES20.GL_CULL_FACE)
    }
  }

  private fun createSplitRedGreenVideoTexture(): Int {
    val splitVideo = ByteBuffer.allocateDirect(SIZE * SIZE * 4).order(ByteOrder.nativeOrder())
    for (y in 0 until SIZE) {
      for (x in 0 until SIZE) {
        if (x < SIZE / 2) {
          splitVideo.put(255.toByte()).put(0).put(0).put(255.toByte())
        } else {
          splitVideo.put(0).put(255.toByte()).put(0).put(255.toByte())
        }
      }
    }
    splitVideo.rewind()
    return createRgbaTexture(SIZE, SIZE, splitVideo)
  }

  private fun createTopHalfMaskTexture(): Int {
    val topHalfMask = ByteBuffer.allocateDirect(SIZE * SIZE * 4).order(ByteOrder.nativeOrder())
    for (y in 0 until SIZE) {
      for (x in 0 until SIZE) {
        val fg = if (y < SIZE / 2) 255.toByte() else 0.toByte()
        topHalfMask.put(fg).put(0).put(0).put(255.toByte())
      }
    }
    topHalfMask.rewind()
    return createRgbaTexture(SIZE, SIZE, topHalfMask)
  }

  private fun createRgbaTexture(width: Int, height: Int, pixels: ByteBuffer): Int {
    val ids = IntArray(1)
    GLES20.glGenTextures(1, ids, 0)
    val texId = ids[0]
    assertThat(texId).isGreaterThan(0)
    GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texId)
    GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
    GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
    GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
    GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
    pixels.rewind()
    GLES20.glTexImage2D(
      GLES20.GL_TEXTURE_2D,
      0,
      GLES20.GL_RGBA,
      width,
      height,
      0,
      GLES20.GL_RGBA,
      GLES20.GL_UNSIGNED_BYTE,
      pixels,
    )
    GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0)
    return texId
  }

  private fun createSquareMaskBuffer(size: Int): ByteBuffer {
    val buf = ByteBuffer.allocateDirect(size * size * 4).order(ByteOrder.nativeOrder())
    for (y in 0 until size) {
      for (x in 0 until size) {
        val fg = if (x in 8..26 && y in 8..26) 255.toByte() else 0.toByte()
        buf.put(fg)
        buf.put(0)
        buf.put(0)
        buf.put(255.toByte())
      }
    }
    buf.rewind()
    return buf
  }

  private fun readPixels(width: Int, height: Int): ByteBuffer {
    val buf = ByteBuffer.allocateDirect(width * height * 4).order(ByteOrder.nativeOrder())
    GLES20.glReadPixels(0, 0, width, height, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, buf)
    buf.rewind()
    return buf
  }

  private fun redAt(pixels: ByteBuffer, x: Int, y: Int): Int =
    pixels.get((y * SIZE + x) * 4).toInt() and 0xFF

  private fun greenAt(pixels: ByteBuffer, x: Int, y: Int): Int =
    pixels.get((y * SIZE + x) * 4 + 1).toInt() and 0xFF

  private fun blueAt(pixels: ByteBuffer, x: Int, y: Int): Int =
    pixels.get((y * SIZE + x) * 4 + 2).toInt() and 0xFF

  companion object {
    // Odd dimension exercises GL_UNPACK_ALIGNMENT handling as well as 0.5x blur target rounding.
    private const val SIZE = 35
  }
}
