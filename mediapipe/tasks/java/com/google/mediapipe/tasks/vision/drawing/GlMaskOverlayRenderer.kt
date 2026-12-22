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
import android.opengl.GLES20
import androidx.annotation.ColorInt
import androidx.annotation.VisibleForTesting
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * Vertical texture-coordinate origin for video and mask textures passed to [GlMaskOverlayRenderer].
 */
enum class TextureOrigin {
  /** Row 0 in memory is the top of the image (e.g. `MediaPipe` `TOP_LEFT` / Android `Bitmap`). */
  TOP_LEFT,

  /** Row 0 in memory is the bottom of the image (standard OpenGL framebuffer convention). */
  BOTTOM_LEFT,
}

/**
 * Lightweight, zero-native-dependency OpenGL ES 2.0 compositor for rendering a video frame texture
 * together with a MediaPipe Vision Tasks segmentation or tracking mask (`MaskTracker`,
 * `ImageSegmenter`, `InteractiveSegmenter`).
 *
 * Supports [MaskStyle.OVERLAY], [MaskStyle.SOFT_OVERLAY], and [MaskStyle.OUTLINE] directly on the
 * GPU without modifying the underlying inference graph. For [MaskStyle.SOFT_OVERLAY] and
 * [MaskStyle.OUTLINE], runs a half-resolution (`0.5x`) two-pass separable 1D Gaussian blur (5
 * bilinear-sampled taps per pass, equivalent to a 9-tap Gaussian in half-res texels; Pass 1 fuses
 * downsampling from the full-resolution source texture with the horizontal pass) into reusable
 * offscreen FBOs before fusing bilinear upsampling, outline extraction, and video compositing into
 * the final pass.
 *
 * All methods must be called on the GL thread with the target EGL context current. Call [init]
 * before [render], and [close] before tearing down the EGL context.
 */
class GlMaskOverlayRenderer : AutoCloseable {

  @VisibleForTesting internal data class BlurSize(val width: Int, val height: Int)

  private var program: Int = 0
  private var positionLoc: Int = -1
  private var texCoordLoc: Int = -1
  private var videoTexLoc: Int = -1
  private var maskTexLoc: Int = -1
  private var maskStyleLoc: Int = -1
  private var maskColorLoc: Int = -1
  private var uvRectLoc: Int = -1
  private var flipMaskYLoc: Int = -1

  private var blurProgram: Int = 0
  private var blurPositionLoc: Int = -1
  private var blurTexCoordLoc: Int = -1
  private var blurTexLoc: Int = -1
  private var blurTexelStepLoc: Int = -1

  private var maskTextureId: Int = 0
  private var maskWidth: Int = 0
  private var maskHeight: Int = 0

  private var blurFboA: Int = 0
  private var blurTexA: Int = 0
  private var blurFboB: Int = 0
  private var blurTexB: Int = 0
  private var blurWidth: Int = 0
  private var blurHeight: Int = 0

  private val savedFbo = IntArray(1)
  private val savedViewport = IntArray(4)
  private val savedArrayBuffer = IntArray(1)
  private val savedUnpackAlignment = IntArray(1)

  private val quadPositions: FloatBuffer =
    createFloatBuffer(floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f))
  // Maps NDC (-1, +1) [screen top-left] -> (0, 0) [image top-left] and
  // NDC (-1, -1) [screen bottom-left] -> (0, 1) [image bottom-left].
  private val topLeftOriginTexCoords: FloatBuffer =
    createFloatBuffer(floatArrayOf(0f, 1f, 1f, 1f, 0f, 0f, 1f, 0f))
  private val bottomLeftOriginTexCoords: FloatBuffer =
    createFloatBuffer(floatArrayOf(0f, 0f, 1f, 0f, 0f, 1f, 1f, 1f))

  /** Compiles shaders and allocates the reusable mask texture on the active GL context. */
  fun init() {
    if (program != 0) return
    val compositeProg = createProgram(VERTEX_SHADER, FRAGMENT_SHADER)
    val separableBlurProg =
      try {
        createProgram(BLUR_VERTEX_SHADER, BLUR_FRAGMENT_SHADER)
      } catch (t: Throwable) {
        GLES20.glDeleteProgram(compositeProg)
        throw t
      }
    val maskTex = createLinearClampedTexture()
    if (maskTex == 0) {
      GLES20.glDeleteProgram(separableBlurProg)
      GLES20.glDeleteProgram(compositeProg)
      throw IllegalStateException("Failed to allocate mask texture in GlMaskOverlayRenderer.")
    }
    program = compositeProg
    positionLoc = GLES20.glGetAttribLocation(program, "aPosition")
    texCoordLoc = GLES20.glGetAttribLocation(program, "aTexCoord")
    videoTexLoc = GLES20.glGetUniformLocation(program, "uVideoTex")
    maskTexLoc = GLES20.glGetUniformLocation(program, "uMaskTex")
    maskStyleLoc = GLES20.glGetUniformLocation(program, "uMaskStyle")
    maskColorLoc = GLES20.glGetUniformLocation(program, "uMaskColor")
    uvRectLoc = GLES20.glGetUniformLocation(program, "uUvRect")
    flipMaskYLoc = GLES20.glGetUniformLocation(program, "uFlipMaskY")

    blurProgram = separableBlurProg
    blurPositionLoc = GLES20.glGetAttribLocation(blurProgram, "aPosition")
    blurTexCoordLoc = GLES20.glGetAttribLocation(blurProgram, "aTexCoord")
    blurTexLoc = GLES20.glGetUniformLocation(blurProgram, "uTex")
    blurTexelStepLoc = GLES20.glGetUniformLocation(blurProgram, "uTexelStep")

    maskTextureId = maskTex
  }

  /**
   * Renders [videoTextureId] (`GL_TEXTURE_2D`) into the current GL viewport, optionally compositing
   * an RGBA8 foreground mask buffer ([maskRgba], R channel foreground) with [style] and
   * [maskColor]. [origin] specifies the vertical origin of [videoTextureId], while [maskOrigin]
   * specifies the vertical origin of [maskRgba] (defaults to [TextureOrigin.TOP_LEFT] to match CPU
   * buffers returned by MediaPipe tasks).
   *
   * Saves and restores `GL_ARRAY_BUFFER_BINDING`, `GL_CULL_FACE`, and `GL_UNPACK_ALIGNMENT` (when
   * `> 4`). On shared GLES 3.0 contexts, callers are assumed to leave GLES 3.0 pixel unpack state
   * at its default (`GL_UNPACK_ROW_LENGTH == 0`, no `GL_PIXEL_UNPACK_BUFFER` bound), leave VAO 0
   * bound (`GL_VERTEX_ARRAY_BINDING == 0`), and re-specify vertex attributes after [render].
   */
  @JvmOverloads
  fun render(
    videoTextureId: Int,
    uvRect: RectF = FULL_UV_RECT,
    maskRgba: ByteBuffer? = null,
    maskWidth: Int = 0,
    maskHeight: Int = 0,
    style: MaskStyle = MaskStyle.OUTLINE,
    @ColorInt maskColor: Int = DEFAULT_MASK_COLOR,
    opacity: Float = 1f,
    blurRadiusPx: Float = DEFAULT_BLUR_RADIUS_PX,
    origin: TextureOrigin = TextureOrigin.TOP_LEFT,
    maskOrigin: TextureOrigin = TextureOrigin.TOP_LEFT,
  ) {
    val mask = maskRgba?.takeIf { maskWidth > 0 && maskHeight > 0 }
    val resolvedMaskTextureId =
      if (mask != null) {
        check(program != 0) { "GlMaskOverlayRenderer.init() must be called before render()." }
        uploadMask(mask, maskWidth, maskHeight)
        maskTextureId
      } else {
        0
      }
    render(
      videoTextureId = videoTextureId,
      uvRect = uvRect,
      maskTextureId = resolvedMaskTextureId,
      maskWidth = if (mask != null) maskWidth else 0,
      maskHeight = if (mask != null) maskHeight else 0,
      style = style,
      maskColor = maskColor,
      opacity = opacity,
      blurRadiusPx = blurRadiusPx,
      origin = origin,
      maskOrigin = maskOrigin,
    )
  }

  /**
   * Renders [videoTextureId] (`GL_TEXTURE_2D`) into the current GL viewport, optionally compositing
   * a GPU-resident RGBA8 foreground mask texture ([maskTextureId], R channel foreground,
   * `GL_TEXTURE_2D` with `GL_LINEAR` filtering and `GL_CLAMP_TO_EDGE` wrapping) with [style] and
   * [maskColor], avoiding any CPU-to-GPU upload. Pass `maskTextureId = 0` to draw only the video
   * texture.
   *
   * [uvRect] is specified in normalized top-left image coordinates (`top = 0`, `bottom = 1`);
   * callers on shared GLES 3.0 contexts are assumed to leave VAO 0 bound
   * (`GL_VERTEX_ARRAY_BINDING == 0`) and re-specify vertex attributes after [render].
   */
  @JvmOverloads
  fun render(
    videoTextureId: Int,
    uvRect: RectF = FULL_UV_RECT,
    maskTextureId: Int,
    maskWidth: Int,
    maskHeight: Int,
    style: MaskStyle = MaskStyle.OUTLINE,
    @ColorInt maskColor: Int = DEFAULT_MASK_COLOR,
    opacity: Float = 1f,
    blurRadiusPx: Float = DEFAULT_BLUR_RADIUS_PX,
    origin: TextureOrigin = TextureOrigin.TOP_LEFT,
    maskOrigin: TextureOrigin = TextureOrigin.TOP_LEFT,
  ) {
    check(program != 0) { "GlMaskOverlayRenderer.init() must be called before render()." }

    val hasMask = maskTextureId != 0 && maskWidth > 0 && maskHeight > 0
    var activeMaskTextureId = if (hasMask) maskTextureId else 0
    if (hasMask && (style == MaskStyle.SOFT_OVERLAY || style == MaskStyle.OUTLINE)) {
      activeMaskTextureId = blurMask(maskTextureId, maskWidth, maskHeight, blurRadiusPx)
    }

    val styleMode =
      if (!hasMask) {
        STYLE_NONE
      } else {
        when (style) {
          MaskStyle.OVERLAY -> STYLE_OVERLAY
          MaskStyle.SOFT_OVERLAY -> STYLE_SOFT_OVERLAY
          MaskStyle.OUTLINE -> STYLE_OUTLINE
        }
      }

    GLES20.glGetIntegerv(GLES20.GL_ARRAY_BUFFER_BINDING, savedArrayBuffer, 0)
    val cullFaceEnabled = GLES20.glIsEnabled(GLES20.GL_CULL_FACE)
    try {
      if (cullFaceEnabled) GLES20.glDisable(GLES20.GL_CULL_FACE)
      GLES20.glUseProgram(program)
      GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
      GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, videoTextureId)
      GLES20.glActiveTexture(GLES20.GL_TEXTURE1)
      GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, activeMaskTextureId)

      GLES20.glUniform1i(videoTexLoc, 0)
      GLES20.glUniform1i(maskTexLoc, 1)
      GLES20.glUniform1i(maskStyleLoc, styleMode)
      val effectiveAlpha = (Color.alpha(maskColor) / 255f) * opacity.clampUnit()
      GLES20.glUniform4f(
        maskColorLoc,
        Color.red(maskColor) / 255f,
        Color.green(maskColor) / 255f,
        Color.blue(maskColor) / 255f,
        effectiveAlpha,
      )
      val uvTop = if (origin == TextureOrigin.BOTTOM_LEFT) 1f - uvRect.bottom else uvRect.top
      GLES20.glUniform4f(uvRectLoc, uvRect.left, uvTop, uvRect.width(), uvRect.height())
      GLES20.glUniform1f(flipMaskYLoc, if (maskOrigin != origin) 1f else 0f)

      val texCoords =
        if (origin == TextureOrigin.TOP_LEFT) topLeftOriginTexCoords else bottomLeftOriginTexCoords
      if (savedArrayBuffer[0] != 0) {
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
      }
      GLES20.glEnableVertexAttribArray(positionLoc)
      GLES20.glVertexAttribPointer(positionLoc, 2, GLES20.GL_FLOAT, false, 0, quadPositions)
      GLES20.glEnableVertexAttribArray(texCoordLoc)
      GLES20.glVertexAttribPointer(texCoordLoc, 2, GLES20.GL_FLOAT, false, 0, texCoords)
      GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
    } finally {
      GLES20.glDisableVertexAttribArray(positionLoc)
      GLES20.glDisableVertexAttribArray(texCoordLoc)
      if (savedArrayBuffer[0] != 0) {
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, savedArrayBuffer[0])
      }
      if (cullFaceEnabled) GLES20.glEnable(GLES20.GL_CULL_FACE)
      GLES20.glActiveTexture(GLES20.GL_TEXTURE1)
      GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0)
      GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
      GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0)
    }
  }

  /** Releases GL objects allocated by [init]. Must be called on the GL thread. */
  override fun close() {
    releaseBlurTargets()
    if (maskTextureId != 0) {
      GLES20.glDeleteTextures(1, intArrayOf(maskTextureId), 0)
      maskTextureId = 0
    }
    maskWidth = 0
    maskHeight = 0
    if (blurProgram != 0) {
      GLES20.glDeleteProgram(blurProgram)
      blurProgram = 0
    }
    if (program != 0) {
      GLES20.glDeleteProgram(program)
      program = 0
    }
  }

  /**
   * Runs a half-resolution (`0.5x`) two-pass separable 1D Gaussian blur ([sourceTextureId] ->
   * `blurTexA` -> `blurTexB`), fusing downsampling with Pass 1 and restoring the caller's
   * framebuffer, viewport, array-buffer binding, blend, and scissor state. Falls back to
   * [sourceTextureId] if offscreen FBO allocation fails.
   */
  private fun blurMask(
    sourceTextureId: Int,
    maskWidth: Int,
    maskHeight: Int,
    blurRadiusPx: Float,
  ): Int {
    val blurSize = blurDimensions(maskWidth, maskHeight)
    val targetWidth = blurSize.width
    val targetHeight = blurSize.height
    val stepScale = blurStepScale(blurRadiusPx)

    GLES20.glGetIntegerv(GLES20.GL_FRAMEBUFFER_BINDING, savedFbo, 0)
    GLES20.glGetIntegerv(GLES20.GL_VIEWPORT, savedViewport, 0)
    GLES20.glGetIntegerv(GLES20.GL_ARRAY_BUFFER_BINDING, savedArrayBuffer, 0)
    val blendEnabled = GLES20.glIsEnabled(GLES20.GL_BLEND)
    val scissorEnabled = GLES20.glIsEnabled(GLES20.GL_SCISSOR_TEST)
    val cullFaceEnabled = GLES20.glIsEnabled(GLES20.GL_CULL_FACE)
    try {
      if (!ensureBlurTargets(targetWidth, targetHeight)) {
        return sourceTextureId
      }
      if (blendEnabled) GLES20.glDisable(GLES20.GL_BLEND)
      if (scissorEnabled) GLES20.glDisable(GLES20.GL_SCISSOR_TEST)
      if (cullFaceEnabled) GLES20.glDisable(GLES20.GL_CULL_FACE)
      if (savedArrayBuffer[0] != 0) {
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, 0)
      }

      GLES20.glViewport(0, 0, targetWidth, targetHeight)
      GLES20.glUseProgram(blurProgram)
      GLES20.glUniform1i(blurTexLoc, 0)
      GLES20.glEnableVertexAttribArray(blurPositionLoc)
      GLES20.glVertexAttribPointer(blurPositionLoc, 2, GLES20.GL_FLOAT, false, 0, quadPositions)
      GLES20.glEnableVertexAttribArray(blurTexCoordLoc)
      GLES20.glVertexAttribPointer(
        blurTexCoordLoc,
        2,
        GLES20.GL_FLOAT,
        false,
        0,
        bottomLeftOriginTexCoords,
      )

      // Pass 1: Fused 0.5x downsample + horizontal 1D Gaussian blur from the full-res source.
      GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, blurFboA)
      GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
      GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, sourceTextureId)
      GLES20.glUniform2f(blurTexelStepLoc, stepScale / targetWidth, 0f)
      GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)

      // Pass 2: Vertical 1D Gaussian blur at 0.5x mask resolution.
      GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, blurFboB)
      GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, blurTexA)
      GLES20.glUniform2f(blurTexelStepLoc, 0f, stepScale / targetHeight)
      GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)

      return blurTexB
    } finally {
      GLES20.glDisableVertexAttribArray(blurPositionLoc)
      GLES20.glDisableVertexAttribArray(blurTexCoordLoc)
      if (savedArrayBuffer[0] != 0) {
        GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, savedArrayBuffer[0])
      }
      GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
      GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0)
      GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, savedFbo[0])
      GLES20.glViewport(savedViewport[0], savedViewport[1], savedViewport[2], savedViewport[3])
      if (blendEnabled) GLES20.glEnable(GLES20.GL_BLEND)
      if (scissorEnabled) GLES20.glEnable(GLES20.GL_SCISSOR_TEST)
      if (cullFaceEnabled) GLES20.glEnable(GLES20.GL_CULL_FACE)
    }
  }

  private fun ensureBlurTargets(width: Int, height: Int): Boolean {
    if (blurFboA != 0 && blurFboB != 0 && blurWidth == width && blurHeight == height) {
      return true
    }
    releaseBlurTargets()
    val fbos = IntArray(2)
    GLES20.glGenFramebuffers(2, fbos, 0)
    blurFboA = fbos[0]
    blurFboB = fbos[1]
    blurTexA = createLinearClampedTexture()
    blurTexB = createLinearClampedTexture()
    if (
      blurFboA == 0 ||
        blurFboB == 0 ||
        blurTexA == 0 ||
        blurTexB == 0 ||
        !attachRgbaTextureToFbo(blurFboA, blurTexA, width, height) ||
        !attachRgbaTextureToFbo(blurFboB, blurTexB, width, height)
    ) {
      releaseBlurTargets()
      return false
    }
    blurWidth = width
    blurHeight = height
    return true
  }

  private fun releaseBlurTargets() {
    if (blurFboA != 0 || blurFboB != 0) {
      GLES20.glDeleteFramebuffers(2, intArrayOf(blurFboA, blurFboB), 0)
      blurFboA = 0
      blurFboB = 0
    }
    if (blurTexA != 0 || blurTexB != 0) {
      GLES20.glDeleteTextures(2, intArrayOf(blurTexA, blurTexB), 0)
      blurTexA = 0
      blurTexB = 0
    }
    blurWidth = 0
    blurHeight = 0
  }

  private fun uploadMask(maskRgba: ByteBuffer, width: Int, height: Int) {
    val buf = validateMaskBuffer(maskRgba, width, height)
    GLES20.glActiveTexture(GLES20.GL_TEXTURE1)
    GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, maskTextureId)
    GLES20.glGetIntegerv(GLES20.GL_UNPACK_ALIGNMENT, savedUnpackAlignment, 0)
    val restoreUnpackAlignment = savedUnpackAlignment[0] > 4
    if (restoreUnpackAlignment) {
      GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 4)
    }
    try {
      if (maskWidth != width || maskHeight != height) {
        GLES20.glTexImage2D(
          GLES20.GL_TEXTURE_2D,
          0,
          GLES20.GL_RGBA,
          width,
          height,
          0,
          GLES20.GL_RGBA,
          GLES20.GL_UNSIGNED_BYTE,
          buf,
        )
        maskWidth = width
        maskHeight = height
      } else {
        GLES20.glTexSubImage2D(
          GLES20.GL_TEXTURE_2D,
          0,
          0,
          0,
          width,
          height,
          GLES20.GL_RGBA,
          GLES20.GL_UNSIGNED_BYTE,
          buf,
        )
      }
    } finally {
      if (restoreUnpackAlignment) {
        GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, savedUnpackAlignment[0])
      }
    }
  }

  companion object {
    const val DEFAULT_MASK_COLOR: Int = 0xFF4285F4.toInt()
    /**
     * Default Gaussian blur radius (in full-resolution mask texels) for [MaskStyle.SOFT_OVERLAY]
     * and [MaskStyle.OUTLINE].
     */
    const val DEFAULT_BLUR_RADIUS_PX: Float = 3.5f

    // 5-tap bilinear 1D Gaussian has sigma = 2.0 half-res texels = 4.0 full-res mask texels.
    private const val REFERENCE_BLUR_RADIUS_PX: Float = 4.0f

    private const val STYLE_NONE = 0
    private const val STYLE_OVERLAY = 1
    private const val STYLE_SOFT_OVERLAY = 2
    private const val STYLE_OUTLINE = 3

    private val FULL_UV_RECT = RectF(0f, 0f, 1f, 1f)

    @VisibleForTesting
    internal fun blurDimensions(maskWidth: Int, maskHeight: Int): BlurSize {
      val halfW = maxOf(1, (maskWidth / 2) + (maskWidth and 1))
      val halfH = maxOf(1, (maskHeight / 2) + (maskHeight and 1))
      return BlurSize(halfW, halfH)
    }

    @VisibleForTesting
    internal fun blurStepScale(blurRadiusPx: Float): Float {
      val clamped = if (!blurRadiusPx.isFinite()) 0.5f else blurRadiusPx.coerceAtLeast(0.5f)
      return clamped / REFERENCE_BLUR_RADIUS_PX
    }

    private fun createLinearClampedTexture(): Int {
      val ids = IntArray(1)
      GLES20.glGenTextures(1, ids, 0)
      val texId = ids[0]
      if (texId == 0) return 0
      GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texId)
      GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
      GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
      GLES20.glTexParameteri(
        GLES20.GL_TEXTURE_2D,
        GLES20.GL_TEXTURE_WRAP_S,
        GLES20.GL_CLAMP_TO_EDGE,
      )
      GLES20.glTexParameteri(
        GLES20.GL_TEXTURE_2D,
        GLES20.GL_TEXTURE_WRAP_T,
        GLES20.GL_CLAMP_TO_EDGE,
      )
      GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0)
      return texId
    }

    private fun attachRgbaTextureToFbo(fboId: Int, texId: Int, width: Int, height: Int): Boolean {
      if (fboId == 0 || texId == 0) return false
      GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
      GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texId)
      GLES20.glTexImage2D(
        GLES20.GL_TEXTURE_2D,
        0,
        GLES20.GL_RGBA,
        width,
        height,
        0,
        GLES20.GL_RGBA,
        GLES20.GL_UNSIGNED_BYTE,
        null,
      )
      GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, fboId)
      GLES20.glFramebufferTexture2D(
        GLES20.GL_FRAMEBUFFER,
        GLES20.GL_COLOR_ATTACHMENT0,
        GLES20.GL_TEXTURE_2D,
        texId,
        0,
      )
      return GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER) ==
        GLES20.GL_FRAMEBUFFER_COMPLETE
    }

    @VisibleForTesting
    internal fun validateMaskBuffer(maskRgba: ByteBuffer, width: Int, height: Int): ByteBuffer {
      require(width > 0 && height > 0) {
        "Mask dimensions must be positive, got ${width}x${height}."
      }
      val buf = maskRgba.duplicate()
      buf.rewind()
      val requiredBytes = width.toLong() * height.toLong() * 4L
      require(requiredBytes <= Int.MAX_VALUE && buf.remaining().toLong() >= requiredBytes) {
        "RGBA8 mask buffer too small for ${width}x${height}: need $requiredBytes bytes, got ${buf.remaining()}."
      }
      return buf
    }

    private fun createProgram(vertexSource: String, fragmentSource: String): Int {
      val vertexShader = compileShader(GLES20.GL_VERTEX_SHADER, vertexSource)
      val fragmentShader =
        try {
          compileShader(GLES20.GL_FRAGMENT_SHADER, fragmentSource)
        } catch (t: Throwable) {
          GLES20.glDeleteShader(vertexShader)
          throw t
        }
      val prog = GLES20.glCreateProgram()
      GLES20.glAttachShader(prog, vertexShader)
      GLES20.glAttachShader(prog, fragmentShader)
      GLES20.glLinkProgram(prog)
      GLES20.glDeleteShader(vertexShader)
      GLES20.glDeleteShader(fragmentShader)
      val status = IntArray(1)
      GLES20.glGetProgramiv(prog, GLES20.GL_LINK_STATUS, status, 0)
      if (status[0] == 0) {
        val log = GLES20.glGetProgramInfoLog(prog)
        GLES20.glDeleteProgram(prog)
        throw IllegalStateException("Failed to link GlMaskOverlayRenderer program: $log")
      }
      return prog
    }

    private fun compileShader(type: Int, source: String): Int {
      val shader = GLES20.glCreateShader(type)
      GLES20.glShaderSource(shader, source)
      GLES20.glCompileShader(shader)
      val status = IntArray(1)
      GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, status, 0)
      if (status[0] == 0) {
        val log = GLES20.glGetShaderInfoLog(shader)
        GLES20.glDeleteShader(shader)
        throw IllegalStateException("Failed to compile GlMaskOverlayRenderer shader: $log")
      }
      return shader
    }

    private fun createFloatBuffer(values: FloatArray): FloatBuffer =
      ByteBuffer.allocateDirect(values.size * 4)
        .order(ByteOrder.nativeOrder())
        .asFloatBuffer()
        .put(values)
        .apply { position(0) }

    private const val BLUR_VERTEX_SHADER =
      """
      attribute vec4 aPosition;
      attribute vec2 aTexCoord;
      varying vec2 vTexCoord;
      void main() {
        gl_Position = aPosition;
        vTexCoord = aTexCoord;
      }
      """

    // 5-tap bilinear-sampled separable 1D Gaussian blur (equivalent to a 9-tap Gaussian with
    // sigma = 2.0 in half-res texels at 0.5x blur scale). Pass 1 fuses downsampling from the
    // full-res source with the horizontal pass; Pass 2 runs the vertical pass at 0.5x resolution.
    private const val BLUR_FRAGMENT_SHADER =
      """
      #ifdef GL_FRAGMENT_PRECISION_HIGH
      precision highp float;
      #else
      precision mediump float;
      #endif
      varying vec2 vTexCoord;
      uniform sampler2D uTex;
      uniform vec2 uTexelStep;
      void main() {
        vec2 o1 = uTexelStep * 1.4073334;
        vec2 o2 = uTexelStep * 3.2942150;
        float m = texture2D(uTex, vTexCoord).r * 0.2041637;
        m += (texture2D(uTex, vTexCoord + o1).r + texture2D(uTex, vTexCoord - o1).r) * 0.3040054;
        m += (texture2D(uTex, vTexCoord + o2).r + texture2D(uTex, vTexCoord - o2).r) * 0.0939128;
        gl_FragColor = vec4(m, 0.0, 0.0, 1.0);
      }
      """

    private const val VERTEX_SHADER =
      """
      attribute vec4 aPosition;
      attribute vec2 aTexCoord;
      uniform vec4 uUvRect;
      uniform float uFlipMaskY;
      varying vec2 vTexCoord;
      varying vec2 vMaskTexCoord;
      void main() {
        gl_Position = aPosition;
        vTexCoord = uUvRect.xy + aTexCoord * uUvRect.zw;
        vMaskTexCoord = uFlipMaskY > 0.5 ? vec2(vTexCoord.x, 1.0 - vTexCoord.y) : vTexCoord;
      }
      """

    // Fused bilinear upsample + contour outline extraction + video blend on GPU (2 texture fetches
    // per full-res pixel: 1 video + 1 pre-blurred or raw mask).
    private const val FRAGMENT_SHADER =
      """
      #ifdef GL_FRAGMENT_PRECISION_HIGH
      precision highp float;
      #else
      precision mediump float;
      #endif
      varying vec2 vTexCoord;
      varying vec2 vMaskTexCoord;
      uniform sampler2D uVideoTex;
      uniform sampler2D uMaskTex;
      uniform int uMaskStyle;
      uniform vec4 uMaskColor;

      void main() {
        vec4 color = texture2D(uVideoTex, vTexCoord);
        if (uMaskStyle == 1 || uMaskStyle == 2) {
          float m = texture2D(uMaskTex, vMaskTexCoord).r;
          color.rgb = mix(color.rgb, uMaskColor.rgb, m * uMaskColor.a);
        } else if (uMaskStyle == 3) {
          float m = texture2D(uMaskTex, vMaskTexCoord).r;
          float outline = clamp(4.0 * m * (1.0 - m) * 2.0 - 0.2, 0.0, 1.0);
          color.rgb = mix(color.rgb, uMaskColor.rgb, outline * uMaskColor.a);
        }
        gl_FragColor = color;
      }
      """
  }
}
