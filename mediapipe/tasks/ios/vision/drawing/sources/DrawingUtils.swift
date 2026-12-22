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

import CoreGraphics
import CoreImage
import CoreMedia
import CoreVideo
import Foundation
import ImageIO

#if canImport(UIKit)
  import UIKit
#endif

#if !MEDIAPIPE_SINGLE_MODULE
  import MediaPipeTasksComponents
  import MediaPipeTasksVisionCore
#endif

/// An RGBA color with normalized components in `0.0...1.0`.
public struct DrawingColor: Sendable, Equatable, Hashable {
  public var red: Float
  public var green: Float
  public var blue: Float
  public var alpha: Float

  public init(red: Float, green: Float, blue: Float, alpha: Float = 1.0) {
    self.red = red
    self.green = green
    self.blue = blue
    self.alpha = alpha
  }

  /// Creates a color from 8-bit RGBA components in `0...255`.
  public static func rgba(_ r: UInt8, _ g: UInt8, _ b: UInt8, _ a: UInt8 = 255) -> DrawingColor {
    DrawingColor(
      red: Float(r) / 255.0,
      green: Float(g) / 255.0,
      blue: Float(b) / 255.0,
      alpha: Float(a) / 255.0
    )
  }

  public static let white = DrawingColor(red: 1.0, green: 1.0, blue: 1.0, alpha: 1.0)
  public static let black = DrawingColor(red: 0.0, green: 0.0, blue: 0.0, alpha: 1.0)
  public static let clear = DrawingColor(red: 0.0, green: 0.0, blue: 0.0, alpha: 0.0)

  /// Converts this color to a `CGColor` in sRGB color space.
  public var cgColor: CGColor {
    CGColor(
      srgbRed: clampUnit(CGFloat(red)),
      green: clampUnit(CGFloat(green)),
      blue: clampUnit(CGFloat(blue)),
      alpha: clampUnit(CGFloat(alpha))
    )
  }

  var rgbaBytes: (r: UInt8, g: UInt8, b: UInt8, a: UInt8) {
    (
      UInt8(clamping: Int((clampUnit(red) * 255.0).rounded())),
      UInt8(clamping: Int((clampUnit(green) * 255.0).rounded())),
      UInt8(clamping: Int((clampUnit(blue) * 255.0).rounded())),
      UInt8(clamping: Int((clampUnit(alpha) * 255.0).rounded()))
    )
  }
}

/// Rendering style for binary or foreground segmentation and tracking masks.
public enum MaskStyle: Sendable, Hashable {
  /// Solid translucent fill over foreground pixels.
  case overlay
  /// Soft-edge feathered fill over foreground pixels.
  case softOverlay
  /// Anti-aliased contour outline around foreground mask boundaries.
  case outline
}

/// Styling options for drawing landmarks, connectors, and bounding boxes with `DrawingUtils`.
public struct DrawingSpec: Sendable, Equatable, Hashable {
  public var color: DrawingColor
  public var lineWidth: CGFloat
  public var radius: CGFloat
  public var fillColor: DrawingColor?

  public init(
    color: DrawingColor = .white,
    lineWidth: CGFloat = 4.0,
    radius: CGFloat = 6.0,
    fillColor: DrawingColor? = nil
  ) {
    self.color = color
    self.lineWidth = lineWidth
    self.radius = radius
    self.fillColor = fillColor
  }
}

/// Lightweight, decoupled Apple (iOS and macOS) drawing utility for MediaPipe Vision Tasks outputs.
///
/// Uses Core Image (Metal-backed by default) for GPU-accelerated mask compositing across
/// `MaskTracker`, `ImageSegmenter`, `InteractiveSegmenter`, and `PoseLandmarker`, and Core Graphics
/// for landmarks, connectors, and bounding boxes. Intentionally carries zero C++ task runtime
/// dependencies.
///
/// `@unchecked Sendable` because the only stored instance property is an immutable `CIContext`,
/// which Apple documents as thread-safe for concurrent rendering.
public final class DrawingUtils: @unchecked Sendable {
  private static let srgbColorSpace =
    CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()

  private let ciContext: CIContext

  /// Creates a `DrawingUtils` instance backed by `ciContext`.
  ///
  /// Reuse a single `DrawingUtils` instance (or inject a shared `CIContext`) across frames rather
  /// than allocating a new `CIContext` per frame.
  public init(ciContext: CIContext = CIContext(options: [.useSoftwareRenderer: false])) {
    self.ciContext = ciContext
  }

  /// Wraps an RGBA overlay `MPImage` (for example, pre-colorized RGBA masks or `MaskTracker`
  /// `.categoryMask` output) as a `CIImage`, preferring GPU-backed `CVPixelBuffer` storage to avoid
  /// CPU copies. Applies `mask.orientation` when non-`.up`.
  public func makeCIImage(fromOverlayMask mask: MPImage) -> CIImage? {
    let image: CIImage?
    if let pixelBuffer = extractPixelBuffer(from: mask) {
      let format = CVPixelBufferGetPixelFormatType(pixelBuffer)
      if format == kCVPixelFormatType_OneComponent32Float {
        image = CIImage(cvPixelBuffer: pixelBuffer, options: [.colorSpace: NSNull()])
      } else if hasEmbeddedColorSpace(pixelBuffer) {
        image = CIImage(cvPixelBuffer: pixelBuffer)
      } else {
        image = CIImage(cvPixelBuffer: pixelBuffer, options: [.colorSpace: Self.srgbColorSpace])
      }
    } else if let cgImage = mask.cgImage {
      image = CIImage(cgImage: cgImage)
    } else if let rgba = mask.rgbaData {
      image = makeCIImage(fromRGBABytes: rgba, width: Int(mask.width), height: Int(mask.height))
    } else if let floats = mask.floatData {
      image = makeCIImage(fromFloatData: floats, width: Int(mask.width), height: Int(mask.height))
    } else {
      image = nil
    }
    guard let image else { return nil }
    return applyOrientation(image, orientation: mask.orientation)
  }

  /// GPU-composites an RGBA overlay `MPImage` over `background`, scaling the mask to match
  /// `background.extent` when dimensions differ.
  public func compositeOverlayMask(_ mask: MPImage, over background: CIImage) -> CIImage? {
    guard let maskImage = makeCIImage(fromOverlayMask: mask) else { return nil }
    return composite(maskImage, over: background)
  }

  /// GPU-composites a foreground mask (such as `MaskTracker` `.objectMasks` / `.packedBinaryMasks`
  /// where the R channel encodes foreground intensity, or `InteractiveSegmenter`
  /// `kCVPixelFormatType_OneComponent32Float` masks) over `background` using Core Image Metal
  /// filters.
  ///
  /// Works directly on raw binary/foreground masks without modifying the underlying inference
  /// graph, supporting `.overlay`, `.softOverlay`, and `.outline`. Applies `mask.orientation` when
  /// non-`.up`.
  public func compositeMask(
    _ mask: MPImage,
    style: MaskStyle,
    color: DrawingColor,
    over background: CIImage,
    opacity: CGFloat = 1.0,
    blurRadius: CGFloat = 3.5
  ) -> CIImage? {
    // Disable Core Image color management (`NSNull()`) so non-binary mask intensities stay linear
    // and 1-component `OneComponent32Float` buffers are not tagged with an RGB color space. Ignore
    // alpha on raw RGBA/`32BGRA` masks so `CIColorMatrix` does not unpremultiply and zero out R
    // when alpha is 0 (e.g., `MaskTracker` `.packedBinaryMasks` with fewer than 4 tracked objects).
    let rawMaskImage: CIImage?
    if let pixelBuffer = extractPixelBuffer(from: mask) {
      let bufferImage = CIImage(cvPixelBuffer: pixelBuffer, options: [.colorSpace: NSNull()])
      if CVPixelBufferGetPixelFormatType(pixelBuffer) == kCVPixelFormatType_32BGRA {
        rawMaskImage = bufferImage.settingAlphaOne(in: bufferImage.extent)
      } else {
        rawMaskImage = bufferImage
      }
    } else if let rgba = mask.rgbaData {
      rawMaskImage = makeCIImage(
        fromRGBABytes: rgba,
        width: Int(mask.width),
        height: Int(mask.height),
        ignoreAlpha: true,
        disableColorManagement: true
      )
    } else if let floats = mask.floatData {
      rawMaskImage = makeCIImage(
        fromFloatData: floats, width: Int(mask.width), height: Int(mask.height))
    } else if let cgImage = mask.cgImage {
      rawMaskImage = makeRawMaskCIImage(from: cgImage)
    } else {
      rawMaskImage = nil
    }
    guard let rawMaskImage else { return nil }
    let extent = background.extent
    if extent.isEmpty { return background }
    var maskImage = applyOrientation(rawMaskImage, orientation: mask.orientation)
    maskImage = scale(maskImage, to: extent)

    // Extract foreground intensity from the R channel as an opaque grayscale mask. Crop back to
    // `extent` because the non-zero alpha bias expands `weight.extent` to `CGRect.infinite`, which
    // would otherwise make `.clampedToExtent()` a no-op and blur against black along frame borders.
    var weight = maskImage.applyingFilter(
      "CIColorMatrix",
      parameters: [
        "inputRVector": CIVector(x: 1, y: 0, z: 0, w: 0),
        "inputGVector": CIVector(x: 1, y: 0, z: 0, w: 0),
        "inputBVector": CIVector(x: 1, y: 0, z: 0, w: 0),
        "inputAVector": CIVector(x: 0, y: 0, z: 0, w: 0),
        "inputBiasVector": CIVector(x: 0, y: 0, z: 0, w: 1),
      ]
    ).cropped(to: extent)

    let clampedBlur = blurRadius.isFinite ? max(blurRadius, 0.5) : 0.5
    if style == .softOverlay || style == .outline {
      if isFiniteRect(extent), extent.width >= 16, extent.height >= 16 {
        // Run Core Image's separable Metal Gaussian blur at 0.5x resolution to cut blur pixel work
        // by 4x, then bilinearly upscale back to `extent`.
        let halfWidth = max(1, Int((extent.width * 0.5).rounded()))
        let halfHeight = max(1, Int((extent.height * 0.5).rounded()))
        let halfExtent = CGRect(x: 0, y: 0, width: halfWidth, height: halfHeight)
        let scaledRadius = clampedBlur * (CGFloat(halfWidth) / extent.width)
        let downsampled = scale(weight, to: halfExtent).cropped(to: halfExtent)
        let blurredHalf =
          downsampled
          .clampedToExtent()
          .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: scaledRadius])
          .cropped(to: halfExtent)
        weight = scale(blurredHalf, to: extent).cropped(to: extent)
      } else {
        weight =
          weight
          .clampedToExtent()
          .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: clampedBlur])
          .cropped(to: extent)
      }
    }

    if style == .outline {
      let inverted = weight.applyingFilter("CIColorInvert")
      let product = weight.applyingFilter(
        "CIMultiplyCompositing",
        parameters: [kCIInputBackgroundImageKey: inverted]
      )
      weight =
        product
        .applyingFilter(
          "CIColorMatrix",
          parameters: [
            "inputRVector": CIVector(x: 8, y: 0, z: 0, w: 0),
            "inputGVector": CIVector(x: 0, y: 8, z: 0, w: 0),
            "inputBVector": CIVector(x: 0, y: 0, z: 8, w: 0),
            "inputAVector": CIVector(x: 0, y: 0, z: 0, w: 0),
            "inputBiasVector": CIVector(x: -0.2, y: -0.2, z: -0.2, w: 1),
          ]
        )
        .applyingFilter("CIColorClamp")
        .cropped(to: extent)
    }

    let clampedOpacity = clampUnit(opacity)
    let r = clampUnit(CGFloat(color.red))
    let g = clampUnit(CGFloat(color.green))
    let b = clampUnit(CGFloat(color.blue))
    let effectiveAlpha = clampUnit(CGFloat(color.alpha)) * clampedOpacity
    if effectiveAlpha <= 0.0 {
      return background.cropped(to: extent)
    }
    // Keep `fill` opaque and scale `weight` by `effectiveAlpha`, because `CIBlendWithMask`
    // linearly interpolates all RGBA channels and would otherwise drop `background` when `a < 1`.
    if effectiveAlpha < 1.0 {
      weight = weight.applyingFilter(
        "CIColorMatrix",
        parameters: [
          "inputRVector": CIVector(x: effectiveAlpha, y: 0, z: 0, w: 0),
          "inputGVector": CIVector(x: 0, y: effectiveAlpha, z: 0, w: 0),
          "inputBVector": CIVector(x: 0, y: 0, z: effectiveAlpha, w: 0),
          "inputAVector": CIVector(x: 0, y: 0, z: 0, w: 1),
          "inputBiasVector": CIVector(x: 0, y: 0, z: 0, w: 0),
        ]
      ).cropped(to: extent)
    }
    let fill = CIImage(
      color: CIColor(red: r, green: g, blue: b, alpha: 1.0, colorSpace: Self.srgbColorSpace)
        ?? CIColor(red: r, green: g, blue: b, alpha: 1.0)
    ).cropped(to: extent)

    return fill.applyingFilter(
      "CIBlendWithMask",
      parameters: [
        kCIInputBackgroundImageKey: background,
        kCIInputMaskImageKey: weight,
      ]
    ).cropped(to: extent)
  }

  /// Renders a single-channel `uint8` category `MPMask` (such as
  /// `ImageSegmenterResult.categoryMask`) using `colorMap` and optionally GPU-composites it over
  /// `background`.
  ///
  /// Mirrors Web `DrawingUtils.drawCategoryMask`. For `InteractiveSegmenter.segment` (which returns
  /// a float32 `MPImage`), use `compositeMask(_:style:color:over:opacity:blurRadius:)`.
  public func renderCategoryMask(
    _ mask: MPMask,
    colorMap: [UInt8: DrawingColor],
    backgroundColor: DrawingColor = .clear,
    over background: CIImage? = nil
  ) -> CIImage? {
    guard mask.width > 0, mask.height > 0 else { return nil }
    var colorLut = [(r: UInt8, g: UInt8, b: UInt8, a: UInt8)](
      repeating: backgroundColor.rgbaBytes, count: 256)
    for (category, color) in colorMap {
      colorLut[Int(category)] = color.rgbaBytes
    }
    let elements = mask.uint8Elements
    var rgba = [UInt8](repeating: 0, count: mask.pixelCount * 4)
    for i in 0..<mask.pixelCount {
      let c = colorLut[Int(elements[i])]
      let offset = i * 4
      rgba[offset] = c.r
      rgba[offset + 1] = c.g
      rgba[offset + 2] = c.b
      rgba[offset + 3] = c.a
    }
    guard let maskImage = makeCIImage(fromRGBABytes: rgba, width: mask.width, height: mask.height)
    else { return nil }
    guard let background else { return maskImage }
    return composite(maskImage, over: background)
  }

  /// Renders a single-channel `float32` confidence `MPMask` (such as
  /// `ImageSegmenterResult.confidenceMasks` or `PoseLandmarker` segmentation masks) tinted with
  /// `overlayColor` and optionally GPU-composites it over `background`.
  ///
  /// Mirrors Web `DrawingUtils.drawConfidenceMask`. For `InteractiveSegmenter.segment` (which
  /// returns a float32 `MPImage`), use `compositeMask(_:style:color:over:opacity:blurRadius:)`.
  public func renderConfidenceMask(
    _ mask: MPMask,
    overlayColor: DrawingColor,
    backgroundColor: DrawingColor = .clear,
    over background: CIImage? = nil
  ) -> CIImage? {
    guard mask.width > 0, mask.height > 0 else { return nil }
    let fg = overlayColor.rgbaBytes
    let bg = backgroundColor.rgbaBytes
    let fgA = Float(fg.a) / 255.0
    let fgR = (Float(fg.r) / 255.0) * fgA
    let fgG = (Float(fg.g) / 255.0) * fgA
    let fgB = (Float(fg.b) / 255.0) * fgA
    let bgA = Float(bg.a) / 255.0
    let bgR = (Float(bg.r) / 255.0) * bgA
    let bgG = (Float(bg.g) / 255.0) * bgA
    let bgB = (Float(bg.b) / 255.0) * bgA
    let elements = mask.float32Elements
    var rgba = [UInt8](repeating: 0, count: mask.pixelCount * 4)
    // Interpolate in premultiplied RGBA space and unpremultiply so semi-confident pixels are not
    // darkened by c^2 when ingested via CGImageAlphaInfo.last.
    for i in 0..<mask.pixelCount {
      let c = clampUnit(elements[i])
      let inv = 1.0 - c
      let outA = bgA * inv + fgA * c
      guard outA > 0.0 else { continue }
      let offset = i * 4
      rgba[offset] = UInt8(clamping: Int((((bgR * inv + fgR * c) / outA) * 255.0).rounded()))
      rgba[offset + 1] = UInt8(clamping: Int((((bgG * inv + fgG * c) / outA) * 255.0).rounded()))
      rgba[offset + 2] = UInt8(clamping: Int((((bgB * inv + fgB * c) / outA) * 255.0).rounded()))
      rgba[offset + 3] = UInt8(clamping: Int((outA * 255.0).rounded()))
    }
    guard let maskImage = makeCIImage(fromRGBABytes: rgba, width: mask.width, height: mask.height)
    else { return nil }
    guard let background else { return maskImage }
    return composite(maskImage, over: background)
  }

  /// Renders `image` directly into `pixelBuffer` on the `CIContext` GPU pipeline.
  public func render(_ image: CIImage, to pixelBuffer: CVPixelBuffer) {
    let bounds = CGRect(
      x: 0,
      y: 0,
      width: CVPixelBufferGetWidth(pixelBuffer),
      height: CVPixelBufferGetHeight(pixelBuffer)
    )
    ciContext.render(image, to: pixelBuffer, bounds: bounds, colorSpace: Self.srgbColorSpace)
  }

  /// Materializes `image` into a `CGImage`.
  public func makeCGImage(from image: CIImage) -> CGImage? {
    ciContext.createCGImage(image, from: image.extent)
  }

  /// Draws normalized landmarks onto `context` assuming a top-left pixel coordinate space of
  /// `imageSize`.
  public func drawLandmarks(
    _ landmarks: [NormalizedLandmark],
    in context: CGContext,
    imageSize: CGSize,
    spec: DrawingSpec = DrawingSpec(),
    minVisibility: Float = 0.0,
    minPresence: Float = 0.0
  ) {
    guard !landmarks.isEmpty, spec.radius > 0, imageSize.width > 0, imageSize.height > 0 else {
      return
    }
    context.saveGState()
    defer { context.restoreGState() }

    let fillColor = (spec.fillColor ?? spec.color).cgColor
    context.setFillColor(fillColor)
    let shouldStroke = spec.lineWidth > 0 && spec.fillColor != nil
    if shouldStroke {
      context.setStrokeColor(spec.color.cgColor)
      context.setLineWidth(spec.lineWidth)
    }

    for landmark in landmarks {
      guard isDrawable(landmark, minVisibility: minVisibility, minPresence: minPresence) else {
        continue
      }
      let cx = CGFloat(landmark.x) * imageSize.width
      let cy = CGFloat(landmark.y) * imageSize.height
      let rect = CGRect(
        x: cx - spec.radius,
        y: cy - spec.radius,
        width: spec.radius * 2,
        height: spec.radius * 2
      )
      context.fillEllipse(in: rect)
      if shouldStroke {
        context.strokeEllipse(in: rect)
      }
    }
  }

  /// Draws connector lines between pairs of `landmarks` onto `context` assuming a top-left pixel
  /// coordinate space of `imageSize`.
  public func drawConnectors(
    _ landmarks: [NormalizedLandmark],
    connections: [Connection],
    in context: CGContext,
    imageSize: CGSize,
    spec: DrawingSpec = DrawingSpec(),
    minVisibility: Float = 0.0,
    minPresence: Float = 0.0
  ) {
    guard !landmarks.isEmpty, !connections.isEmpty, spec.lineWidth > 0, imageSize.width > 0,
      imageSize.height > 0
    else {
      return
    }
    context.saveGState()
    defer { context.restoreGState() }

    context.setStrokeColor(spec.color.cgColor)
    context.setLineWidth(spec.lineWidth)
    context.setLineCap(.round)
    context.setLineJoin(.round)

    for connection in connections {
      guard landmarks.indices.contains(connection.start),
        landmarks.indices.contains(connection.end)
      else { continue }
      let start = landmarks[connection.start]
      let end = landmarks[connection.end]
      guard isDrawable(start, minVisibility: minVisibility, minPresence: minPresence),
        isDrawable(end, minVisibility: minVisibility, minPresence: minPresence)
      else { continue }
      context.beginPath()
      context.move(
        to: CGPoint(x: CGFloat(start.x) * imageSize.width, y: CGFloat(start.y) * imageSize.height)
      )
      context.addLine(
        to: CGPoint(x: CGFloat(end.x) * imageSize.width, y: CGFloat(end.y) * imageSize.height)
      )
      context.strokePath()
    }
  }

  /// Draws a bounding box rectangle onto `context` assuming a top-left pixel coordinate space.
  ///
  /// `rect` is expected in pixel coordinates rather than normalized `[0, 1]` coordinates (unlike
  /// `MaskTrackerResult.TrackedObject.boundingBox`).
  public func drawBoundingBox(
    _ rect: CGRect,
    in context: CGContext,
    spec: DrawingSpec = DrawingSpec()
  ) {
    context.saveGState()
    defer { context.restoreGState() }

    if let fillColor = spec.fillColor {
      context.setFillColor(fillColor.cgColor)
      context.fill(rect)
    }
    if spec.lineWidth > 0 {
      context.setStrokeColor(spec.color.cgColor)
      context.setLineWidth(spec.lineWidth)
      context.stroke(rect)
    }
  }

  private func makeCIImage(
    fromRGBABytes bytes: [UInt8],
    width: Int,
    height: Int,
    ignoreAlpha: Bool = false,
    disableColorManagement: Bool = false
  ) -> CIImage? {
    guard width > 0, height > 0 else { return nil }
    let (pixelCount, pixelOverflow) = width.multipliedReportingOverflow(by: height)
    let (requiredBytes, byteOverflow) = pixelCount.multipliedReportingOverflow(by: 4)
    guard !pixelOverflow, !byteOverflow, bytes.count >= requiredBytes else { return nil }
    let data = Data(bytes)
    guard let provider = CGDataProvider(data: data as CFData) else { return nil }
    let alphaInfo: CGImageAlphaInfo = ignoreAlpha ? .noneSkipLast : .last
    let bitmapInfo = CGBitmapInfo(
      rawValue: alphaInfo.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
    )
    guard
      let cgImage = CGImage(
        width: width,
        height: height,
        bitsPerComponent: 8,
        bitsPerPixel: 32,
        bytesPerRow: width * 4,
        space: Self.srgbColorSpace,
        bitmapInfo: bitmapInfo,
        provider: provider,
        decode: nil,
        shouldInterpolate: true,
        intent: .defaultIntent
      )
    else { return nil }
    if disableColorManagement {
      return CIImage(cgImage: cgImage, options: [.colorSpace: NSNull()])
    }
    return CIImage(cgImage: cgImage)
  }

  private func extractPixelBuffer(from mask: MPImage) -> CVPixelBuffer? {
    if let pixelBuffer = mask.pixelBuffer {
      return pixelBuffer
    }
    if let sampleBuffer = mask.sampleBuffer {
      return CMSampleBufferGetImageBuffer(sampleBuffer)
    }
    return nil
  }

  private func makeRawMaskCIImage(from cgImage: CGImage) -> CIImage {
    // For unpremultiplied CGImages (`.last` / `.first`), re-tagging alphaInfo to `.noneSkipLast` /
    // `.noneSkipFirst` via the existing CGDataProvider avoids Core Image premultiplying RGB by
    // alpha=0 before `settingAlphaOne(in:)` runs.
    let skipAlphaInfo: CGImageAlphaInfo? =
      switch cgImage.alphaInfo {
      case .last: .noneSkipLast
      case .first: .noneSkipFirst
      default: nil
      }
    if let skipAlphaInfo,
      let provider = cgImage.dataProvider,
      let colorSpace = cgImage.colorSpace
    {
      let nonAlphaFlags = cgImage.bitmapInfo.rawValue & ~CGBitmapInfo.alphaInfoMask.rawValue
      let bitmapInfo = CGBitmapInfo(rawValue: nonAlphaFlags | skipAlphaInfo.rawValue)
      if let opaqueCG = CGImage(
        width: cgImage.width,
        height: cgImage.height,
        bitsPerComponent: cgImage.bitsPerComponent,
        bitsPerPixel: cgImage.bitsPerPixel,
        bytesPerRow: cgImage.bytesPerRow,
        space: colorSpace,
        bitmapInfo: bitmapInfo,
        provider: provider,
        decode: cgImage.decode,
        shouldInterpolate: cgImage.shouldInterpolate,
        intent: cgImage.renderingIntent
      ) {
        return CIImage(cgImage: opaqueCG, options: [.colorSpace: NSNull()])
      }
    }
    let cgCIImage = CIImage(cgImage: cgImage, options: [.colorSpace: NSNull()])
    return cgCIImage.settingAlphaOne(in: cgCIImage.extent)
  }

  private func makeCIImage(fromFloatData floats: [Float], width: Int, height: Int) -> CIImage? {
    guard width > 0, height > 0 else { return nil }
    let (pixelCount, overflow) = width.multipliedReportingOverflow(by: height)
    guard !overflow, floats.count >= pixelCount else { return nil }
    var pixelBufferOut: CVPixelBuffer?
    let status = CVPixelBufferCreate(
      kCFAllocatorDefault,
      width,
      height,
      kCVPixelFormatType_OneComponent32Float,
      nil,
      &pixelBufferOut
    )
    guard status == kCVReturnSuccess, let pixelBuffer = pixelBufferOut else { return nil }
    guard CVPixelBufferLockBaseAddress(pixelBuffer, []) == kCVReturnSuccess else { return nil }
    defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, []) }
    guard let baseAddress = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
    let stride = CVPixelBufferGetBytesPerRow(pixelBuffer)
    let rowBytes = width * MemoryLayout<Float>.stride
    floats.withUnsafeBytes { srcRaw in
      guard let srcBase = srcRaw.baseAddress else { return }
      if stride == rowBytes {
        baseAddress.copyMemory(from: srcBase, byteCount: height * rowBytes)
      } else {
        for row in 0..<height {
          baseAddress.advanced(by: row * stride).copyMemory(
            from: srcBase.advanced(by: row * rowBytes), byteCount: rowBytes)
        }
      }
    }
    return CIImage(cvPixelBuffer: pixelBuffer, options: [.colorSpace: NSNull()])
  }

  private func hasEmbeddedColorSpace(_ pixelBuffer: CVPixelBuffer) -> Bool {
    CVBufferCopyAttachment(pixelBuffer, kCVImageBufferCGColorSpaceKey, nil) != nil
      || CVBufferCopyAttachment(pixelBuffer, kCVImageBufferColorPrimariesKey, nil) != nil
  }

  private func applyOrientation(
    _ image: CIImage, orientation: MPImageOrientation
  ) -> CIImage {
    let cgOrientation = cgImageOrientation(from: orientation)
    return cgOrientation == .up ? image : image.oriented(cgOrientation)
  }

  private func cgImageOrientation(
    from orientation: MPImageOrientation
  ) -> CGImagePropertyOrientation {
    #if canImport(UIKit)
      switch orientation {
      case .up: return .up
      case .down: return .down
      case .left: return .left
      case .right: return .right
      case .upMirrored: return .upMirrored
      case .downMirrored: return .downMirrored
      case .leftMirrored: return .leftMirrored
      case .rightMirrored: return .rightMirrored
      @unknown default: return .up
      }
    #else
      return orientation
    #endif
  }

  private func composite(_ maskImage: CIImage, over background: CIImage) -> CIImage {
    let extent = background.extent
    if extent.isEmpty { return background }
    let composited = scale(maskImage, to: extent).composited(over: background)
    return isFiniteRect(extent) ? composited.cropped(to: extent) : composited
  }

  private func scale(_ image: CIImage, to targetExtent: CGRect) -> CIImage {
    let sourceExtent = image.extent
    guard isFiniteRect(sourceExtent), sourceExtent.width > 0, sourceExtent.height > 0,
      isFiniteRect(targetExtent), !targetExtent.isEmpty
    else { return image }
    if sourceExtent == targetExtent { return image }
    let scaleX = targetExtent.width / sourceExtent.width
    let scaleY = targetExtent.height / sourceExtent.height
    return image
      .clampedToExtent()
      .transformed(
        by: CGAffineTransform(translationX: -sourceExtent.origin.x, y: -sourceExtent.origin.y)
          .concatenating(CGAffineTransform(scaleX: scaleX, y: scaleY))
          .concatenating(
            CGAffineTransform(translationX: targetExtent.origin.x, y: targetExtent.origin.y)
          )
      )
      .cropped(to: targetExtent)
  }

  private func isFiniteRect(_ rect: CGRect) -> Bool {
    !rect.isNull && !rect.isInfinite
      && rect.origin.x.isFinite && rect.origin.y.isFinite
      && rect.size.width.isFinite && rect.size.height.isFinite
  }

  private func isDrawable(
    _ landmark: NormalizedLandmark,
    minVisibility: Float,
    minPresence: Float
  ) -> Bool {
    let visibility = landmark.visibility ?? 1.0
    let presence = landmark.presence ?? 1.0
    return visibility >= minVisibility && presence >= minPresence
  }
}

/// Clamps `value` to `0...1`, mapping `NaN` to `0` (Swift's `min`/`max` propagate a leading `NaN`).
private func clampUnit<T: BinaryFloatingPoint>(_ value: T) -> T {
  value.isNaN ? 0 : min(max(value, 0), 1)
}
