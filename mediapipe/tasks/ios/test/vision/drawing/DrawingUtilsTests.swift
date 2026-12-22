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
import MediaPipeTasksComponents
import MediaPipeTasksVisionCore
import MediaPipeTasksVisionDrawing
import Testing

struct DrawingUtilsTests {
  private let utils = DrawingUtils(ciContext: CIContext(options: [.useSoftwareRenderer: true]))

  @Test
  func `compositeOverlayMask preserves top-left orientation and alpha blends over background`()
    throws
  {
    // 2x2 black background.
    let background = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: 2, height: 2))

    // Top-left opaque blue, top-right transparent, bottom-left 50% green, bottom-right opaque red.
    let rgba: [UInt8] = [
      0, 0, 255, 255,
      0, 0, 0, 0,
      0, 255, 0, 128,
      255, 0, 0, 255,
    ]
    let mask = try MPImage(rgbaData: rgba, width: 2, height: 2)

    let composited = try #require(utils.compositeOverlayMask(mask, over: background))
    let cgImage = try #require(utils.makeCGImage(from: composited))
    let pixels = try readTopDownRGBA(from: cgImage)

    // Top-left (0, 0): blue.
    #expect(pixels[0] < 10)
    #expect(pixels[1] < 10)
    #expect(pixels[2] > 245)
    // Top-right (1, 0): black background untouched.
    #expect(pixels[4] < 10)
    #expect(pixels[5] < 10)
    #expect(pixels[6] < 10)
    // Bottom-left (0, 1): ~50% green (Core Image composites in linear light, mapping 0.5 to ~188
    // in sRGB gamma).
    #expect(pixels[8] < 10)
    #expect(pixels[9] > 120)
    #expect(pixels[9] < 200)
    // Bottom-right (1, 1): red.
    #expect(pixels[12] > 245)
    #expect(pixels[13] < 10)
  }

  @Test
  func `renderCategoryMask maps category indices to configured colors`() throws {
    let background = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: 2, height: 1))
    let categories: [UInt8] = [0, 1]
    let mask = try categories.withUnsafeBufferPointer { ptr in
      MPMask(uint8Data: try #require(ptr.baseAddress), width: 2, height: 1)
    }

    let rendered = try #require(
      utils.renderCategoryMask(
        mask,
        colorMap: [1: .rgba(255, 0, 0, 255)],
        backgroundColor: .clear,
        over: background
      )
    )
    let cgImage = try #require(utils.makeCGImage(from: rendered))
    let pixels = try readTopDownRGBA(from: cgImage)

    #expect(pixels[0] < 10)
    #expect(pixels[4] > 245)
  }

  @Test
  func `renderConfidenceMask blends background and overlay colors`() throws {
    let background = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: 2, height: 1))
    let confidences: [Float] = [0.0, 1.0]
    let mask = try confidences.withUnsafeBufferPointer { ptr in
      MPMask(float32Data: try #require(ptr.baseAddress), width: 2, height: 1)
    }

    let rendered = try #require(
      utils.renderConfidenceMask(
        mask,
        overlayColor: .rgba(0, 255, 0, 255),
        over: background
      )
    )
    let cgImage = try #require(utils.makeCGImage(from: rendered))
    let pixels = try readTopDownRGBA(from: cgImage)

    #expect(pixels[1] < 10)
    #expect(pixels[5] > 245)
  }

  @Test
  func `renderConfidenceMask at half confidence avoids double premultiplication and handles NaN`()
    throws
  {
    let background = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: 2, height: 1))
    let confidences: [Float] = [0.5, .nan]
    let mask = try confidences.withUnsafeBufferPointer { ptr in
      MPMask(float32Data: try #require(ptr.baseAddress), width: 2, height: 1)
    }

    let rendered = try #require(
      utils.renderConfidenceMask(
        mask,
        overlayColor: .rgba(0, 255, 0, 255),
        backgroundColor: .clear,
        over: background
      )
    )
    let cgImage = try #require(utils.makeCGImage(from: rendered))
    let pixels = try readTopDownRGBA(from: cgImage)

    // Without premultiplied interpolation, c = 0.5 darkens to c^2 (~92 sRGB / ~64 linear).
    #expect(pixels[1] > 120)
    #expect(pixels[1] < 205)
    // NaN confidence clamps to 0, leaving the black background untouched.
    #expect(pixels[5] < 10)
  }

  @Test
  func `drawLandmarks, drawConnectors, and drawBoundingBox render expected pixels`() throws {
    let width = 20
    let height = 20
    var bytes = [UInt8](repeating: 0, count: width * height * 4)
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    let context = try #require(
      CGContext(
        data: &bytes,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: width * 4,
        space: colorSpace,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
      )
    )
    // Flip to top-left origin matching normalized landmark coordinates.
    context.translateBy(x: 0, y: CGFloat(height))
    context.scaleBy(x: 1, y: -1)

    let size = CGSize(width: width, height: height)
    let landmarks = [
      NormalizedLandmark(x: 0.25, y: 0.5, z: 0, visibility: 1, presence: 1),
      NormalizedLandmark(x: 0.75, y: 0.5, z: 0, visibility: 1, presence: 1),
    ]
    utils.drawConnectors(
      landmarks,
      connections: [Connection(start: 0, end: 1)],
      in: context,
      imageSize: size,
      spec: DrawingSpec(color: .rgba(255, 0, 0), lineWidth: 2)
    )
    utils.drawLandmarks(
      landmarks,
      in: context,
      imageSize: size,
      spec: DrawingSpec(color: .rgba(0, 255, 0), radius: 2)
    )
    utils.drawBoundingBox(
      CGRect(x: 0.5, y: 0.5, width: 19, height: 19),
      in: context,
      spec: DrawingSpec(color: .rgba(0, 0, 255), lineWidth: 1)
    )

    // Midpoint (10, 10) is red; landmark center (5, 10) is green; left border (0, 10) is blue.
    let mid = (10 * width + 10) * 4
    let lm = (10 * width + 5) * 4
    let border = (10 * width + 0) * 4
    #expect(bytes[mid] > 200)
    #expect(bytes[lm + 1] > 200)
    #expect(bytes[border + 2] > 200)
  }

  @Test
  func `compositeMask with outline draws contour and leaves interior and background unchanged`()
    throws
  {
    let size = 35
    let background = CIImage(color: .black).cropped(
      to: CGRect(x: 0, y: 0, width: size, height: size))

    // Solid 19x19 foreground square at [8...26, 8...26] (R=255 foreground).
    var rgba = [UInt8](repeating: 0, count: size * size * 4)
    for y in 8...26 {
      for x in 8...26 {
        let offset = (y * size + x) * 4
        rgba[offset] = 255
        rgba[offset + 3] = 255
      }
    }
    let mask = try MPImage(rgbaData: rgba, width: size, height: size)

    let composited = try #require(
      utils.compositeMask(mask, style: .outline, color: .rgba(66, 133, 244), over: background)
    )
    let cgImage = try #require(utils.makeCGImage(from: composited))
    let pixels = try readTopDownRGBA(from: cgImage)

    let corner = (0 * size + 0) * 4
    let center = (17 * size + 17) * 4
    let edge = (17 * size + 8) * 4
    #expect(pixels[corner + 2] < 10)
    #expect(pixels[center + 2] < 10)
    #expect(pixels[edge + 2] > 150)
  }

  @Test
  func `compositeMask with softOverlay feathers boundary while keeping interior opaque`() throws {
    let size = 35
    let background = CIImage(color: .black).cropped(
      to: CGRect(x: 0, y: 0, width: size, height: size))

    var rgba = [UInt8](repeating: 0, count: size * size * 4)
    for y in 8...26 {
      for x in 8...26 {
        let offset = (y * size + x) * 4
        rgba[offset] = 255
        rgba[offset + 3] = 255
      }
    }
    let mask = try MPImage(rgbaData: rgba, width: size, height: size)

    let composited = try #require(
      utils.compositeMask(mask, style: .softOverlay, color: .rgba(0, 255, 0), over: background)
    )
    let pixels = try readTopDownRGBA(from: try #require(utils.makeCGImage(from: composited)))

    let corner = (0 * size + 0) * 4
    let center = (17 * size + 17) * 4
    let outerHalo = (17 * size + 6) * 4
    #expect(pixels[corner + 1] < 10)
    #expect(pixels[center + 1] > 240)
    #expect(pixels[outerHalo + 1] > 0)
    #expect(pixels[outerHalo + 1] < 240)
  }

  @Test
  func `compositeMask with partial opacity preserves background color and alpha`() throws {
    let background = CIImage(color: .red).cropped(to: CGRect(x: 0, y: 0, width: 2, height: 2))
    let rgba: [UInt8] = Array(repeating: [255, 0, 0, 255], count: 4).flatMap { $0 }
    let mask = try MPImage(rgbaData: rgba, width: 2, height: 2)

    let blended = try #require(
      utils.compositeMask(
        mask,
        style: .overlay,
        color: .rgba(0, 255, 0, 255),
        over: background,
        opacity: 0.5
      )
    )
    let blendedPixels = try readTopDownRGBA(from: try #require(utils.makeCGImage(from: blended)))
    #expect(blendedPixels[0] > 115)
    #expect(blendedPixels[1] > 115)
    #expect(blendedPixels[3] > 245)

    for zeroOpacity in [CGFloat(0.0), CGFloat.nan] {
      let unchanged = try #require(
        utils.compositeMask(
          mask,
          style: .overlay,
          color: .rgba(0, 255, 0, 255),
          over: background,
          opacity: zeroOpacity
        )
      )
      let pixels = try readTopDownRGBA(from: try #require(utils.makeCGImage(from: unchanged)))
      #expect(pixels[0] > 245)
      #expect(pixels[1] < 10)
      #expect(pixels[3] > 245)
    }
  }

  @Test
  func `compositeMask with outline touching frame border does not draw false border outline`()
    throws
  {
    let size = 35
    let background = CIImage(color: .black).cropped(
      to: CGRect(x: 0, y: 0, width: size, height: size))

    // Foreground quadrant touching top (y = 0) and left (x = 0) frame borders.
    var rgba = [UInt8](repeating: 0, count: size * size * 4)
    for y in 0...17 {
      for x in 0...17 {
        let offset = (y * size + x) * 4
        rgba[offset] = 255
        rgba[offset + 3] = 255
      }
    }
    let mask = try MPImage(rgbaData: rgba, width: size, height: size)

    let composited = try #require(
      utils.compositeMask(mask, style: .outline, color: .rgba(66, 133, 244), over: background)
    )
    let pixels = try readTopDownRGBA(from: try #require(utils.makeCGImage(from: composited)))

    let topBorder = (0 * size + 8) * 4
    let leftBorder = (8 * size + 0) * 4
    let interiorEdge = (8 * size + 17) * 4
    #expect(pixels[topBorder + 2] < 10)
    #expect(pixels[leftBorder + 2] < 10)
    #expect(pixels[interiorEdge + 2] > 150)
  }

  @Test
  func `compositeMask accepts 32BGRA CVPixelBuffer-backed mask without rgbaData`() throws {
    let size = 35
    let buffer = try make32BGRAPixelBuffer(width: size, height: size) { x, y in
      let fg: UInt8 = (x >= 8 && x <= 26 && y >= 8 && y <= 26) ? 255 : 0
      return (b: fg, g: fg, r: fg, a: 255)
    }

    let mask = try MPImage(pixelBuffer: buffer)
    #expect(mask.rgbaData == nil)
    let background = CIImage(color: .black).cropped(
      to: CGRect(x: 0, y: 0, width: size, height: size))
    let composited = try #require(
      utils.compositeMask(mask, style: .outline, color: .rgba(66, 133, 244), over: background)
    )
    let pixels = try readTopDownRGBA(from: try #require(utils.makeCGImage(from: composited)))
    let corner = (0 * size + 0) * 4
    let center = (17 * size + 17) * 4
    let edge = (17 * size + 8) * 4
    #expect(pixels[corner + 2] < 10)
    #expect(pixels[center + 2] < 10)
    #expect(pixels[edge + 2] > 150)
  }

  @Test
  func `compositeMask preserves R when 32BGRA CVPixelBuffer has zero alpha`() throws {
    let buffer = try make32BGRAPixelBuffer(width: 2, height: 1) { x, _ in
      x == 0 ? (b: 0, g: 0, r: 255, a: 0) : (b: 0, g: 0, r: 0, a: 0)
    }
    let mask = try MPImage(pixelBuffer: buffer)
    let background = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: 2, height: 1))

    let composited = try #require(
      utils.compositeMask(mask, style: .overlay, color: .rgba(0, 255, 0, 255), over: background)
    )
    let pixels = try readTopDownRGBA(from: try #require(utils.makeCGImage(from: composited)))
    #expect(pixels[1] > 245)
    #expect(pixels[5] < 10)
  }

  @Test
  func `compositeMask supports OneComponent32Float CVPixelBuffer and linear non-binary masks`()
    throws
  {
    let background = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: 2, height: 1))

    // Reference: binary mask (255) composited at 0.5 linear opacity over black (~188 in sRGB).
    let refMask = try MPImage(rgbaData: [255, 0, 0, 255, 0, 0, 0, 255], width: 2, height: 1)
    let refImage = try #require(
      utils.compositeMask(
        refMask, style: .overlay, color: .rgba(0, 255, 0, 255), over: background, opacity: 0.5))
    let refPixels = try readTopDownRGBA(from: try #require(utils.makeCGImage(from: refImage)))
    let expectedHalfGreen = Int(refPixels[1])
    #expect(expectedHalfGreen > 170)

    // 1. OneComponent32Float CVPixelBuffer (InteractiveSegmenter output) with 0.5 and 0.0.
    let floatBuffer = try makeOneComponent32FloatPixelBuffer(
      values: [0.5, 0.0], width: 2, height: 1)
    let floatMask = try MPImage(pixelBuffer: floatBuffer)
    let floatComposited = try #require(
      utils.compositeMask(
        floatMask, style: .overlay, color: .rgba(0, 255, 0, 255), over: background))
    let floatPixels = try readTopDownRGBA(
      from: try #require(utils.makeCGImage(from: floatComposited)))
    #expect(abs(Int(floatPixels[1]) - expectedHalfGreen) <= 3)
    #expect(floatPixels[5] < 10)

    // 2. Non-binary 32BGRA CVPixelBuffer (R=128) stays linear rather than gamma-darkening to ~0.22.
    let halfBgraBuffer = try make32BGRAPixelBuffer(width: 2, height: 1) { x, _ in
      x == 0 ? (b: 0, g: 0, r: 128, a: 255) : (b: 0, g: 0, r: 0, a: 255)
    }
    let halfBgraMask = try MPImage(pixelBuffer: halfBgraBuffer)
    let halfBgraComposited = try #require(
      utils.compositeMask(
        halfBgraMask, style: .overlay, color: .rgba(0, 255, 0, 255), over: background))
    let halfBgraPixels = try readTopDownRGBA(
      from: try #require(utils.makeCGImage(from: halfBgraComposited)))
    #expect(abs(Int(halfBgraPixels[1]) - expectedHalfGreen) <= 3)
    #expect(halfBgraPixels[5] < 10)

    // 3. Non-binary rgbaData (R=128) stays linear as well.
    let halfRgbaMask = try MPImage(rgbaData: [128, 0, 0, 255, 0, 0, 0, 255], width: 2, height: 1)
    let halfRgbaComposited = try #require(
      utils.compositeMask(
        halfRgbaMask, style: .overlay, color: .rgba(0, 255, 0, 255), over: background))
    let halfRgbaPixels = try readTopDownRGBA(
      from: try #require(utils.makeCGImage(from: halfRgbaComposited)))
    #expect(abs(Int(halfRgbaPixels[1]) - expectedHalfGreen) <= 3)
    #expect(halfRgbaPixels[5] < 10)
  }

  @Test
  func `compositeMask accepts CGImage-backed mask and applies orientation`() throws {
    // 2x1 CGImage with left pixel foreground (R=255) and right pixel background (R=0).
    let rawBytes: [UInt8] = [255, 0, 0, 255, 0, 0, 0, 255]
    let provider = try #require(CGDataProvider(data: Data(rawBytes) as CFData))
    let cgMask = try #require(
      CGImage(
        width: 2,
        height: 1,
        bitsPerComponent: 8,
        bitsPerPixel: 32,
        bytesPerRow: 8,
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGBitmapInfo(
          rawValue: CGImageAlphaInfo.last.rawValue | CGBitmapInfo.byteOrder32Big.rawValue),
        provider: provider,
        decode: nil,
        shouldInterpolate: false,
        intent: .defaultIntent
      )
    )
    let background = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: 2, height: 1))

    // `.up`: left pixel is green, right pixel is black.
    let upMask = try MPImage(cgImage: cgMask, orientation: .up)
    let upComposited = try #require(
      utils.compositeMask(upMask, style: .overlay, color: .rgba(0, 255, 0), over: background))
    let upPixels = try readTopDownRGBA(from: try #require(utils.makeCGImage(from: upComposited)))
    #expect(upPixels[1] > 245)
    #expect(upPixels[5] < 10)

    // `.upMirrored`: flipped horizontally so right pixel is green, left pixel is black.
    let mirroredMask = try MPImage(cgImage: cgMask, orientation: .upMirrored)
    let mirroredComposited = try #require(
      utils.compositeMask(mirroredMask, style: .overlay, color: .rgba(0, 255, 0), over: background))
    let mirroredPixels = try readTopDownRGBA(
      from: try #require(utils.makeCGImage(from: mirroredComposited)))
    #expect(mirroredPixels[1] < 10)
    #expect(mirroredPixels[5] > 245)

    // Non-premultiplied CGImage (.last) with R=255 and A=0 preserves foreground R.
    let zeroAlphaBytes: [UInt8] = [255, 0, 0, 0, 0, 0, 0, 0]
    let zeroAlphaProvider = try #require(CGDataProvider(data: Data(zeroAlphaBytes) as CFData))
    let zeroAlphaCG = try #require(
      CGImage(
        width: 2,
        height: 1,
        bitsPerComponent: 8,
        bitsPerPixel: 32,
        bytesPerRow: 8,
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGBitmapInfo(
          rawValue: CGImageAlphaInfo.last.rawValue | CGBitmapInfo.byteOrder32Big.rawValue),
        provider: zeroAlphaProvider,
        decode: nil,
        shouldInterpolate: false,
        intent: .defaultIntent
      )
    )
    let zeroAlphaMask = try MPImage(cgImage: zeroAlphaCG)
    let zeroAlphaComposited = try #require(
      utils.compositeMask(
        zeroAlphaMask, style: .overlay, color: .rgba(0, 255, 0), over: background))
    let zeroAlphaPixels = try readTopDownRGBA(
      from: try #require(utils.makeCGImage(from: zeroAlphaComposited)))
    #expect(zeroAlphaPixels[1] > 245)
    #expect(zeroAlphaPixels[5] < 10)
  }

  @Test
  func `compositeMask supports floatData, sampleBuffer, 90-degree orientation, and small extents`()
    throws
  {
    // 1. MPImage(floatData:) preserves top-down layout (top-left=1.0, bottom-right=0.5).
    let floatMask = try MPImage(floatData: [1.0, 0.0, 0.0, 0.5], width: 2, height: 2)
    let bg2x2 = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: 2, height: 2))
    let floatOut = try #require(
      utils.compositeMask(floatMask, style: .overlay, color: .rgba(0, 255, 0), over: bg2x2))
    let floatPixels = try readTopDownRGBA(from: try #require(utils.makeCGImage(from: floatOut)))
    #expect(floatPixels[1] > 245)  // (0, 0)
    #expect(floatPixels[5] < 10)  // (1, 0)
    #expect(floatPixels[9] < 10)  // (0, 1)
    #expect(floatPixels[13] > 170)  // (1, 1) linear 0.5 -> ~188 sRGB
    #expect(floatPixels[13] < 205)
    #expect(
      utils.makeCIImage(fromOverlayMask: floatMask)?.extent
        == CGRect(x: 0, y: 0, width: 2, height: 2))

    // 2. MPImage(sampleBuffer:) unwraps underlying CVPixelBuffer.
    let cvBuf = try make32BGRAPixelBuffer(width: 2, height: 1) { x, _ in
      x == 0 ? (b: 0, g: 0, r: 255, a: 0) : (b: 0, g: 0, r: 0, a: 0)
    }
    var formatDesc: CMVideoFormatDescription?
    #expect(
      CMVideoFormatDescriptionCreateForImageBuffer(
        allocator: kCFAllocatorDefault, imageBuffer: cvBuf, formatDescriptionOut: &formatDesc)
        == noErr)
    var timing = CMSampleTimingInfo(
      duration: .invalid, presentationTimeStamp: .zero, decodeTimeStamp: .invalid)
    var sampleBufferOut: CMSampleBuffer?
    #expect(
      CMSampleBufferCreateReadyWithImageBuffer(
        allocator: kCFAllocatorDefault,
        imageBuffer: cvBuf,
        formatDescription: try #require(formatDesc),
        sampleTiming: &timing,
        sampleBufferOut: &sampleBufferOut) == noErr)
    let sbMask = try MPImage(sampleBuffer: try #require(sampleBufferOut))
    let bg2x1 = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: 2, height: 1))
    let sbOut = try #require(
      utils.compositeMask(sbMask, style: .overlay, color: .rgba(0, 255, 0), over: bg2x1))
    let sbPixels = try readTopDownRGBA(from: try #require(utils.makeCGImage(from: sbOut)))
    #expect(sbPixels[1] > 245)
    #expect(sbPixels[5] < 10)

    // 3. 90-degree orientation (.right) on non-square 4x2 mask swaps dimensions to 2x4 and
    // rotates top-left foreground pixel (0, 0) to top-right (1, 0).
    var nonSquare = [Float](repeating: 0.0, count: 8)
    nonSquare[0] = 1.0
    let nonSquareBuf = try makeOneComponent32FloatPixelBuffer(
      values: nonSquare, width: 4, height: 2)
    let rotatedMask = try MPImage(pixelBuffer: nonSquareBuf, orientation: .right)
    let rotatedCI = try #require(utils.makeCIImage(fromOverlayMask: rotatedMask))
    #expect(rotatedCI.extent == CGRect(x: 0, y: 0, width: 2, height: 4))
    let bg2x4 = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: 2, height: 4))
    let rotatedOut = try #require(
      utils.compositeMask(rotatedMask, style: .overlay, color: .rgba(0, 255, 0), over: bg2x4))
    let rotatedPixels = try readTopDownRGBA(from: try #require(utils.makeCGImage(from: rotatedOut)))
    #expect(rotatedPixels[1] < 10)  // (0, 0)
    #expect(rotatedPixels[5] > 245)  // (1, 0)

    // 4. Small extent (< 16x16) exercises the non-downsampled CIGaussianBlur branch.
    let smallSize = 10
    var smallRgba = [UInt8](repeating: 0, count: smallSize * smallSize * 4)
    for y in 3...6 {
      for x in 3...6 {
        let offset = (y * smallSize + x) * 4
        smallRgba[offset] = 255
        smallRgba[offset + 3] = 255
      }
    }
    let smallMask = try MPImage(rgbaData: smallRgba, width: smallSize, height: smallSize)
    let smallBg = CIImage(color: .black).cropped(
      to: CGRect(x: 0, y: 0, width: smallSize, height: smallSize))
    let smallOut = try #require(
      utils.compositeMask(
        smallMask, style: .outline, color: .rgba(0, 255, 0), over: smallBg, blurRadius: 1.5))
    let smallPixels = try readTopDownRGBA(from: try #require(utils.makeCGImage(from: smallOut)))
    #expect(smallPixels[(0 * smallSize + 0) * 4 + 1] < 10)
    #expect(smallPixels[(5 * smallSize + 3) * 4 + 1] > 100)
  }

  @Test
  func `makeCIImage preserves Display P3 attachment and skips RGB color space for float buffers`()
    throws
  {
    let p3Buffer = try make32BGRAPixelBuffer(width: 2, height: 2) { _, _ in (0, 0, 255, 255) }
    let p3Space = try #require(CGColorSpace(name: CGColorSpace.displayP3))
    CVBufferSetAttachment(p3Buffer, kCVImageBufferCGColorSpaceKey, p3Space, .shouldPropagate)
    let p3Image = try #require(
      utils.makeCIImage(fromOverlayMask: try MPImage(pixelBuffer: p3Buffer)))
    #expect(p3Image.colorSpace?.name == CGColorSpace.displayP3)

    let floatBuf = try makeOneComponent32FloatPixelBuffer(values: [1.0], width: 1, height: 1)
    let floatImage = try #require(
      utils.makeCIImage(fromOverlayMask: try MPImage(pixelBuffer: floatBuf)))
    #expect(floatImage.colorSpace == nil)
  }

  @Test
  func
    `renderCategoryMask and renderConfidenceMask support standalone output and background colors`()
    throws
  {
    let categories: [UInt8] = [0, 1]
    let catMask = try categories.withUnsafeBufferPointer { ptr in
      MPMask(uint8Data: try #require(ptr.baseAddress), width: 2, height: 1)
    }
    let standaloneCat = try #require(
      utils.renderCategoryMask(
        catMask,
        colorMap: [1: .rgba(0, 255, 0, 255)],
        backgroundColor: .rgba(0, 0, 255, 255),
        over: nil
      )
    )
    let catPixels = try readTopDownRGBA(from: try #require(utils.makeCGImage(from: standaloneCat)))
    #expect(catPixels[2] > 245)  // pixel 0: blue backgroundColor
    #expect(catPixels[5] > 245)  // pixel 1: green category 1

    let confidences: [Float] = [0.0, 1.0]
    let confMask = try confidences.withUnsafeBufferPointer { ptr in
      MPMask(float32Data: try #require(ptr.baseAddress), width: 2, height: 1)
    }
    let standaloneConf = try #require(
      utils.renderConfidenceMask(
        confMask,
        overlayColor: .rgba(255, 0, 0, 255),
        backgroundColor: .rgba(0, 0, 255, 255),
        over: nil
      )
    )
    let confPixels = try readTopDownRGBA(
      from: try #require(utils.makeCGImage(from: standaloneConf)))
    #expect(confPixels[2] > 245)  // pixel 0: blue backgroundColor
    #expect(confPixels[4] > 245)  // pixel 1: red overlayColor
  }

  @Test
  func `drawLandmarks, drawConnectors, and drawBoundingBox filter visibility, skip OOB, and fill`()
    throws
  {
    let width = 20
    let height = 20
    var bytes = [UInt8](repeating: 0, count: width * height * 4)
    let context = try #require(
      CGContext(
        data: &bytes,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: width * 4,
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
      )
    )
    context.translateBy(x: 0, y: CGFloat(height))
    context.scaleBy(x: 1, y: -1)

    let size = CGSize(width: width, height: height)
    let landmarks = [
      NormalizedLandmark(x: 0.25, y: 0.5, z: 0, visibility: 0.9, presence: 0.9),
      NormalizedLandmark(x: 0.75, y: 0.5, z: 0, visibility: 0.2, presence: 0.9),
      NormalizedLandmark(x: 0.5, y: 0.25, z: 0, visibility: 0.9, presence: 0.2),
    ]
    // Out-of-bounds and low-visibility/presence connections are skipped safely.
    utils.drawConnectors(
      landmarks,
      connections: [
        Connection(start: -1, end: 0),
        Connection(start: 0, end: 99),
        Connection(start: 0, end: 1),
        Connection(start: 0, end: 2),
      ],
      in: context,
      imageSize: size,
      spec: DrawingSpec(color: .rgba(255, 0, 0), lineWidth: 2),
      minVisibility: 0.5,
      minPresence: 0.5
    )
    #expect(bytes.allSatisfy { $0 == 0 })

    // Only landmark 0 passes filters; fillColor + stroke both render.
    utils.drawLandmarks(
      landmarks,
      in: context,
      imageSize: size,
      spec: DrawingSpec(
        color: .rgba(255, 0, 0), lineWidth: 2, radius: 3, fillColor: .rgba(0, 255, 0)),
      minVisibility: 0.5,
      minPresence: 0.5
    )
    let lm0 = (10 * width + 5) * 4
    let lm0Edge = (10 * width + 8) * 4
    let lm1 = (10 * width + 15) * 4
    let lm2 = (5 * width + 10) * 4
    #expect(bytes[lm0 + 1] > 200)
    #expect(bytes[lm0Edge] > 100)
    #expect(bytes[lm1] == 0)
    #expect(bytes[lm1 + 1] == 0)
    #expect(bytes[lm2] == 0)
    #expect(bytes[lm2 + 1] == 0)

    // Fill-only bounding box (lineWidth == 0).
    utils.drawBoundingBox(
      CGRect(x: 12, y: 12, width: 6, height: 6),
      in: context,
      spec: DrawingSpec(color: .rgba(255, 0, 0), lineWidth: 0, fillColor: .rgba(0, 0, 255))
    )
    let boxCenter = (15 * width + 15) * 4
    #expect(bytes[boxCenter + 2] > 245)
    #expect(bytes[boxCenter] < 10)
  }

  @Test
  func `render writes CIImage directly into destination CVPixelBuffer`() throws {
    let dest = try make32BGRAPixelBuffer(width: 2, height: 1) { _, _ in (0, 0, 0, 0) }
    let solidBlue = CIImage(color: .blue).cropped(to: CGRect(x: 0, y: 0, width: 2, height: 1))
    utils.render(solidBlue, to: dest)

    CVPixelBufferLockBaseAddress(dest, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(dest, .readOnly) }
    let base = try #require(CVPixelBufferGetBaseAddress(dest)).assumingMemoryBound(to: UInt8.self)
    // 32BGRA layout: B, G, R, A.
    #expect(base[0] > 245)
    #expect(base[1] < 10)
    #expect(base[2] < 10)
    #expect(base[3] > 245)
  }

  @Test
  func `drawConnectors with non-positive lineWidth draws nothing`() throws {
    let width = 20
    let height = 20
    var bytes = [UInt8](repeating: 0, count: width * height * 4)
    let context = try #require(
      CGContext(
        data: &bytes,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: width * 4,
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
      )
    )
    let landmarks = [
      NormalizedLandmark(x: 0.25, y: 0.5, z: 0, visibility: 1, presence: 1),
      NormalizedLandmark(x: 0.75, y: 0.5, z: 0, visibility: 1, presence: 1),
    ]
    for lineWidth in [CGFloat(0), CGFloat(-2), CGFloat.nan] {
      utils.drawConnectors(
        landmarks,
        connections: [Connection(start: 0, end: 1)],
        in: context,
        imageSize: CGSize(width: width, height: height),
        spec: DrawingSpec(color: .rgba(255, 0, 0), lineWidth: lineWidth)
      )
    }
    #expect(bytes.allSatisfy { $0 == 0 })
  }

  @Test
  func `compositeMask ignores zero alpha in rgbaData foreground masks`() throws {
    let background = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: 2, height: 1))
    // R=255 foreground with A=0 (e.g., packed mask) next to R=0 background.
    let rgba: [UInt8] = [255, 0, 0, 0, 0, 0, 0, 0]
    let mask = try MPImage(rgbaData: rgba, width: 2, height: 1)

    let composited = try #require(
      utils.compositeMask(mask, style: .overlay, color: .rgba(0, 255, 0, 255), over: background)
    )
    let pixels = try readTopDownRGBA(from: try #require(utils.makeCGImage(from: composited)))
    #expect(pixels[1] > 245)
    #expect(pixels[5] < 10)
  }

  @Test
  func `NaN DrawingColor components clamp safely without crashing`() throws {
    let nanColor = DrawingColor(red: .nan, green: .nan, blue: .nan, alpha: .nan)
    let background = CIImage(color: .red).cropped(to: CGRect(x: 0, y: 0, width: 1, height: 1))

    let categories: [UInt8] = [1]
    let categoryMask = try categories.withUnsafeBufferPointer { ptr in
      MPMask(uint8Data: try #require(ptr.baseAddress), width: 1, height: 1)
    }
    let categoryRendered = try #require(
      utils.renderCategoryMask(categoryMask, colorMap: [1: nanColor], over: background)
    )
    let categoryPixels = try readTopDownRGBA(
      from: try #require(utils.makeCGImage(from: categoryRendered)))
    #expect(categoryPixels[0] > 245)

    let overlayMask = try MPImage(rgbaData: [255, 0, 0, 255], width: 1, height: 1)
    let composited = try #require(
      utils.compositeMask(overlayMask, style: .overlay, color: nanColor, over: background)
    )
    let compositedPixels = try readTopDownRGBA(
      from: try #require(utils.makeCGImage(from: composited)))
    #expect(compositedPixels[0] > 245)
    #expect(compositedPixels[1] < 10)

    let nanRgbOpaque = DrawingColor(red: .nan, green: 2.0, blue: -1.0, alpha: 1.0)
    let cgComponents = try #require(nanRgbOpaque.cgColor.components)
    #expect(cgComponents[0] == 0.0)
    #expect(cgComponents[1] == 1.0)
    #expect(cgComponents[2] == 0.0)
    #expect(cgComponents[3] == 1.0)

    let clampedComposited = try #require(
      utils.compositeMask(overlayMask, style: .overlay, color: nanRgbOpaque, over: background)
    )
    let clampedPixels = try readTopDownRGBA(
      from: try #require(utils.makeCGImage(from: clampedComposited)))
    #expect(clampedPixels[0] < 10)
    #expect(clampedPixels[1] > 245)
    #expect(clampedPixels[2] < 10)
  }

  @Test
  func `drawLandmarks with non-positive or NaN radius draws nothing`() throws {
    let width = 20
    let height = 20
    var bytes = [UInt8](repeating: 0, count: width * height * 4)
    let context = try #require(
      CGContext(
        data: &bytes,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: width * 4,
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
      )
    )
    let landmarks = [NormalizedLandmark(x: 0.5, y: 0.5, z: 0, visibility: 1, presence: 1)]
    for radius in [CGFloat(0), CGFloat(-3), CGFloat.nan] {
      utils.drawLandmarks(
        landmarks,
        in: context,
        imageSize: CGSize(width: width, height: height),
        spec: DrawingSpec(color: .rgba(0, 255, 0), lineWidth: 0, radius: radius)
      )
    }
    #expect(bytes.allSatisfy { $0 == 0 })
  }

  @Test
  func
    `mask compositing matches finite background extent and handles infinite or empty backgrounds`()
    throws
  {
    // 3x3 solid red mask over a non-integer-multiple, offset background extent.
    let overlayRgba: [UInt8] = Array(repeating: [255, 0, 0, 255], count: 9).flatMap { $0 }
    let overlayMask = try MPImage(rgbaData: overlayRgba, width: 3, height: 3)
    let categories = [UInt8](repeating: 1, count: 9)
    let categoryMask = try categories.withUnsafeBufferPointer { ptr in
      MPMask(uint8Data: try #require(ptr.baseAddress), width: 3, height: 3)
    }
    let confidences = [Float](repeating: 1.0, count: 9)
    let confidenceMask = try confidences.withUnsafeBufferPointer { ptr in
      MPMask(float32Data: try #require(ptr.baseAddress), width: 3, height: 3)
    }

    for targetExtent in [
      CGRect(x: 0, y: 0, width: 10, height: 7),
      CGRect(x: 3, y: 5, width: 10, height: 7),
    ] {
      let background = CIImage(color: .black).cropped(to: targetExtent)
      let overlay = try #require(utils.compositeOverlayMask(overlayMask, over: background))
      let category = try #require(
        utils.renderCategoryMask(
          categoryMask, colorMap: [1: .rgba(255, 0, 0)], over: background))
      let confidence = try #require(
        utils.renderConfidenceMask(
          confidenceMask, overlayColor: .rgba(255, 0, 0), over: background))
      #expect(overlay.extent == targetExtent)
      #expect(category.extent == targetExtent)
      #expect(confidence.extent == targetExtent)
      // Clamping before scaling prevents border pixels from blending with out-of-bounds black.
      for composited in [overlay, category, confidence] {
        let pixels = try readTopDownRGBA(from: try #require(utils.makeCGImage(from: composited)))
        let lastOffset = (7 * 10 - 1) * 4
        #expect(pixels[0] > 245)
        #expect(pixels[1] < 10)
        #expect(pixels[3] > 245)
        #expect(pixels[lastOffset] > 245)
        #expect(pixels[lastOffset + 1] < 10)
        #expect(pixels[lastOffset + 3] > 245)
      }
    }

    // Half-res blur 2x upscale in compositeMask also preserves solid border pixels.
    let blurUpscaleBg = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: 20, height: 14))
    let softUpscaled = try #require(
      utils.compositeMask(
        overlayMask, style: .softOverlay, color: .rgba(255, 0, 0), over: blurUpscaleBg))
    let softPixels = try readTopDownRGBA(from: try #require(utils.makeCGImage(from: softUpscaled)))
    #expect(softPixels[0] > 245)
    #expect(softPixels[1] < 10)
    #expect(softPixels[(14 * 20 - 1) * 4] > 245)

    // Infinite background skips scaling and preserves unscaled mask pixels without inf/NaN.
    let infiniteBg = CIImage(color: .black)
    let sampleRect = CGRect(x: 0, y: 0, width: 3, height: 3)
    for image in [
      try #require(utils.compositeOverlayMask(overlayMask, over: infiniteBg)),
      try #require(
        utils.compositeMask(
          overlayMask, style: .overlay, color: .rgba(255, 0, 0), over: infiniteBg)),
      try #require(
        utils.renderCategoryMask(categoryMask, colorMap: [1: .rgba(255, 0, 0)], over: infiniteBg)),
      try #require(
        utils.renderConfidenceMask(
          confidenceMask, overlayColor: .rgba(255, 0, 0), over: infiniteBg)),
    ] {
      #expect(image.extent.isInfinite)
      let cgImage = try #require(utils.makeCGImage(from: image.cropped(to: sampleRect)))
      let pixels = try readTopDownRGBA(from: cgImage)
      #expect(pixels[0] > 245)
      #expect(pixels[1] < 10)
    }

    // Empty backgrounds skip scaling and remain empty without producing inf/NaN transforms.
    for emptyBg in [CIImage.empty(), CIImage(color: .black).cropped(to: .zero)] {
      let emptyOverlay = try #require(utils.compositeOverlayMask(overlayMask, over: emptyBg))
      let emptyMask = try #require(
        utils.compositeMask(
          overlayMask, style: .outline, color: .rgba(255, 0, 0), over: emptyBg))
      let emptyCategory = try #require(
        utils.renderCategoryMask(categoryMask, colorMap: [1: .rgba(255, 0, 0)], over: emptyBg))
      let emptyConfidence = try #require(
        utils.renderConfidenceMask(
          confidenceMask, overlayColor: .rgba(255, 0, 0), over: emptyBg))
      #expect(emptyOverlay.extent.isEmpty)
      #expect(emptyMask.extent.isEmpty)
      #expect(emptyCategory.extent.isEmpty)
      #expect(emptyConfidence.extent.isEmpty)
    }

    // Non-finite blurRadius clamps safely without crashing or producing NaN pixels.
    let outlineBg = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: 32, height: 32))
    let infBlur = try #require(
      utils.compositeMask(
        overlayMask,
        style: .outline,
        color: .rgba(66, 133, 244),
        over: outlineBg,
        blurRadius: .infinity
      )
    )
    #expect(infBlur.extent == outlineBg.extent)
    #expect(utils.makeCGImage(from: infBlur) != nil)
  }

  private func make32BGRAPixelBuffer(
    width: Int,
    height: Int,
    fill: (Int, Int) -> (b: UInt8, g: UInt8, r: UInt8, a: UInt8),
    sourceLocation: SourceLocation = #_sourceLocation
  ) throws -> CVPixelBuffer {
    var pixelBuffer: CVPixelBuffer?
    let status = CVPixelBufferCreate(
      kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA, nil, &pixelBuffer)
    #expect(status == kCVReturnSuccess, sourceLocation: sourceLocation)
    let buffer = try #require(pixelBuffer, sourceLocation: sourceLocation)
    CVPixelBufferLockBaseAddress(buffer, [])
    defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
    let base = try #require(CVPixelBufferGetBaseAddress(buffer), sourceLocation: sourceLocation)
      .assumingMemoryBound(to: UInt8.self)
    let stride = CVPixelBufferGetBytesPerRow(buffer)
    for y in 0..<height {
      for x in 0..<width {
        let offset = y * stride + x * 4
        let px = fill(x, y)
        base[offset] = px.b
        base[offset + 1] = px.g
        base[offset + 2] = px.r
        base[offset + 3] = px.a
      }
    }
    return buffer
  }

  private func makeOneComponent32FloatPixelBuffer(
    values: [Float],
    width: Int,
    height: Int,
    sourceLocation: SourceLocation = #_sourceLocation
  ) throws -> CVPixelBuffer {
    var pixelBuffer: CVPixelBuffer?
    let status = CVPixelBufferCreate(
      kCFAllocatorDefault,
      width,
      height,
      kCVPixelFormatType_OneComponent32Float,
      nil,
      &pixelBuffer
    )
    #expect(status == kCVReturnSuccess, sourceLocation: sourceLocation)
    let buffer = try #require(pixelBuffer, sourceLocation: sourceLocation)
    CVPixelBufferLockBaseAddress(buffer, [])
    defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
    let base = try #require(CVPixelBufferGetBaseAddress(buffer), sourceLocation: sourceLocation)
    let stride = CVPixelBufferGetBytesPerRow(buffer)
    for y in 0..<height {
      let rowPtr = base.advanced(by: y * stride).assumingMemoryBound(to: Float.self)
      for x in 0..<width {
        rowPtr[x] = values[y * width + x]
      }
    }
    return buffer
  }

  private func readTopDownRGBA(
    from cgImage: CGImage,
    sourceLocation: SourceLocation = #_sourceLocation
  ) throws -> [UInt8] {
    let width = cgImage.width
    let height = cgImage.height
    var bytes = [UInt8](repeating: 0, count: width * height * 4)
    let context = try #require(
      CGContext(
        data: &bytes,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: width * 4,
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
      ),
      sourceLocation: sourceLocation
    )
    context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
    return bytes
  }
}
