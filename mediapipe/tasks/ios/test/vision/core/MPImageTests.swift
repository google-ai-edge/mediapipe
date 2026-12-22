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
import CoreMedia
import CoreVideo
import MediaPipeTasksCore
import MediaPipeTasksVisionCore
import MediaPipeTasksVisionTestUtils
import Testing
import third_party_mediapipe_tasks_c_core_mp_status
import third_party_mediapipe_tasks_c_vision_core_image

#if canImport(UIKit)
  import UIKit
#elseif canImport(AppKit)
  import AppKit
#endif

struct MPImageTests {
  @Test
  func `MPImage bridges RGBA pixel data to MpImagePtr and round-trips`() throws {
    let rgbaBytes: [UInt8] = [255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255]
    let image = try MPImage(rgbaData: rgbaBytes, width: 2, height: 2)
    #expect(image.width == 2 && image.height == 2 && image.imageSourceType == .image)
    #expect(image.rgbaData == rgbaBytes && image.floatData == nil)

    try image.withCImage { cImage in
      #expect(MpImageGetWidth(cImage) == 2 && MpImageGetHeight(cImage) == 2)
      #expect(MpImageGetChannels(cImage) == 4 && MpImageGetFormat(cImage) == kMpImageFormatSrgba)
      #expect(!MpImageUsesGpu(cImage))

      var dataPtr: UnsafePointer<UInt8>?
      try MpStatus.check(defaultMessage: "Failed to read RGBA data.") { errorMessage in
        MpImageDataUint8(cImage, &dataPtr, &errorMessage)
      }
      let extracted = Array(UnsafeBufferPointer(start: try #require(dataPtr), count: 16))
      #expect(extracted == rgbaBytes)
    }
  }

  @Test
  func `MPImage bridges Float32 pixel data to MpImagePtr and round-trips`() throws {
    let floats: [Float] = [0.1, 0.25, 0.75, 0.9]
    let image = try MPImage(floatData: floats, width: 2, height: 2)
    #expect(image.width == 2 && image.height == 2 && image.floatData == floats)
    #expect(image.rgbaData == nil)

    try image.withCImage { cImage in
      #expect(MpImageGetWidth(cImage) == 2 && MpImageGetHeight(cImage) == 2)
      #expect(MpImageGetChannels(cImage) == 1 && MpImageGetFormat(cImage) == kMpImageFormatVec32F1)

      var dataPtr: UnsafePointer<Float>?
      try MpStatus.check(defaultMessage: "Failed to read Float32 data.") { errorMessage in
        MpImageDataFloat32(cImage, &dataPtr, &errorMessage)
      }
      let extracted = Array(UnsafeBufferPointer(start: try #require(dataPtr), count: 4))
      #expect(extracted == floats)
    }
  }

  @Test
  func `MPImage rejects mismatched buffer counts and integer overflow dimensions`() {
    #expect(throws: TasksError.self) { _ = try MPImage(rgbaData: [0], width: 2, height: 2) }
    #expect(throws: TasksError.self) { _ = try MPImage(rgbaData: [], width: Int.max, height: 2) }
    #expect(throws: TasksError.self) { _ = try MPImage(floatData: [1.0], width: 2, height: 2) }
    #expect(throws: TasksError.self) { _ = try MPImage(floatData: [], width: Int.max, height: 2) }
  }

  @Test
  func `MPImage converts CGImage to MpImagePtr and preserves orientation`() throws {
    let cgImage = try TestImageLoader.makeSolidCGImage(width: 4, height: 3)
    let mpImage = try MPImage(cgImage: cgImage, orientation: .right)
    #expect(mpImage.width == 4 && mpImage.height == 3 && mpImage.orientation == .right)
    #expect(mpImage.imageSourceType == .image)
    let extractedCGImage = try #require(mpImage.cgImage)
    #expect(extractedCGImage.width == 4 && extractedCGImage.height == 3)
    #expect(mpImage.rgbaData == nil && mpImage.floatData == nil)
    #expect(mpImage.pixelBuffer == nil && mpImage.sampleBuffer == nil)

    try mpImage.withCImage { cImage in
      #expect(MpImageGetWidth(cImage) == 4 && MpImageGetHeight(cImage) == 3)
      #expect(MpImageGetFormat(cImage) == kMpImageFormatSrgba)
      var dataPtr: UnsafePointer<UInt8>?
      try MpStatus.check(defaultMessage: "Failed to read RGBA data.") { errorMessage in
        MpImageDataUint8(cImage, &dataPtr, &errorMessage)
      }
      let firstPixel = Array(UnsafeBufferPointer(start: try #require(dataPtr), count: 4))
      #expect(firstPixel == [255, 0, 0, 255])
    }
  }

  #if canImport(UIKit)
    @Test
    func `MPImage converts UIImage to MpImagePtr`() throws {
      let rendererFormat = UIGraphicsImageRendererFormat()
      rendererFormat.scale = 1.0
      let renderer = UIGraphicsImageRenderer(
        size: CGSize(width: 4, height: 3), format: rendererFormat)
      let uiImage = renderer.image { context in
        UIColor.red.setFill()
        context.fill(CGRect(x: 0, y: 0, width: 4, height: 3))
      }

      let mpImage = try MPImage(uiImage: uiImage, orientation: .right)
      #expect(mpImage.width == 4 && mpImage.height == 3 && mpImage.orientation == .right)
      #expect(mpImage.imageSourceType == .image && mpImage.image != nil && mpImage.cgImage != nil)

      try mpImage.withCImage { cImage in
        #expect(MpImageGetWidth(cImage) == 4 && MpImageGetHeight(cImage) == 3)
        #expect(MpImageGetFormat(cImage) == kMpImageFormatSrgba)
      }

      #expect(throws: TasksError.self) { _ = try MPImage(uiImage: UIImage()) }
    }
  #endif

  #if canImport(AppKit) && !targetEnvironment(macCatalyst)
    @Test
    func `MPImage converts NSImage to MpImagePtr`() throws {
      let cgImage = try TestImageLoader.makeSolidCGImage(width: 4, height: 3)
      let nsImage = NSImage(cgImage: cgImage, size: NSSize(width: 4, height: 3))

      let mpImage = try MPImage(nsImage: nsImage, orientation: .right)
      #expect(mpImage.width == 4 && mpImage.height == 3 && mpImage.orientation == .right)
      #expect(mpImage.imageSourceType == .image)
      #expect(mpImage.image === nsImage)
      #expect(mpImage.cgImage != nil)

      try mpImage.withCImage { cImage in
        #expect(MpImageGetWidth(cImage) == 4 && MpImageGetHeight(cImage) == 3)
        #expect(MpImageGetFormat(cImage) == kMpImageFormatSrgba)
        var dataPtr: UnsafePointer<UInt8>?
        try MpStatus.check(defaultMessage: "Failed to read RGBA data.") { errorMessage in
          MpImageDataUint8(cImage, &dataPtr, &errorMessage)
        }
        let firstPixel = Array(UnsafeBufferPointer(start: try #require(dataPtr), count: 4))
        #expect(firstPixel == [255, 0, 0, 255])
      }
    }

    @Test
    func `MPImage uses pixel dimensions for Retina 2x NSImage`() throws {
      let bitmapRep = try #require(
        NSBitmapImageRep(
          bitmapDataPlanes: nil,
          pixelsWide: 20,
          pixelsHigh: 10,
          bitsPerSample: 8,
          samplesPerPixel: 4,
          hasAlpha: true,
          isPlanar: false,
          colorSpaceName: .deviceRGB,
          bytesPerRow: 0,
          bitsPerPixel: 0
        )
      )
      let retinaImage = NSImage(size: NSSize(width: 10, height: 5))
      retinaImage.addRepresentation(bitmapRep)

      let mpImage = try MPImage(nsImage: retinaImage)
      #expect(mpImage.width == 20 && mpImage.height == 10)
      #expect(mpImage.image === retinaImage)
      #expect(mpImage.cgImage?.width == 20 && mpImage.cgImage?.height == 10)

      try mpImage.withCImage { cImage in
        #expect(MpImageGetWidth(cImage) == 20 && MpImageGetHeight(cImage) == 10)
        #expect(MpImageGetFormat(cImage) == kMpImageFormatSrgba)
      }
    }

    @Test
    func `MPImage rejects empty unbacked NSImage`() throws {
      let error = try #require(throws: TasksError.self) {
        _ = try MPImage(nsImage: NSImage(size: .zero))
      }
      #expect(error.code == .invalidArgument)
    }
  #endif

  @Test
  func `MPImage converts BGRA CVPixelBuffer and CMSampleBuffer to MpImagePtr`() throws {
    var pixelBufferOut: CVPixelBuffer?
    let status = CVPixelBufferCreate(
      kCFAllocatorDefault, 4, 2, kCVPixelFormatType_32BGRA, nil, &pixelBufferOut)
    #expect(status == kCVReturnSuccess)
    let pbImage = try MPImage(pixelBuffer: try #require(pixelBufferOut))
    #expect(pbImage.width == 4 && pbImage.height == 2 && pbImage.imageSourceType == .pixelBuffer)
    #expect(
      pbImage.pixelBuffer != nil && pbImage.image == nil && pbImage.cgImage == nil
        && pbImage.sampleBuffer == nil)

    try pbImage.withCImage { cImage in
      #expect(MpImageGetWidth(cImage) == 4)
      #expect(MpImageGetHeight(cImage) == 2)
      #expect(MpImageGetFormat(cImage) == kMpImageFormatSrgba)
    }

    var floatBuffer: CVPixelBuffer?
    #expect(
      CVPixelBufferCreate(
        kCFAllocatorDefault, 2, 2, kCVPixelFormatType_OneComponent32Float, nil, &floatBuffer)
        == kCVReturnSuccess)
    try MPImage(pixelBuffer: try #require(floatBuffer)).withCImage { cImage in
      #expect(MpImageGetWidth(cImage) == 2 && MpImageGetHeight(cImage) == 2)
      #expect(MpImageGetFormat(cImage) == kMpImageFormatVec32F1)
    }

    let validPB = try #require(pixelBufferOut)

    var invalidBuffer: CVPixelBuffer?
    #expect(
      CVPixelBufferCreate(
        kCFAllocatorDefault, 2, 2, kCVPixelFormatType_16Gray, nil, &invalidBuffer) == 0)
    #expect(throws: TasksError.self) { _ = try MPImage(pixelBuffer: try #require(invalidBuffer)) }
    var formatDesc: CMVideoFormatDescription?
    #expect(
      CMVideoFormatDescriptionCreateForImageBuffer(
        allocator: kCFAllocatorDefault, imageBuffer: validPB, formatDescriptionOut: &formatDesc)
        == noErr)
    var timing = CMSampleTimingInfo(
      duration: .invalid, presentationTimeStamp: .zero, decodeTimeStamp: .invalid)
    var sampleBufferOut: CMSampleBuffer?
    #expect(
      CMSampleBufferCreateReadyWithImageBuffer(
        allocator: kCFAllocatorDefault, imageBuffer: validPB,
        formatDescription: try #require(formatDesc), sampleTiming: &timing,
        sampleBufferOut: &sampleBufferOut) == noErr)
    let sbImage = try MPImage(sampleBuffer: try #require(sampleBufferOut))
    #expect(sbImage.imageSourceType == .sampleBuffer && sbImage.sampleBuffer != nil)
    try sbImage.withCImage { cImage in
      #expect(MpImageGetWidth(cImage) == 4)
      #expect(MpImageGetHeight(cImage) == 2)
    }
  }

  @Test
  func `MpImageCreateFromCVPixelBuffer wraps IOSurface 32BGRA and rejects invalid buffers`() throws
  {
    let ioSurfaceAttrs: [CFString: Any] = [
      kCVPixelBufferIOSurfacePropertiesKey: [CFString: Any](),
      kCVPixelBufferMetalCompatibilityKey: true,
    ]
    var ioSurfacePBOut: CVPixelBuffer?
    #expect(
      CVPixelBufferCreate(
        kCFAllocatorDefault, 4, 2, kCVPixelFormatType_32BGRA, ioSurfaceAttrs as CFDictionary,
        &ioSurfacePBOut) == kCVReturnSuccess)
    let ioSurfacePB = try #require(ioSurfacePBOut)

    var cImageOut: MpImagePtr?
    try MpStatus.check(defaultMessage: "Failed to wrap IOSurface CVPixelBuffer.") { err in
      MpImageCreateFromCVPixelBuffer(
        Unmanaged.passUnretained(ioSurfacePB).toOpaque(), &cImageOut, &err)
    }
    let cImage = try #require(cImageOut)
    defer { MpImageFree(cImage) }
    #expect(MpImageUsesGpu(cImage))
    #expect(MpImageGetWidth(cImage) == 4)
    #expect(MpImageGetHeight(cImage) == 2)
    #expect(MpImageGetFormat(cImage) == kMpImageFormatSrgba)
    let retainedPtr = try #require(MpImageRetainCVPixelBuffer(cImage))
    let retained = Unmanaged<CVPixelBuffer>.fromOpaque(retainedPtr).takeRetainedValue()
    #expect(retained === ioSurfacePB)

    // Null output/input pointers, non-IOSurface buffers, and non-32BGRA formats are rejected.
    var rejected: MpImagePtr?
    #expect(MpImageCreateFromCVPixelBuffer(nil, &rejected, nil) == kMpInvalidArgument)
    #expect(rejected == nil)

    var nonIOSurfacePBOut: CVPixelBuffer?
    #expect(
      CVPixelBufferCreate(
        kCFAllocatorDefault, 4, 2, kCVPixelFormatType_32BGRA, nil, &nonIOSurfacePBOut)
        == kCVReturnSuccess)
    let nonIOSurfacePB = try #require(nonIOSurfacePBOut)
    #expect(
      MpImageCreateFromCVPixelBuffer(
        Unmanaged.passUnretained(nonIOSurfacePB).toOpaque(), &rejected, nil) == kMpInvalidArgument)
    #expect(rejected == nil)

    var floatPBOut: CVPixelBuffer?
    #expect(
      CVPixelBufferCreate(
        kCFAllocatorDefault, 4, 2, kCVPixelFormatType_OneComponent32Float,
        ioSurfaceAttrs as CFDictionary, &floatPBOut) == kCVReturnSuccess)
    let floatPB = try #require(floatPBOut)
    #expect(
      MpImageCreateFromCVPixelBuffer(
        Unmanaged.passUnretained(floatPB).toOpaque(), &rejected, nil) == kMpInvalidArgument)
    #expect(rejected == nil)

    // CPU-backed MpImage and nil return nil from MpImageRetainCVPixelBuffer.
    #expect(MpImageRetainCVPixelBuffer(nil) == nil)
    let cpuImage = try MPImage(
      rgbaData: [UInt8](repeating: 255, count: 4 * 2 * 4), width: 4, height: 2)
    try cpuImage.withCImage { cpuCImage in
      #expect(MpImageRetainCVPixelBuffer(cpuCImage) == nil)
    }
  }
}
