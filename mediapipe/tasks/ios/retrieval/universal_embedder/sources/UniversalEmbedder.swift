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

import AVFoundation
import CoreGraphics
import Foundation
import ImageIO
import os
internal import third_party_mediapipe_tasks_c_audio_core_common
internal import third_party_mediapipe_tasks_c_core_mp_status
package import third_party_mediapipe_tasks_c_retrieval_universal_embedder_universal_embedder
internal import third_party_mediapipe_tasks_c_vision_core_image

#if !MEDIAPIPE_SINGLE_MODULE
  @_exported import MediaPipeTasksAudioCore
  @_exported import MediaPipeTasksComponents
  @_exported import MediaPipeTasksCore
  @_exported import MediaPipeTasksVisionCore
#endif

/// Extracts multimodal embeddings from text, images, audio, or composite `TaskPart` sequences.
///
/// `@unchecked Sendable` is safe because `embedder` is immutable after initialization and all
/// native inference calls are serialized through `lock`.
public final class UniversalEmbedder: @unchecked Sendable {
  private let embedder: MpUniversalEmbedderPtr
  package let lock = NSLock()

  /// Underlying C handle exposed to `SemanticRetriever` within package `MediaPipeTasks`.
  package var cEmbedder: MpUniversalEmbedderPtr { embedder }

  /// Creates an embedder configured with `options`.
  public init(options: UniversalEmbedderOptions) throws {
    var created: MpUniversalEmbedderPtr?
    try options.withCOptions { cOptions in
      try MpStatus.check(defaultMessage: "Failed to create UniversalEmbedder.") { errorMsg in
        MpUniversalEmbedderCreate(&cOptions, &created, &errorMsg)
      }
    }
    guard let validEmbedder = created else {
      throw TasksError.internalError("MpUniversalEmbedderCreate returned a null handle.")
    }
    self.embedder = validEmbedder
  }

  /// Creates an embedder from a local `.litertlm` model file at `modelPath` with default options.
  public convenience init(modelPath: String) throws {
    try self.init(
      options: UniversalEmbedderOptions(baseOptions: BaseOptions(modelAssetPath: modelPath)))
  }

  deinit {
    _ = MpUniversalEmbedderClose(embedder, nil)
  }

  /// Computes an embedding for UTF-8 `text`.
  public func embed(text: String) throws -> EmbeddingResult {
    try text.withCString { ptr in
      try invokeEmbed { MpUniversalEmbedderEmbedText(embedder, ptr, &$0, &$1) }
    }
  }

  /// Computes an embedding for compressed `imageBytes` (such as JPEG, PNG, HEIC, or TGA).
  public func embed(imageBytes: Data) throws -> EmbeddingResult {
    guard !imageBytes.isEmpty else {
      throw TasksError.invalidArgument("Image bytes must be non-empty and fit in Int32.")
    }
    let normalized = try Self.normalizeImageData(imageBytes)
    guard let count = Int32(exactly: normalized.count) else {
      throw TasksError.invalidArgument("Image bytes must be non-empty and fit in Int32.")
    }
    return try normalized.withUnsafeBytes { raw in
      try raw.withMemoryRebound(to: CChar.self) { b in
        try invokeEmbed { MpUniversalEmbedderEmbedImage(embedder, b.baseAddress, count, &$0, &$1) }
      }
    }
  }

  /// Computes an embedding for an `MPImage`.
  public func embed(image: MPImage) throws -> EmbeddingResult {
    guard image.floatData == nil else {
      throw TasksError.invalidArgument("Float32 MPImage is not supported by UniversalEmbedder.")
    }
    return try image.withCImage { cImage in
      try invokeEmbed { MpUniversalEmbedderEmbedMpImage(embedder, cImage, &$0, &$1) }
    }
  }

  /// Computes an embedding for mono PCM samples in `audioFloatBuffer`.
  public func embed(audioFloatBuffer: FloatBuffer) throws -> EmbeddingResult {
    guard audioFloatBuffer.length > 0, let count = Int32(exactly: audioFloatBuffer.length) else {
      throw TasksError.invalidArgument("Audio float buffer must not be empty.")
    }
    return try audioFloatBuffer.withUnsafeBufferPointer { s in
      try invokeEmbed { MpUniversalEmbedderEmbedAudio(embedder, s.baseAddress, count, &$0, &$1) }
    }
  }

  /// Computes an embedding for `audio`.
  public func embed(audio: AudioData) throws -> EmbeddingResult {
    try audio.withCAudioData { cAudio in
      guard cAudio.audio_data_size > 0, Int32(exactly: cAudio.audio_data_size) != nil else {
        throw TasksError.invalidArgument("AudioData must be non-empty and fit in Int32.")
      }
      return try withUnsafePointer(to: cAudio) { ptr in
        try invokeEmbed { MpUniversalEmbedderEmbedMpAudioData(embedder, ptr, &$0, &$1) }
      }
    }
  }

  /// Computes a joint embedding across multimodal `content` parts.
  public func embed(content: [TaskPart]) throws -> EmbeddingResult {
    guard !content.isEmpty, let n = Int32(exactly: content.count) else {
      throw TasksError.invalidArgument("Multimodal content must not be empty.")
    }
    var cParts = Array(repeating: MpUniversalEmbedderPart(), count: content.count)
    func embedBoundParts(at index: Int) throws -> EmbeddingResult {
      guard index < content.count else {
        return try cParts.withUnsafeBufferPointer { p in
          try invokeEmbed { MpUniversalEmbedderEmbedContent(embedder, p.baseAddress, n, &$0, &$1) }
        }
      }
      switch content[index] {
      case .text(let textPart):
        return try textPart.text.withCString { textPtr in
          cParts[index].type = kMpUniversalEmbedderPartTypeText
          cParts[index].value.text = textPtr
          return try embedBoundParts(at: index + 1)
        }
      case .image(let imagePart):
        let imgData = try Self.resolveImageData(from: imagePart)
        guard let count = Int32(exactly: imgData.count) else {
          throw TasksError.invalidArgument("Image part exceeds Int32 size limit.")
        }
        return try imgData.withUnsafeBytes { raw in
          try raw.withMemoryRebound(to: CChar.self) { bytes in
            cParts[index].type = kMpUniversalEmbedderPartTypeImage
            cParts[index].value.image = MpUniversalEmbedderImagePart(
              bytes: bytes.baseAddress, size: count)
            return try embedBoundParts(at: index + 1)
          }
        }
      case .audio(let audioPart):
        let samples = try Self.resolveAudioSamples(from: audioPart)
        guard let count = Int32(exactly: samples.count) else {
          throw TasksError.invalidArgument("Audio part exceeds Int32 sample count limit.")
        }
        return try samples.withUnsafeBufferPointer { buf in
          cParts[index].type = kMpUniversalEmbedderPartTypeAudio
          cParts[index].value.audio = MpUniversalEmbedderAudioPart(
            samples: buf.baseAddress, size: count)
          return try embedBoundParts(at: index + 1)
        }
      }
    }
    return try embedBoundParts(at: 0)
  }

  /// Computes the cosine similarity between `embedding1` and `embedding2` in `[-1.0, 1.0]`.
  public static func cosineSimilarity(embedding1: Embedding, embedding2: Embedding) throws -> Double
  {
    try CosineSimilarity.compute(between: embedding1, and: embedding2)
  }

  private func invokeEmbed(
    _ call: (inout MpUniversalEmbedderResult, inout UnsafeMutablePointer<CChar>?) -> MpStatus
  ) throws -> EmbeddingResult {
    var cResult = MpUniversalEmbedderResult()
    try lock.withLock {
      try MpStatus.check(defaultMessage: "Embed failed.") { call(&cResult, &$0) }
    }
    defer { MpUniversalEmbedderCloseResult(&cResult) }
    return EmbeddingResult(cResult: cResult)
  }

  private static let logger = os.Logger(
    subsystem: "com.google.mediapipe.tasks",
    category: "UniversalEmbedder"
  )

  private static let targetAudioSampleRate: Double = 16_000
  private static let supportedAudioSampleRateRange: ClosedRange<Double> = 1_000...384_000
  /// Upper bound on normalized TGA pixel count (128 MP -> <= 384 MB as 24-bit BGR).
  private static let maxNormalizedImagePixels = 128 * 1024 * 1024

  /// Image UTIs that the underlying `stb_image` decoder reads directly when upright and RGB/Gray.
  /// BMP is intentionally excluded because `stb_image` rejects RLE-compressed BMP variants.
  private static let stbImageNativeUTIs: Set<String> = [
    "public.jpeg",
    "public.png",
    "com.compuserve.gif",
    "com.truevision.tga-image",
  ]

  /// Normalizes image bytes for the native `stb_image` decoder when needed:
  /// - Passes upright RGB/Gray JPEG/PNG/GIF/TGA bytes through unchanged (zero-copy).
  /// - Applies EXIF orientation transforms (values 2...8), converts non-RGB color models (such as
  ///   CMYK JPEGs), and decodes non-`stb_image` Apple formats (such as HEIC, HEIF, TIFF, BMP, or
  ///   WebP) into upright top-down 24-bit unpremultiplied BGR TGA.
  package static func normalizeImageData(_ data: Data) throws -> Data {
    try autoreleasepool {
      guard let source = CGImageSourceCreateWithData(data as CFData, nil),
        let uti = CGImageSourceGetType(source) as String?
      else {
        return data
      }
      let primary = CGImageSourceGetPrimaryImageIndex(source)
      let imageIndex = primary < CGImageSourceGetCount(source) ? primary : 0
      let properties =
        CGImageSourceCopyPropertiesAtIndex(source, imageIndex, nil) as? [CFString: Any]
      let rawOrientation = (properties?[kCGImagePropertyOrientation] as? NSNumber)?.uint32Value
      let orientation = rawOrientation.flatMap(CGImagePropertyOrientation.init(rawValue:)) ?? .up
      let colorModel = properties?[kCGImagePropertyColorModel] as? String
      let isNativeColorModel =
        colorModel == nil
        || colorModel == (kCGImagePropertyColorModelRGB as String)
        || colorModel == (kCGImagePropertyColorModelGray as String)

      if orientation == .up, isNativeColorModel, stbImageNativeUTIs.contains(uti) {
        return data
      }

      let propWidth = (properties?[kCGImagePropertyPixelWidth] as? NSNumber)?.intValue
      let propHeight = (properties?[kCGImagePropertyPixelHeight] as? NSNumber)?.intValue
      guard Self.areValidNormalizedImageDimensions(width: propWidth, height: propHeight) else {
        let sizeDescription = "\(propWidth.map(String.init) ?? "?")x\(propHeight.map(String.init) ?? "?")"
        Self.logger.warning(
          "Image dimensions out of bounds before decode (uti=\(uti, privacy: .public), size=\(sizeDescription, privacy: .public), orientation=\(orientation.rawValue))."
        )
        throw TasksError.invalidArgument(
          "Image dimensions \(sizeDescription) could not be normalized to TGA."
        )
      }

      let decodeOptions: [CFString: Any] = [kCGImageSourceShouldCache: false]
      guard
        let cgImage = CGImageSourceCreateImageAtIndex(
          source, imageIndex, decodeOptions as CFDictionary)
      else {
        Self.logger.warning(
          "Failed to decode image (uti=\(uti, privacy: .public), orientation=\(orientation.rawValue)) for normalization."
        )
        throw TasksError.invalidArgument("Failed to decode image for normalization (UTI: \(uti)).")
      }
      guard let tga = encodeUprightTGA(from: cgImage, orientation: orientation) else {
        Self.logger.warning(
          "Failed to encode normalized TGA (uti=\(uti, privacy: .public), size=\(cgImage.width)x\(cgImage.height), orientation=\(orientation.rawValue))."
        )
        throw TasksError.invalidArgument(
          "Image dimensions \(cgImage.width)x\(cgImage.height) could not be normalized to TGA."
        )
      }
      return tga
    }
  }

  package static func areValidNormalizedImageDimensions(width: Int?, height: Int?) -> Bool {
    if let width, !(1...Int(UInt16.max)).contains(width) {
      return false
    }
    if let height, !(1...Int(UInt16.max)).contains(height) {
      return false
    }
    if let width, let height {
      let (pixelCount, pixelOverflow) = width.multipliedReportingOverflow(by: height)
      guard !pixelOverflow, pixelCount > 0, pixelCount <= maxNormalizedImagePixels else {
        return false
      }
    }
    return true
  }

  private static func encodeUprightTGA(
    from cgImage: CGImage,
    orientation: CGImagePropertyOrientation
  ) -> Data? {
    let rawWidth = cgImage.width
    let rawHeight = cgImage.height
    let swapsAxes: Bool
    switch orientation {
    case .leftMirrored, .right, .rightMirrored, .left:
      swapsAxes = true
    case .up, .upMirrored, .down, .downMirrored:
      swapsAxes = false
    }

    let dstWidth = swapsAxes ? rawHeight : rawWidth
    let dstHeight = swapsAxes ? rawWidth : rawHeight
    guard areValidNormalizedImageDimensions(width: dstWidth, height: dstHeight) else {
      return nil
    }
    let pixelCount = dstWidth * dstHeight
    let (bgrByteCount, bgrOverflow) = pixelCount.multipliedReportingOverflow(by: 3)
    guard !bgrOverflow else { return nil }
    let tgaHeaderSize = 18
    let (tgaByteCount, tgaOverflow) = bgrByteCount.addingReportingOverflow(tgaHeaderSize)
    guard !tgaOverflow, tgaByteCount <= Int(Int32.max) else {
      return nil
    }

    let srcBytesPerPixel = 4
    let bytesPerRow = srcBytesPerPixel * dstWidth
    let bitmapInfo =
      CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
    guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
      let context = CGContext(
        data: nil,
        width: dstWidth,
        height: dstHeight,
        bitsPerComponent: 8,
        bytesPerRow: bytesPerRow,
        space: colorSpace,
        bitmapInfo: bitmapInfo
      )
    else {
      return nil
    }

    let w = CGFloat(rawWidth)
    let h = CGFloat(rawHeight)
    let transform: CGAffineTransform
    switch orientation {
    case .up:
      transform = .identity
    case .upMirrored:
      transform = CGAffineTransform(a: -1, b: 0, c: 0, d: 1, tx: w, ty: 0)
    case .down:
      transform = CGAffineTransform(a: -1, b: 0, c: 0, d: -1, tx: w, ty: h)
    case .downMirrored:
      transform = CGAffineTransform(a: 1, b: 0, c: 0, d: -1, tx: 0, ty: h)
    case .leftMirrored:
      transform = CGAffineTransform(a: 0, b: -1, c: -1, d: 0, tx: h, ty: w)
    case .right:
      transform = CGAffineTransform(a: 0, b: -1, c: 1, d: 0, tx: 0, ty: w)
    case .rightMirrored:
      transform = CGAffineTransform(a: 0, b: 1, c: 1, d: 0, tx: 0, ty: 0)
    case .left:
      transform = CGAffineTransform(a: 0, b: 1, c: -1, d: 0, tx: h, ty: 0)
    }

    context.concatenate(transform)
    context.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
    guard let rawBuffer = context.data else { return nil }
    let src = rawBuffer.assumingMemoryBound(to: UInt8.self)

    let hasAlpha: Bool
    switch cgImage.alphaInfo {
    case .first, .last, .premultipliedFirst, .premultipliedLast, .alphaOnly:
      hasAlpha = true
    case .none, .noneSkipFirst, .noneSkipLast:
      hasAlpha = false
    @unknown default:
      hasAlpha = true
    }

    // Emit 24-bit top-down uncompressed BGR directly into a single allocation, unpremultiplying
    // translucent pixels so `stb_image(..., 3)` observes straight RGB matching upright PNGs.
    var tga = Data(count: tgaByteCount)
    tga.withUnsafeMutableBytes { outRaw in
      guard let dst = outRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return }
      dst[2] = 2  // Uncompressed True-color
      dst[12] = UInt8(dstWidth & 0xFF)
      dst[13] = UInt8((dstWidth >> 8) & 0xFF)
      dst[14] = UInt8(dstHeight & 0xFF)
      dst[15] = UInt8((dstHeight >> 8) & 0xFF)
      dst[16] = 24
      dst[17] = 0x20  // Top-down origin, 0 alpha bits

      var srcIdx = 0
      var dstIdx = tgaHeaderSize
      if hasAlpha {
        for _ in 0..<pixelCount {
          let b = src[srcIdx]
          let g = src[srcIdx + 1]
          let r = src[srcIdx + 2]
          let a = src[srcIdx + 3]
          if a > 0 && a < 255 {
            let alpha = Int(a)
            let half = alpha >> 1
            dst[dstIdx] = UInt8(min(255, (Int(b) * 255 + half) / alpha))
            dst[dstIdx + 1] = UInt8(min(255, (Int(g) * 255 + half) / alpha))
            dst[dstIdx + 2] = UInt8(min(255, (Int(r) * 255 + half) / alpha))
          } else {
            dst[dstIdx] = b
            dst[dstIdx + 1] = g
            dst[dstIdx + 2] = r
          }
          srcIdx += 4
          dstIdx += 3
        }
      } else {
        for _ in 0..<pixelCount {
          dst[dstIdx] = src[srcIdx]
          dst[dstIdx + 1] = src[srcIdx + 1]
          dst[dstIdx + 2] = src[srcIdx + 2]
          srcIdx += 4
          dstIdx += 3
        }
      }
    }
    return tga
  }

  private static func resolveImageData(from part: ImagePart) throws -> Data {
    if let data = part.data, !data.isEmpty {
      return try normalizeImageData(data)
    }
    guard let path = part.filePath, !path.isEmpty else {
      throw TasksError.invalidArgument("ImagePart requires non-empty data or filePath.")
    }
    let loaded = try Data(contentsOf: URL(fileURLWithPath: path))
    guard !loaded.isEmpty else { throw TasksError.invalidArgument("Empty image at \(path).") }
    return try normalizeImageData(loaded)
  }

  package static func resolveAudioSamples(from part: AudioPart) throws -> [Float] {
    if let samples = part.samples, !samples.isEmpty { return samples }
    if let data = part.data, !data.isEmpty {
      if let wav = try parseUncompressedWav(data) {
        return try resampleMonoFloat(
          wav.samples,
          fromSampleRate: wav.sampleRate,
          toSampleRate: targetAudioSampleRate
        )
      }
      let ext = URL(fileURLWithPath: part.filePath ?? "").pathExtension
      let tempURL = FileManager.default.temporaryDirectory.appendingPathComponent(
        "\(UUID().uuidString).\(ext.isEmpty ? "wav" : ext)")
      try data.write(to: tempURL)
      defer {
        do {
          try FileManager.default.removeItem(at: tempURL)
        } catch {
          Self.logger.warning(
            "Failed to remove temporary audio file: \(error.localizedDescription)")
        }
      }
      return try loadAudio(from: tempURL)
    }
    guard let path = part.filePath, !path.isEmpty else {
      throw TasksError.invalidArgument("AudioPart requires samples, data, or filePath.")
    }
    return try loadAudio(from: URL(fileURLWithPath: path))
  }

  /// Decodes uncompressed RIFF/WAVE PCM16 or IEEE Float32 buffers directly in memory without
  /// touching disk. Returns `nil` for non-WAV, unsupported, or compressed containers so callers
  /// fall back to `AVAudioFile`; throws `TasksError.invalidArgument` if an uncompressed IEEE
  /// Float32 WAV contains non-finite (`NaN`/`Inf`) samples.
  package static func parseUncompressedWav(_ data: Data) throws -> (
    samples: [Float], sampleRate: Double
  )? {
    guard data.count >= 44 else { return nil }
    return try data.withUnsafeBytes { raw -> (samples: [Float], sampleRate: Double)? in
      guard let base = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return nil }
      let count = raw.count

      func matchTag(_ offset: Int, _ a: UInt8, _ b: UInt8, _ c: UInt8, _ d: UInt8) -> Bool {
        offset <= count - 4 && base[offset] == a && base[offset + 1] == b && base[offset + 2] == c
          && base[offset + 3] == d
      }
      func readUInt16LE(_ offset: Int) -> UInt16 {
        UInt16(base[offset]) | (UInt16(base[offset + 1]) << 8)
      }
      func readUInt32LE(_ offset: Int) -> UInt32 {
        UInt32(base[offset]) | (UInt32(base[offset + 1]) << 8) | (UInt32(base[offset + 2]) << 16)
          | (UInt32(base[offset + 3]) << 24)
      }

      // Check "RIFF" ... "WAVE".
      guard matchTag(0, 0x52, 0x49, 0x46, 0x46), matchTag(8, 0x57, 0x41, 0x56, 0x45) else {
        return nil
      }

      var audioFormat: UInt16 = 0
      var channels = 0
      var sampleRate: Double = 0
      var blockAlign = 0
      var bitsPerSample = 0
      var hasFmt = false
      var dataOffset = 0
      var dataSize = 0
      var hasData = false

      var offset = 12
      while offset <= count - 8 {
        guard let chunkSize = Int(exactly: readUInt32LE(offset + 4)) else { return nil }
        let chunkDataStart = offset + 8
        guard chunkSize >= 0, chunkSize <= count - chunkDataStart else {
          return nil
        }
        // "fmt "
        if matchTag(offset, 0x66, 0x6D, 0x74, 0x20) {
          guard chunkSize >= 16 else { return nil }
          audioFormat = readUInt16LE(chunkDataStart)
          channels = Int(readUInt16LE(chunkDataStart + 2))
          sampleRate = Double(readUInt32LE(chunkDataStart + 4))
          blockAlign = Int(readUInt16LE(chunkDataStart + 12))
          bitsPerSample = Int(readUInt16LE(chunkDataStart + 14))
          hasFmt = true
          if hasData { break }
        } else if matchTag(offset, 0x64, 0x61, 0x74, 0x61) {
          // "data"
          dataOffset = chunkDataStart
          dataSize = chunkSize
          hasData = true
          if hasFmt { break }
        }
        let pad = chunkSize & 1
        guard pad <= count - chunkDataStart - chunkSize else { break }
        offset = chunkDataStart + chunkSize + pad
      }

      guard hasFmt, hasData, channels > 0, supportedAudioSampleRateRange.contains(sampleRate) else {
        return nil
      }
      let isPcm16 = (audioFormat == 1 && bitsPerSample == 16)
      let isFloat32 = (audioFormat == 3 && bitsPerSample == 32)
      guard isPcm16 || isFloat32 else { return nil }

      let bytesPerSample = bitsPerSample / 8
      let (bytesPerFrame, frameOverflow) = bytesPerSample.multipliedReportingOverflow(by: channels)
      guard !frameOverflow, bytesPerFrame > 0, blockAlign == bytesPerFrame else { return nil }
      let frameCount = dataSize / bytesPerFrame
      guard frameCount > 0, frameCount <= Int(Int32.max) else { return nil }

      var samples: [Float] = []
      samples.reserveCapacity(frameCount)
      let channelCountDouble = Double(channels)
      let pcm16Scale = 1.0 / 32768.0

      if isPcm16 {
        for frame in 0..<frameCount {
          let frameStart = dataOffset + frame * bytesPerFrame
          if channels == 1 {
            let signed = Int16(bitPattern: readUInt16LE(frameStart))
            samples.append(Float(Double(signed) * pcm16Scale))
          } else {
            var sum = 0.0
            for ch in 0..<channels {
              let signed = Int16(bitPattern: readUInt16LE(frameStart + ch * 2))
              sum += Double(signed) * pcm16Scale
            }
            samples.append(Float(sum / channelCountDouble))
          }
        }
      } else {
        for frame in 0..<frameCount {
          let frameStart = dataOffset + frame * bytesPerFrame
          if channels == 1 {
            let value = Float(bitPattern: readUInt32LE(frameStart))
            guard value.isFinite else {
              throw TasksError.invalidArgument("Audio WAV contains non-finite Float32 samples.")
            }
            samples.append(value)
          } else {
            var sum = 0.0
            for ch in 0..<channels {
              let value = Float(bitPattern: readUInt32LE(frameStart + ch * 4))
              guard value.isFinite else {
                throw TasksError.invalidArgument("Audio WAV contains non-finite Float32 samples.")
              }
              sum += Double(value)
            }
            samples.append(Float(sum / channelCountDouble))
          }
        }
      }

      return (samples, sampleRate)
    }
  }

  private static func loadAudio(from url: URL) throws -> [Float] {
    let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
    let chunkCapacity: AVAudioFrameCount = 65_536
    guard file.length > 0,
      let buf = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: chunkCapacity)
    else {
      throw TasksError.invalidArgument("Audio contains no readable PCM frames.")
    }
    var samples: [Float] = []
    while file.framePosition < file.length {
      buf.frameLength = 0
      try file.read(into: buf)
      let frames = Int(buf.frameLength)
      if frames == 0 { break }
      let ch = Int(buf.format.channelCount)
      guard ch > 0, let data = buf.floatChannelData else {
        throw TasksError.internalError("Failed to read Float32 PCM channels from audio file.")
      }
      if ch == 1 {
        samples.append(contentsOf: UnsafeBufferPointer(start: data[0], count: frames))
      } else {
        let chDouble = Double(ch)
        for i in 0..<frames {
          var sum = 0.0
          for c in 0..<ch {
            sum += Double(data[c][i])
          }
          samples.append(Float(sum / chDouble))
        }
      }
    }
    guard !samples.isEmpty else {
      throw TasksError.invalidArgument("Audio contains no readable PCM frames.")
    }
    return try resampleMonoFloat(
      samples,
      fromSampleRate: file.processingFormat.sampleRate,
      toSampleRate: targetAudioSampleRate
    )
  }

  package static func resampleMonoFloat(
    _ samples: [Float],
    fromSampleRate: Double,
    toSampleRate: Double
  ) throws -> [Float] {
    guard !samples.isEmpty else {
      throw TasksError.invalidArgument("Audio contains no readable PCM frames.")
    }
    guard samples.allSatisfy(\.isFinite) else {
      throw TasksError.invalidArgument("Audio contains non-finite PCM samples.")
    }
    guard
      fromSampleRate.isFinite,
      toSampleRate.isFinite,
      supportedAudioSampleRateRange.contains(fromSampleRate),
      supportedAudioSampleRateRange.contains(toSampleRate)
    else {
      throw TasksError.invalidArgument(
        "Audio sample rate must be finite and within \(Int(supportedAudioSampleRateRange.lowerBound))...\(Int(supportedAudioSampleRateRange.upperBound)) Hz."
      )
    }
    if fromSampleRate == toSampleRate {
      return samples
    }

    let ratio = toSampleRate / fromSampleRate
    let estimatedOutputDouble = (Double(samples.count) * ratio).rounded(.up) + 64.0
    guard estimatedOutputDouble.isFinite, estimatedOutputDouble <= Double(Int32.max) else {
      throw TasksError.invalidArgument("Resampled audio exceeds Int32 sample count limit.")
    }

    guard
      let srcFormat = AVAudioFormat(
        commonFormat: .pcmFormatFloat32,
        sampleRate: fromSampleRate,
        channels: 1,
        interleaved: false
      ),
      let dstFormat = AVAudioFormat(
        commonFormat: .pcmFormatFloat32,
        sampleRate: toSampleRate,
        channels: 1,
        interleaved: false
      ),
      let converter = AVAudioConverter(from: srcFormat, to: dstFormat)
    else {
      throw TasksError.internalError(
        "Failed to create AVAudioConverter from \(fromSampleRate) Hz to \(toSampleRate) Hz."
      )
    }

    let outputChunkFrames = 65_536
    let inputChunkFrames = max(
      1,
      min(65_536, Int(floor(Double(outputChunkFrames) * fromSampleRate / toSampleRate)))
    )
    guard
      let inputBuffer = AVAudioPCMBuffer(
        pcmFormat: srcFormat,
        frameCapacity: AVAudioFrameCount(inputChunkFrames)
      ),
      let outputBuffer = AVAudioPCMBuffer(
        pcmFormat: dstFormat,
        frameCapacity: AVAudioFrameCount(outputChunkFrames)
      )
    else {
      throw TasksError.internalError("Failed to allocate PCM buffers for audio resampling.")
    }

    var output: [Float] = []
    output.reserveCapacity(Int(estimatedOutputDouble))
    var readOffset = 0
    var sentEndOfStream = false

    while true {
      let prevReadOffset = readOffset
      let prevSentEndOfStream = sentEndOfStream
      outputBuffer.frameLength = 0
      var conversionError: NSError?
      let status = converter.convert(to: outputBuffer, error: &conversionError) {
        packetCount, outStatus in
        let remaining = samples.count - readOffset
        if remaining <= 0 {
          sentEndOfStream = true
          outStatus.pointee = .endOfStream
          return nil
        }
        let requested = packetCount > 0 ? Int(packetCount) : inputChunkFrames
        let framesToCopy = min(remaining, min(requested, inputChunkFrames))
        inputBuffer.frameLength = AVAudioFrameCount(framesToCopy)
        if let dstPtr = inputBuffer.floatChannelData?[0] {
          samples.withUnsafeBufferPointer { srcBuf in
            if let srcBase = srcBuf.baseAddress {
              dstPtr.update(from: srcBase.advanced(by: readOffset), count: framesToCopy)
            }
          }
        }
        readOffset += framesToCopy
        outStatus.pointee = .haveData
        return inputBuffer
      }

      if outputBuffer.frameLength > 0, let outPtr = outputBuffer.floatChannelData?[0] {
        output.append(
          contentsOf: UnsafeBufferPointer(start: outPtr, count: Int(outputBuffer.frameLength))
        )
      }
      if status == .error {
        throw TasksError.internalError(
          "Audio resampling failed: \(conversionError?.localizedDescription ?? "unknown error")."
        )
      }
      if status == .endOfStream {
        break
      }
      if sentEndOfStream && (status == .inputRanDry || outputBuffer.frameLength == 0) {
        break
      }
      if outputBuffer.frameLength == 0
        && readOffset == prevReadOffset
        && sentEndOfStream == prevSentEndOfStream
      {
        throw TasksError.internalError("Audio resampling stalled without progress.")
      }
    }

    guard !output.isEmpty else {
      throw TasksError.invalidArgument("Audio contains no readable PCM frames.")
    }
    return output
  }
}

extension UniversalEmbedder: EmbeddingProvider {}
