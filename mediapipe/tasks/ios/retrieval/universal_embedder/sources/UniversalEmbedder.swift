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

  /// Computes an embedding for encoded `audioBytes` (such as WAV, FLAC, MP3, M4A, or CAF).
  public func embed(audioBytes: Data) throws -> EmbeddingResult {
    guard !audioBytes.isEmpty else {
      throw TasksError.invalidArgument("Audio bytes must not be empty.")
    }
    let normalized = try Self.normalizeAudioBytes(audioBytes)
    guard let count = Int32(exactly: normalized.count) else {
      throw TasksError.invalidArgument("Audio bytes exceed Int32 size limit.")
    }
    return try normalized.withUnsafeBytes { raw in
      try raw.withMemoryRebound(to: CChar.self) { bytes in
        try invokeEmbed {
          MpUniversalEmbedderEmbedAudioBytes(embedder, bytes.baseAddress, count, &$0, &$1)
        }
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
        if let samples = audioPart.samples, !samples.isEmpty {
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
        let audioBytes = try Self.resolveAudioBytes(from: audioPart)
        guard let count = Int32(exactly: audioBytes.count) else {
          throw TasksError.invalidArgument("Audio part exceeds Int32 byte size limit.")
        }
        return try audioBytes.withUnsafeBytes { raw in
          try raw.withMemoryRebound(to: CChar.self) { bytes in
            cParts[index].type = kMpUniversalEmbedderPartTypeAudioBytes
            cParts[index].value.audio_bytes = MpUniversalEmbedderAudioBytesPart(
              bytes: bytes.baseAddress, size: count)
            return try embedBoundParts(at: index + 1)
          }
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

  /// Upper bound on normalized TGA pixel count (128 MP -> <= 384 MB as 24-bit BGR).
  private static let maxNormalizedImagePixels = 128 * 1024 * 1024

  /// Upper bound on decoded Float32 PCM payload bytes (256 MB -> 64M floats), well below
  /// `Int32.max - 44` to prevent iOS Jetsam OOM on long compressed audio files.
  private static let maxDecodedAudioBytes = 256 * 1024 * 1024

  /// Non-JPEG image UTIs that the underlying `stb_image` decoder reads directly when upright and
  /// RGB/Gray. RGB/Gray JPEGs pass through zero-copy for all EXIF orientations because
  /// `StbImagePreprocessor` applies JPEG EXIF orientation natively. BMP is intentionally excluded
  /// because `stb_image` rejects RLE-compressed BMP variants.
  private static let stbImageNativeUTIs: Set<String> = [
    "public.png",
    "com.compuserve.gif",
    "com.truevision.tga-image",
  ]

  /// Normalizes image bytes for the native `stb_image` decoder when needed:
  /// - Passes RGB/Gray JPEGs through unchanged regardless of EXIF orientation (zero-copy).
  /// - Passes upright RGB/Gray PNG/GIF/TGA bytes through unchanged (zero-copy).
  /// - Applies EXIF orientation transforms for rotated non-JPEG native formats, converts non-RGB
  ///   color models (such as CMYK JPEGs), and decodes non-`stb_image` Apple formats (such as HEIC,
  ///   HEIF, TIFF, BMP, or WebP) into upright top-down 24-bit unpremultiplied BGR TGA.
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

      if isNativeColorModel
        && (uti == "public.jpeg" || (orientation == .up && stbImageNativeUTIs.contains(uti)))
      {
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

  private static func isValidMPEGAudioHeader(
    _ bytes: UnsafeRawBufferPointer, at offset: Int
  ) -> Bool {
    guard offset >= 0, bytes.count - offset >= 4 else { return false }
    let b0 = bytes[offset]
    let b1 = bytes[offset + 1]
    let b2 = bytes[offset + 2]
    // Matches miniaudio's `ma_dr_mp3_hdr_valid`:
    // - 11-bit frame sync (`0xFF` + MPEG1/2 `0xF0` or MPEG2.5 `0xE2`)
    // - Layer III (MP3) only (`(b1 & 0x06) == 0x02`), rejecting ADTS AAC (`0x00`) and Layer I/II
    // - Non-bad bitrate (`(b2 & 0xF0) != 0xF0`) and non-reserved sample rate (`(b2 & 0x0C) !=
    // 0x0C`)
    return b0 == 0xFF
      && ((b1 & 0xF0) == 0xF0 || (b1 & 0xFE) == 0xE2)
      && (b1 & 0x06) == 0x02
      && (b2 & 0xF0) != 0xF0
      && (b2 & 0x0C) != 0x0C
  }

  private static func id3v2PayloadOffset(_ bytes: UnsafeRawBufferPointer) -> Int? {
    guard bytes.count >= 10, bytes[0] == 0x49, bytes[1] == 0x44, bytes[2] == 0x33 else {
      return nil
    }
    guard (bytes[6] & 0x80) == 0, (bytes[7] & 0x80) == 0,
      (bytes[8] & 0x80) == 0, (bytes[9] & 0x80) == 0
    else {
      return nil
    }
    let tagSize =
      (Int(bytes[6]) << 21) | (Int(bytes[7]) << 14) | (Int(bytes[8]) << 7) | Int(bytes[9])
    let footerSize = (bytes[5] & 0x10) != 0 ? 10 : 0
    return 10 + tagSize + footerSize
  }

  package static func isNativeMiniaudioFormat(_ data: Data) -> Bool {
    return data.withUnsafeBytes { raw in
      let count = raw.count
      // RIFF/WAVE
      if count >= 12,
        raw[0] == 0x52, raw[1] == 0x49, raw[2] == 0x46, raw[3] == 0x46,
        raw[8] == 0x57, raw[9] == 0x41, raw[10] == 0x56, raw[11] == 0x45
      {
        return true
      }
      // FLAC ("fLaC")
      if count >= 4,
        raw[0] == 0x66, raw[1] == 0x4C, raw[2] == 0x61, raw[3] == 0x43
      {
        return true
      }
      // MP3 with ID3v2 header ("ID3"): verify the post-tag payload starts with a valid MP3 frame
      // so ID3-tagged ADTS AAC routes to AVAudioFile instead of failing in miniaudio.
      if let payloadOffset = id3v2PayloadOffset(raw) {
        return isValidMPEGAudioHeader(raw, at: payloadOffset)
      }
      // Raw MPEG Layer III (MP3) frame sync.
      return isValidMPEGAudioHeader(raw, at: 0)
    }
  }

  private static func isNativeMiniaudioFile(at url: URL) throws -> Bool {
    let handle: FileHandle
    do {
      handle = try FileHandle(forReadingFrom: url)
    } catch {
      throw TasksError.invalidArgument(
        "Failed to open audio file \(url.path): \(error.localizedDescription)")
    }
    defer {
      do {
        try handle.close()
      } catch {
        Self.logger.warning("Failed to close audio file: \(error.localizedDescription)")
      }
    }
    let header: Data
    do {
      header = try handle.read(upToCount: 16) ?? Data()
    } catch {
      throw TasksError.invalidArgument(
        "Failed to read audio file \(url.path): \(error.localizedDescription)")
    }
    guard !header.isEmpty else {
      throw TasksError.invalidArgument("Empty audio at \(url.path).")
    }
    let id3Offset = header.withUnsafeBytes { id3v2PayloadOffset($0) }
    if let payloadOffset = id3Offset {
      do {
        try handle.seek(toOffset: UInt64(payloadOffset))
        guard let frameHeader = try handle.read(upToCount: 4), frameHeader.count == 4 else {
          return false
        }
        return frameHeader.withUnsafeBytes { isValidMPEGAudioHeader($0, at: 0) }
      } catch {
        return false
      }
    }
    return isNativeMiniaudioFormat(header)
  }

  package static func inferredAppleAudioExtension(_ data: Data) -> String {
    return data.withUnsafeBytes { raw in
      let count = raw.count
      // Core Audio Format ("caff")
      if count >= 4,
        raw[0] == 0x63, raw[1] == 0x61, raw[2] == 0x66, raw[3] == 0x66
      {
        return "caf"
      }
      // AIFF / AIFC ("FORM" ... "AIFF" / "AIFC")
      if count >= 12,
        raw[0] == 0x46, raw[1] == 0x4F, raw[2] == 0x52, raw[3] == 0x4D,
        raw[8] == 0x41, raw[9] == 0x49, raw[10] == 0x46
      {
        if raw[11] == 0x46 { return "aiff" }
        if raw[11] == 0x43 { return "aifc" }
      }
      // ISO Base Media / M4A ("ftyp" at offset 4)
      if count >= 8,
        raw[4] == 0x66, raw[5] == 0x74, raw[6] == 0x79, raw[7] == 0x70
      {
        return "m4a"
      }
      // ID3v2-prefixed streams (e.g., ID3-tagged ADTS AAC or non-miniaudio MP3 fallback)
      if let payloadOffset = id3v2PayloadOffset(raw) {
        if payloadOffset + 2 <= count,
          raw[payloadOffset] == 0xFF, (raw[payloadOffset + 1] & 0xF6) == 0xF0
        {
          return "aac"
        }
        return "mp3"
      }
      // Raw ADTS AAC frame sync (0xFFF0 / 0xFFF1 / 0xFFF8 / 0xFFF9)
      if count >= 2, raw[0] == 0xFF, (raw[1] & 0xF6) == 0xF0 {
        return "aac"
      }
      // NeXT/Sun AU (".snd")
      if count >= 4,
        raw[0] == 0x2E, raw[1] == 0x73, raw[2] == 0x6E, raw[3] == 0x64
      {
        return "au"
      }
      return "m4a"
    }
  }

  package static func resolveAudioBytes(from part: AudioPart) throws -> Data {
    if let data = part.data, !data.isEmpty {
      let ext = part.filePath.map { URL(fileURLWithPath: $0).pathExtension } ?? ""
      return try normalizeAudioBytes(data, fileExtension: ext)
    }
    guard let path = part.filePath, !path.isEmpty else {
      throw TasksError.invalidArgument("AudioPart requires samples, data, or filePath.")
    }
    let url = URL(fileURLWithPath: path)
    if try isNativeMiniaudioFile(at: url) {
      do {
        return try Data(contentsOf: url)
      } catch {
        throw TasksError.invalidArgument(
          "Failed to read audio file \(path): \(error.localizedDescription)")
      }
    }
    return try decodeAudioFileToFloat32WAV(at: url)
  }

  private static func normalizeAudioBytes(
    _ data: Data,
    fileExtension: String = ""
  ) throws -> Data {
    if isNativeMiniaudioFormat(data) {
      return data
    }
    let ext = fileExtension.isEmpty ? inferredAppleAudioExtension(data) : fileExtension
    let tempURL = FileManager.default.temporaryDirectory.appendingPathComponent(
      "\(UUID().uuidString).\(ext)")
    do {
      try data.write(to: tempURL)
    } catch {
      throw TasksError.internalError(
        "Failed to write temporary audio file: \(error.localizedDescription)")
    }
    defer {
      do {
        try FileManager.default.removeItem(at: tempURL)
      } catch {
        Self.logger.warning(
          "Failed to remove temporary audio file: \(error.localizedDescription)")
      }
    }
    return try decodeAudioFileToFloat32WAV(at: tempURL)
  }

  private static func decodeAudioFileToFloat32WAV(at url: URL) throws -> Data {
    try autoreleasepool {
      let file: AVAudioFile
      do {
        file = try AVAudioFile(
          forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
      } catch {
        throw TasksError.invalidArgument("Failed to decode audio: \(error.localizedDescription)")
      }
      let format = file.processingFormat
      let sampleRate = format.sampleRate
      let channels = Int(format.channelCount)
      guard sampleRate.isFinite, (1_000.0...384_000.0).contains(sampleRate) else {
        throw TasksError.invalidArgument(
          "Audio sample rate must be finite and within 1000...384000 Hz, got \(sampleRate).")
      }
      guard (1...32).contains(channels) else {
        throw TasksError.invalidArgument(
          "Audio channel count must be within 1...32, got \(channels).")
      }
      let maxDecodedSamples = maxDecodedAudioBytes / MemoryLayout<Float>.size
      let chunkCapacity: AVAudioFrameCount = 65_536
      guard file.length > 0,
        let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: chunkCapacity)
      else {
        throw TasksError.invalidArgument("Audio contains no readable PCM frames.")
      }
      guard let totalFrames = Int(exactly: file.length) else {
        throw TasksError.invalidArgument("Decoded audio exceeds maximum supported size.")
      }
      let (estimatedSamples, estOverflow) = totalFrames.multipliedReportingOverflow(by: channels)
      guard !estOverflow, estimatedSamples <= maxDecodedSamples else {
        throw TasksError.invalidArgument(
          "Decoded audio exceeds maximum supported size (\(maxDecodedAudioBytes) bytes).")
      }

      let wavHeaderBytes = 44
      let sampleRateU32 = UInt32(sampleRate.rounded())
      let channelsU16 = UInt16(channels)
      let blockAlign = UInt16(channels * MemoryLayout<Float>.size)
      let byteRate = sampleRateU32 * UInt32(blockAlign)

      var wav = Data(capacity: wavHeaderBytes + estimatedSamples * MemoryLayout<Float>.size)
      func appendLE<T: FixedWidthInteger>(_ v: T) {
        var le = v.littleEndian
        withUnsafeBytes(of: &le) { wav.append(contentsOf: $0) }
      }
      wav.append(contentsOf: "RIFF".utf8)
      appendLE(UInt32(0))  // Placeholder for riffChunkSize (offset 4).
      wav.append(contentsOf: "WAVE".utf8)
      wav.append(contentsOf: "fmt ".utf8)
      appendLE(UInt32(16))
      appendLE(UInt16(3))  // WAVE_FORMAT_IEEE_FLOAT
      appendLE(channelsU16)
      appendLE(sampleRateU32)
      appendLE(byteRate)
      appendLE(blockAlign)
      appendLE(UInt16(32))
      wav.append(contentsOf: "data".utf8)
      appendLE(UInt32(0))  // Placeholder for dataBytes (offset 40).

      var totalSamples = 0
      while file.framePosition < file.length {
        buf.frameLength = 0
        do {
          try file.read(into: buf)
        } catch {
          throw TasksError.invalidArgument("Failed to decode audio: \(error.localizedDescription)")
        }
        let frames = Int(buf.frameLength)
        if frames == 0 { break }
        let (chunkSamples, chunkOverflow) = frames.multipliedReportingOverflow(by: channels)
        guard !chunkOverflow, totalSamples <= maxDecodedSamples - chunkSamples else {
          throw TasksError.invalidArgument(
            "Decoded audio exceeds maximum supported size (\(maxDecodedAudioBytes) bytes).")
        }
        guard let data = buf.floatChannelData else {
          throw TasksError.internalError("Failed to read Float32 PCM channels from audio file.")
        }
        if channels == 1 {
          let channelBuf = UnsafeBufferPointer(start: data[0], count: frames)
          guard channelBuf.allSatisfy(\.isFinite) else {
            throw TasksError.invalidArgument("Audio contains non-finite PCM samples.")
          }
          #if _endian(little)
            wav.append(channelBuf)
          #else
            for sample in channelBuf {
              appendLE(sample.bitPattern)
            }
          #endif
        } else {
          let writeOffset = wav.count
          wav.count += chunkSamples * MemoryLayout<Float>.size
          try wav.withUnsafeMutableBytes { rawBuf in
            guard let base = rawBuf.baseAddress else { return }
            var dst = base.advanced(by: writeOffset)
            for frame in 0..<frames {
              for ch in 0..<channels {
                let sample = data[ch][frame]
                guard sample.isFinite else {
                  throw TasksError.invalidArgument("Audio contains non-finite PCM samples.")
                }
                var le = sample.bitPattern.littleEndian
                dst.copyMemory(from: &le, byteCount: MemoryLayout<UInt32>.size)
                dst = dst.advanced(by: MemoryLayout<UInt32>.size)
              }
            }
          }
        }
        totalSamples += chunkSamples
      }
      guard totalSamples > 0 else {
        throw TasksError.invalidArgument("Audio contains no readable PCM frames.")
      }

      let (dataBytes, bytesOverflow) = totalSamples.multipliedReportingOverflow(
        by: MemoryLayout<Float>.size)
      guard !bytesOverflow, dataBytes <= maxDecodedAudioBytes,
        dataBytes <= Int(UInt32.max) - wavHeaderBytes
      else {
        throw TasksError.invalidArgument("Decoded audio exceeds RIFF/WAVE size limit.")
      }

      let dataBytesU32 = UInt32(dataBytes)
      let riffChunkSize = 36 + dataBytesU32
      wav.withUnsafeMutableBytes { rawBuf in
        guard let base = rawBuf.baseAddress else { return }
        var riffLE = riffChunkSize.littleEndian
        base.advanced(by: 4).copyMemory(from: &riffLE, byteCount: MemoryLayout<UInt32>.size)
        var dataLE = dataBytesU32.littleEndian
        base.advanced(by: 40).copyMemory(from: &dataLE, byteCount: MemoryLayout<UInt32>.size)
      }
      return wav
    }
  }
}

extension UniversalEmbedder: EmbeddingProvider {}
