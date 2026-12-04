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
import Foundation
import ImageIO
import MediaPipeTasksVisionCore

/// Errors thrown by ``TestImageLoader`` when loading or synthesizing test images fails.
public enum TestImageLoaderError: Error, LocalizedError, Sendable {
  case imageSourceCreationFailed(String)
  case imageDecodingFailed(String)
  case invalidDimensions(width: Int, height: Int)
  case contextCreationFailed(width: Int, height: Int)

  public var errorDescription: String? {
    switch self {
    case .imageSourceCreationFailed(let path):
      return "Failed to create CGImageSource for path: \(path)"
    case .imageDecodingFailed(let path):
      return "Failed to decode CGImage at index 0 for path: \(path)"
    case .invalidDimensions(let width, let height):
      return "Image dimensions must be positive, got \(width)x\(height)."
    case .contextCreationFailed(let width, let height):
      return "Failed to create CGContext for solid \(width)x\(height) image."
    }
  }
}

/// Cross-platform image loading and synthesis helpers backed solely by `CoreGraphics` and
/// `ImageIO` (no `UIKit` or `AppKit` dependency).
public enum TestImageLoader {
  /// Loads a `CGImage` from the file at `path`.
  ///
  /// - Note: `CGImageSourceCreateImageAtIndex` decodes raw pixel data and ignores EXIF orientation
  ///   metadata.
  public static func loadCGImage(atPath path: String) throws -> CGImage {
    let url = URL(filePath: path)
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else {
      throw TestImageLoaderError.imageSourceCreationFailed(path)
    }
    guard let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
      throw TestImageLoaderError.imageDecodingFailed(path)
    }
    return cgImage
  }

  // Intentionally split into two overloads rather than using a default argument (`= .up`) to avoid
  // Swift 6 `inlinable_decl_ref_from_hidden_module` errors when iOS tests omit `import UIKit`.

  /// Loads an `MPImage` from the file at `path` with `.up` orientation.
  ///
  /// - Note: Underlying decoding via `CGImageSourceCreateImageAtIndex` ignores EXIF orientation
  ///   metadata and always defaults the `MPImage` orientation to `.up`.
  public static func loadMPImage(atPath path: String) throws -> MPImage {
    let cgImage = try loadCGImage(atPath: path)
    return try MPImage(cgImage: cgImage)
  }

  /// Loads an `MPImage` from the file at `path` with the given `orientation`.
  public static func loadMPImage(
    atPath path: String,
    orientation: MPImageOrientation
  ) throws -> MPImage {
    let cgImage = try loadCGImage(atPath: path)
    return try MPImage(cgImage: cgImage, orientation: orientation)
  }

  /// Creates a solid-color RGBA `CGImage` of size `width` by `height`.
  public static func makeSolidCGImage(
    width: Int,
    height: Int,
    red: UInt8 = 255,
    green: UInt8 = 0,
    blue: UInt8 = 0,
    alpha: UInt8 = 255
  ) throws -> CGImage {
    guard width > 0, height > 0 else {
      throw TestImageLoaderError.invalidDimensions(width: width, height: height)
    }

    let bitmapInfo =
      CGBitmapInfo.byteOrder32Big.rawValue | CGImageAlphaInfo.premultipliedLast.rawValue
    guard
      let context = CGContext(
        data: nil,
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: width * 4,
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: bitmapInfo
      )
    else {
      throw TestImageLoaderError.contextCreationFailed(width: width, height: height)
    }

    context.setFillColor(
      red: CGFloat(red) / 255.0,
      green: CGFloat(green) / 255.0,
      blue: CGFloat(blue) / 255.0,
      alpha: CGFloat(alpha) / 255.0
    )
    context.fill(CGRect(x: 0, y: 0, width: width, height: height))

    guard let cgImage = context.makeImage() else {
      throw TestImageLoaderError.contextCreationFailed(width: width, height: height)
    }
    return cgImage
  }
}
