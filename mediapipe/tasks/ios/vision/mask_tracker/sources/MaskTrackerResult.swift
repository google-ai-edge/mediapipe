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
import CoreVideo
import Foundation
package import third_party_mediapipe_tasks_c_components_containers_rect
package import third_party_mediapipe_tasks_c_core_mp_status
package import third_party_mediapipe_tasks_c_vision_core_image
package import third_party_mediapipe_tasks_c_vision_mask_tracker_mask_tracker_lib

#if !MEDIAPIPE_SINGLE_MODULE
  @_exported import MediaPipeTasksCore
  @_exported import MediaPipeTasksVisionCore
#endif

/// Tracking result produced by `MaskTracker`.
public struct MaskTrackerResult: Sendable {
  /// Metadata for a single tracked object in a video frame.
  public struct TrackedObject: Sendable, Equatable, Hashable {
    /// The unique id passed to `MaskTracker.addObject(id:selection:)`,
    /// `MaskTracker.addObject(id:mask:)`, or `MaskTracker.addObject(id:strokes:)`.
    public let id: Int

    /// Object score logit. Higher is better; negative means the object is lost.
    public let score: Float

    /// Predicted IoU of the mask, in `0.0...1.0`.
    public let iouPrediction: Float

    /// Bounding box in normalized coordinates (origin top-left). `CGRect.zero` when the object is
    /// lost or not yet decoded.
    public let boundingBox: CGRect

    /// Creates a tracked object result.
    public init(
      id: Int,
      score: Float,
      iouPrediction: Float,
      boundingBox: CGRect
    ) {
      self.id = id
      self.score = score
      self.iouPrediction = iouPrediction
      self.boundingBox = boundingBox
    }

    public func hash(into hasher: inout Hasher) {
      hasher.combine(id)
      hasher.combine(score)
      hasher.combine(iouPrediction)
      if boundingBox.isNull {
        hasher.combine(true)
      } else {
        let standardized = boundingBox.standardized
        hasher.combine(false)
        hasher.combine(standardized.origin.x)
        hasher.combine(standardized.origin.y)
        hasher.combine(standardized.size.width)
        hasher.combine(standardized.size.height)
      }
    }
  }

  /// Metadata for each tracked object.
  public let trackedObjects: [TrackedObject]

  /// Output masks in the format configured by `MaskTrackerOptions.maskType` (empty when
  /// `maskType == .none` or when no objects are tracked).
  ///
  /// For guaranteed-opaque mask formats (`.objectMasks`, and `.categoryMask` when all colors have
  /// `a >= 1.0`) on GPU-accelerated Apple builds, masks may retain a GPU-backed `32BGRA`
  /// `CVPixelBuffer` (`mask.pixelBuffer != nil`, `mask.rgbaData == nil`) to avoid a per-frame CPU
  /// readback. `.packedBinaryMasks`, translucent `.categoryMask`, and CPU/macOS masks are copied
  /// into `mask.rgbaData`; `.rawLogits` masks are copied into `mask.floatData`.
  public let masks: [MPImage]

  /// Region of interest used for tracking the next frame, in normalized coordinates (origin
  /// top-left).
  public let roi: CGRect

  /// Region of interest used to process this frame, in normalized coordinates (origin top-left).
  /// `.rawLogits` masks are relative to `prevROI`.
  public let prevROI: CGRect

  /// Timestamp of the frame this result belongs to, in milliseconds.
  public let timestampInMilliseconds: Int

  /// Creates a tracking result from tracked objects, masks, ROIs, and timestamp.
  public init(
    trackedObjects: [TrackedObject],
    masks: [MPImage],
    roi: CGRect,
    prevROI: CGRect = .zero,
    timestampInMilliseconds: Int
  ) {
    self.trackedObjects = trackedObjects
    self.masks = masks
    self.roi = roi
    self.prevROI = prevROI
    self.timestampInMilliseconds = timestampInMilliseconds
  }

  /// Decodes all tracked objects and masks out of a C `MpMaskTrackerResult`, so the result stays
  /// valid after `MpMaskTrackerCloseResult`.
  ///
  /// When `retainPixelBufferMasks` is `true` and a C `SRGBA` mask is backed by a `32BGRA`
  /// `CVPixelBuffer`, the pixel buffer is retained zero-copy in `MPImage(pixelBuffer:)`; otherwise
  /// mask pixels are copied into CPU `rgbaData`/`floatData` storage.
  package init(
    cResult: MpMaskTrackerResult,
    retainPixelBufferMasks: Bool = true
  ) throws {
    let objects: [TrackedObject]
    if let cObjects = cResult.objects, cResult.objects_count > 0 {
      objects = UnsafeBufferPointer(
        start: cObjects, count: Int(cResult.objects_count)
      ).map { cObject in
        TrackedObject(
          id: Int(cObject.id),
          score: cObject.score,
          iouPrediction: cObject.iou_prediction,
          boundingBox: Self.cgRect(from: cObject.bounding_box)
        )
      }
    } else {
      objects = []
    }
    var masks: [MPImage] = []
    if let cMasks = cResult.masks, cResult.masks_count > 0 {
      masks.reserveCapacity(Int(cResult.masks_count))
      for cMask in UnsafeBufferPointer(start: cMasks, count: Int(cResult.masks_count)) {
        if let cMask {
          masks.append(
            try Self.decodeMaskImage(cMask, retainPixelBufferMasks: retainPixelBufferMasks))
        }
      }
    }
    self.init(
      trackedObjects: objects,
      masks: masks,
      roi: Self.cgRect(from: cResult.roi),
      prevROI: Self.cgRect(from: cResult.prev_roi),
      timestampInMilliseconds: Int(clamping: cResult.timestamp_ms)
    )
  }

  private static func cgRect(from rect: MpRectF) -> CGRect {
    CGRect(
      x: CGFloat(rect.left),
      y: CGFloat(rect.top),
      width: CGFloat(rect.right - rect.left),
      height: CGFloat(rect.bottom - rect.top)
    )
  }

  private static func decodeMaskImage(
    _ cImage: MpImagePtr,
    retainPixelBufferMasks: Bool
  ) throws -> MPImage {
    let width = Int(MpImageGetWidth(cImage))
    let height = Int(MpImageGetHeight(cImage))
    let (pixelCount, pixelOverflow) = width.multipliedReportingOverflow(by: height)
    guard width > 0, height > 0, !pixelOverflow else {
      throw TasksError.internalError("Invalid MaskTracker mask dimensions (\(width)x\(height)).")
    }
    let format = MpImageGetFormat(cImage)
    switch format {
    case kMpImageFormatSrgba:
      if retainPixelBufferMasks, let retainedPtr = MpImageRetainCVPixelBuffer(cImage) {
        let pixelBuffer = Unmanaged<CVPixelBuffer>.fromOpaque(retainedPtr).takeRetainedValue()
        let pixelFormat = CVPixelBufferGetPixelFormatType(pixelBuffer)
        if pixelFormat == kCVPixelFormatType_32BGRA {
          return try MPImage(pixelBuffer: pixelBuffer)
        }
      }
      let (byteCount, byteOverflow) = pixelCount.multipliedReportingOverflow(by: 4)
      guard !byteOverflow else {
        throw TasksError.internalError(
          "Invalid MaskTracker mask dimensions (\(width)x\(height)).")
      }
      var dataPtr: UnsafePointer<UInt8>?
      try MpStatus.check(defaultMessage: "Failed to read MaskTracker mask data.") { errorMessage in
        MpImageDataUint8(cImage, &dataPtr, &errorMessage)
      }
      guard let dataPtr else {
        throw TasksError.internalError("MaskTracker mask returned a null pixel buffer.")
      }
      let bytes = Array(UnsafeBufferPointer(start: dataPtr, count: byteCount))
      return try MPImage(rgbaData: bytes, width: width, height: height)
    case kMpImageFormatVec32F1:
      var dataPtr: UnsafePointer<Float>?
      try MpStatus.check(defaultMessage: "Failed to read MaskTracker mask logits.") {
        errorMessage in
        MpImageDataFloat32(cImage, &dataPtr, &errorMessage)
      }
      guard let dataPtr else {
        throw TasksError.internalError("MaskTracker mask returned a null float buffer.")
      }
      let floats = Array(UnsafeBufferPointer(start: dataPtr, count: pixelCount))
      return try MPImage(floatData: floats, width: width, height: height)
    default:
      throw TasksError.internalError(
        "Unexpected C MpImage format (\(format.rawValue)) for MaskTracker mask; expected SRGBA or VEC32F1."
      )
    }
  }
}
