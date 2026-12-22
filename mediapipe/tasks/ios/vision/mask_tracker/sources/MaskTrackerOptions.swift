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

import Foundation
package import third_party_mediapipe_tasks_c_vision_core_image
package import third_party_mediapipe_tasks_c_vision_mask_tracker_mask_tracker_lib

#if !MEDIAPIPE_SINGLE_MODULE
  @_exported import MediaPipeTasksCore
  @_exported import MediaPipeTasksVisionCore
#endif

/// Output mask type for `MaskTracker`.
@frozen public enum MaskTrackerMaskType: Int, Sendable, Equatable, Hashable, CaseIterable {
  /// No masks, only per-object metadata (`MaskTrackerResult.masks` is empty).
  case none = 0

  /// One opaque binary mask per tracked object (`255` = object, `0` = background in R/G/B,
  /// `255` in A). `masks[i]` corresponds to `trackedObjects[i]`. On GPU-accelerated Apple builds,
  /// masks may be backed by a `32BGRA` `CVPixelBuffer` (`mask.pixelBuffer != nil`,
  /// `mask.rgbaData == nil`) rather than CPU `rgbaData`.
  case objectMasks = 1

  /// A single color-coded mask for all tracked objects in `masks[0]` (empty when no objects are
  /// tracked). Background pixels are opaque black; object colors come from
  /// `MaskTrackerOptions.maskColors` or an opaque default palette. On GPU-accelerated Apple builds
  /// with all-opaque colors (`a >= 1.0`), the mask may be backed by a `32BGRA` `CVPixelBuffer`
  /// (`mask.pixelBuffer != nil`, `mask.rgbaData == nil`); translucent colors always use straight-
  /// alpha CPU `rgbaData`.
  case categoryMask = 2

  /// Packs up to 4 binary masks into the R, G, B, A channels of each straight-alpha RGBA8 CPU
  /// image (`mask.rgbaData != nil`), outputting `(N + 3) / 4` images in `masks`.
  case packedBinaryMasks = 3

  /// Advanced: raw low-res mask logits from the mask decoder as one single-channel float32
  /// (`VEC32F1`) image per tracked object in `masks`. Logits are relative to
  /// `MaskTrackerResult.prevROI`, not `roi`.
  case rawLogits = 4

  package var cMaskType: MpMaskTrackerMaskType {
    switch self {
    case .none: return MP_MASK_TRACKER_MASK_TYPE_NONE
    case .objectMasks: return MP_MASK_TRACKER_MASK_TYPE_OBJECT_MASKS
    case .categoryMask: return MP_MASK_TRACKER_MASK_TYPE_CATEGORY_MASK
    case .packedBinaryMasks: return MP_MASK_TRACKER_MASK_TYPE_PACKED_BINARY_MASKS
    case .rawLogits: return MP_MASK_TRACKER_MASK_TYPE_RAW_LOGITS
    }
  }
}

/// RGBA color with components in `0.0...1.0`, used for `MaskTrackerOptions.maskColors`.
public struct MaskTrackerMaskColor: Sendable, Equatable, Hashable {
  public var r: Float
  public var g: Float
  public var b: Float
  public var a: Float

  public init(r: Float, g: Float, b: Float, a: Float) {
    self.r = r
    self.g = g
    self.b = b
    self.a = a
  }
}

/// Options for configuring a `MaskTracker` task.
///
/// Not `Equatable` or `Hashable` because `liveStreamResultHandler` is a closure.
public struct MaskTrackerOptions: Sendable {
  /// Receives asynchronous `.liveStream` tracking results (or errors) with their input timestamp on
  /// a private serial queue.
  public typealias LiveStreamResultHandler =
    @Sendable (Result<MaskTrackerResult, any Error>, _ timestampInMilliseconds: Int) -> Void

  /// Base options for model loading and hardware acceleration delegation.
  ///
  /// The model must be a `.xpak` model package or a MediaPipe `.task` bundle that contains it as
  /// `mask_tracker.xpak`.
  public var baseOptions: BaseOptions

  /// Execution mode of the tracker: `.video` (default) or `.liveStream`. `.image` is unsupported.
  public var runningMode: VisionRunningMode

  /// Output mask type. Defaults to `.objectMasks`.
  public var maskType: MaskTrackerMaskType

  /// Optional per-object RGBA colors in `0.0...1.0` for `.categoryMask`. Colors repeat if fewer
  /// than the number of tracked objects; when empty, a default palette is used. Ignored for other
  /// mask types.
  public var maskColors: [MaskTrackerMaskColor]

  /// Whether to track a region of interest around the tracked objects. Defaults to `true`.
  public var enableROITracking: Bool

  /// Optional writable directory for persisting compiled model caches across sessions (for example,
  /// GPU serialization caches and Apple CoreAI NPU caches on iOS/macOS). Must already exist when
  /// non-empty; `nil` or empty disables disk caching. Callers should pass an app-/model-version-
  /// scoped directory (for example, a build-versioned subdirectory under `Library/Caches` on iOS)
  /// so caches are invalidated across app updates, model swaps, or rollbacks.
  public var cacheDirectory: String?

  /// Handler for `.liveStream` results. Must be non-`nil` if and only if
  /// `runningMode == .liveStream`.
  public var liveStreamResultHandler: LiveStreamResultHandler?

  /// Creates options for video object tracking.
  public init(
    baseOptions: BaseOptions = BaseOptions(),
    runningMode: VisionRunningMode = .video,
    maskType: MaskTrackerMaskType = .objectMasks,
    maskColors: [MaskTrackerMaskColor] = [],
    enableROITracking: Bool = true,
    cacheDirectory: String? = nil,
    liveStreamResultHandler: LiveStreamResultHandler? = nil
  ) {
    self.baseOptions = baseOptions
    self.runningMode = runningMode
    self.maskType = maskType
    self.maskColors = maskColors
    self.enableROITracking = enableROITracking
    self.cacheDirectory = cacheDirectory
    self.liveStreamResultHandler = liveStreamResultHandler
  }

  /// Invokes `body` with a C `MpMaskTrackerOptions` struct whose pointer fields remain valid for
  /// the duration of the closure call.
  package func withCOptions<Result>(
    liveStreamContext: VisionLiveStreamContext<MpMaskTrackerResult>?,
    _ body: (inout MpMaskTrackerOptions) throws -> Result
  ) rethrows -> Result {
    let cMaskColors = maskColors.map {
      MpMaskTrackerMaskColor(r: $0.r, g: $0.g, b: $0.b, a: $0.a)
    }
    let nonEmptyCacheDirectory = (cacheDirectory?.isEmpty == false) ? cacheDirectory : nil
    return try cMaskColors.withUnsafeBufferPointer { colorsBuffer in
      try baseOptions.withCOptions { cBaseOptions in
        try nonEmptyCacheDirectory.withCString { cacheDirPtr in
          var cOptions = MpMaskTrackerOptions()
          cOptions.base_options = cBaseOptions
          cOptions.running_mode = runningMode.cRunningMode
          cOptions.mask_type = maskType.cMaskType
          cOptions.mask_colors = colorsBuffer.baseAddress
          cOptions.mask_colors_count = UInt32(colorsBuffer.count)
          cOptions.enable_roi_tracking = enableROITracking
          cOptions.cache_dir = cacheDirPtr
          if let liveStreamContext {
            cOptions.result_callback = {
              VisionLiveStreamContext.receive(
                userData: $0, status: $1, errorMessage: $2, result: $3,
                image: $4, timestampMs: $5)
            }
            cOptions.result_callback_user_data = liveStreamContext.userData
          }
          // `result_callback_user_data` does not retain the context.
          return try withExtendedLifetime(liveStreamContext) { try body(&cOptions) }
        }
      }
    }
  }
}
