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
package import third_party_mediapipe_tasks_c_core_mp_status
package import third_party_mediapipe_tasks_c_vision_core_image
package import third_party_mediapipe_tasks_c_vision_video_tracker_video_tracker_lib

#if !MEDIAPIPE_SINGLE_MODULE
  @_exported import MediaPipeTasksCore
  @_exported import MediaPipeTasksVisionCore
#endif

/// Tracks objects across video frames. Objects are selected with points, a box, a binary mask, or
/// strokes.
///
/// - Note: This class is not thread-safe. Concurrent callers should serialize access (for example,
///   by isolating an instance inside a Swift `actor`).
public final class VideoTracker {
  private let cTracker: MpVideoTrackerPtr
  private let runner: VisionTaskRunner
  /// Receives live-stream results. The C task keeps an unretained pointer to it until
  /// `MpVideoTrackerClose` returns in `deinit`.
  private let liveStreamContext: VisionLiveStreamContext<MpVideoTrackerResult>?

  /// Whether the model has stroke inputs. If so, strokes are used as drawn, and strokes passed to
  /// `updateObject(id:strokes:)` refine the latest mask of the object. Otherwise (for example
  /// EdgeTAM) strokes are emulated with points sampled along the positive strokes, with the limits
  /// described at `StrokeSelection`.
  public let supportsStrokes: Bool

  /// Creates a video tracker from `options`.
  ///
  /// - Throws: `TasksError` if `options` are inconsistent or model initialization fails.
  public init(options: VideoTrackerOptions) throws {
    guard options.runningMode != .image else {
      throw TasksError.invalidArgument("VideoTracker does not support .image running mode.")
    }
    let runner = try VisionTaskRunner(
      baseOptions: options.baseOptions,
      runningMode: options.runningMode,
      hasLiveStreamHandler: options.liveStreamResultHandler != nil
    )
    let liveStreamContext = options.liveStreamResultHandler.map { handler in
      VisionLiveStreamContext<MpVideoTrackerResult>(
        queueLabelSuffix: "videoTracker",
        decode: { cResult, _, _ in
          try VideoTrackerResult(cResult: cResult.pointee)
        },
        handler: handler
      )
    }
    let cTracker: MpVideoTrackerPtr = try options.withCOptions(
      liveStreamContext: liveStreamContext
    ) { cOptions in
      var trackerPtr: MpVideoTrackerPtr?
      try MpStatus.check(defaultMessage: "Failed to create VideoTracker.") { errorMessage in
        MpVideoTrackerCreate(&cOptions, &trackerPtr, &errorMessage)
      }
      guard let trackerPtr else {
        throw TasksError.internalError("MpVideoTrackerCreate returned a null pointer.")
      }
      return trackerPtr
    }
    var supportsStrokes = false
    do {
      try MpStatus.check(defaultMessage: "Failed to read the stroke support of VideoTracker.") {
        errorMessage in
        MpVideoTrackerSupportsStrokes(cTracker, &supportsStrokes, &errorMessage)
      }
    } catch {
      // The C task keeps an unretained pointer to the context until it is closed, and the context
      // is not stored on `self` yet.
      withExtendedLifetime(liveStreamContext) {
        _ = MpVideoTrackerClose(cTracker, nil)
      }
      throw error
    }
    self.supportsStrokes = supportsStrokes
    self.cTracker = cTracker
    self.runner = runner
    self.liveStreamContext = liveStreamContext
  }

  /// Creates a video tracker in `.video` mode from a local `.task` or `.xpak` model file path.
  ///
  /// - Throws: `TasksError` if the model cannot be loaded or initialized.
  public convenience init(modelPath: String) throws {
    try self.init(
      options: VideoTrackerOptions(baseOptions: BaseOptions(modelAssetPath: modelPath)))
  }

  deinit {
    _ = MpVideoTrackerClose(cTracker, nil)
  }

  /// Starts tracking a new object with the given unique `id`, beginning with the next frame,
  /// using points and/or a bounding box.
  public func addObject(id: Int, selection: ObjectSelection) throws {
    let cId = try Self.cObjectId(id)
    try selection.withCSelection { cSelection in
      try MpStatus.check(defaultMessage: "Failed to add object to VideoTracker.") { errorMessage in
        MpVideoTrackerAddObject(cTracker, cId, cSelection, &errorMessage)
      }
    }
  }

  /// Starts tracking a new object with the given unique `id`, beginning with the next frame,
  /// using an 8-bit binary mask (non-zero in channel 0 = object).
  public func addObject(id: Int, mask: MPImage) throws {
    let cId = try Self.cObjectId(id)
    try Self.validateOrientation(of: mask)
    try mask.withCImage { cMask in
      try MpStatus.check(defaultMessage: "Failed to add object to VideoTracker.") { errorMessage in
        MpVideoTrackerAddObjectFromMask(cTracker, cId, cMask, &errorMessage)
      }
    }
  }

  /// Starts tracking a new object with the given unique `id`, beginning with the next frame, using
  /// strokes with at least one positive stroke.
  ///
  /// - Important: Models without stroke inputs, including EdgeTAM, only emulate strokes with points
  ///   sampled along the positive strokes, and ignore negative strokes. See `StrokeSelection` and
  ///   `supportsStrokes`.
  public func addObject(id: Int, strokes: StrokeSelection) throws {
    let cId = try Self.cObjectId(id)
    try strokes.withCStrokes { cStrokes in
      try MpStatus.check(defaultMessage: "Failed to add object to VideoTracker.") { errorMessage in
        MpVideoTrackerAddObjectFromStrokes(cTracker, cId, cStrokes, &errorMessage)
      }
    }
  }

  /// Restarts tracking the object with the given `id` from new points and/or a bounding box,
  /// beginning with the next frame. The object keeps its `id` and its place in the results.
  ///
  /// - Throws: `TasksError` with code `.notFound` if `id` is not tracked.
  public func updateObject(id: Int, selection: ObjectSelection) throws {
    let cId = try Self.cObjectId(id)
    try selection.withCSelection { cSelection in
      try MpStatus.check(defaultMessage: "Failed to update object of VideoTracker.") {
        errorMessage in
        MpVideoTrackerUpdateObject(cTracker, cId, cSelection, &errorMessage)
      }
    }
  }

  /// Restarts tracking the object with the given `id` from an 8-bit binary mask (non-zero in
  /// channel 0 = object), beginning with the next frame. The object keeps its `id` and its place in
  /// the results.
  ///
  /// - Throws: `TasksError` with code `.notFound` if `id` is not tracked.
  public func updateObject(id: Int, mask: MPImage) throws {
    let cId = try Self.cObjectId(id)
    try Self.validateOrientation(of: mask)
    try mask.withCImage { cMask in
      try MpStatus.check(defaultMessage: "Failed to update object of VideoTracker.") {
        errorMessage in
        MpVideoTrackerUpdateObjectFromMask(cTracker, cId, cMask, &errorMessage)
      }
    }
  }

  /// Updates the object with the given `id` with strokes, beginning with the next frame. The object
  /// keeps its `id` and its place in the results.
  ///
  /// With a model that has stroke inputs (see `supportsStrokes`), the strokes refine the latest
  /// mask of the object: positive strokes add to it, negative strokes remove from it. Pass all
  /// strokes of the current gesture, for example a stroke as it grows while the user draws it, not
  /// only its new part.
  ///
  /// - Important: Models without stroke inputs, including EdgeTAM, do not refine the mask. They
  ///   restart tracking from points sampled along the positive strokes: negative strokes have no
  ///   effect, so strokes cannot remove a part of the object.
  ///
  /// - Throws: `TasksError` with code `.notFound` if `id` is not tracked.
  public func updateObject(id: Int, strokes: StrokeSelection) throws {
    let cId = try Self.cObjectId(id)
    try strokes.withCStrokes { cStrokes in
      try MpStatus.check(defaultMessage: "Failed to update object of VideoTracker.") {
        errorMessage in
        MpVideoTrackerUpdateObjectFromStrokes(cTracker, cId, cStrokes, &errorMessage)
      }
    }
  }

  /// Stops tracking the object with the given `id`.
  public func removeObject(id: Int) throws {
    let cId = try Self.cObjectId(id)
    try MpStatus.check(defaultMessage: "Failed to remove object from VideoTracker.") {
      errorMessage in
      MpVideoTrackerRemoveObject(cTracker, cId, &errorMessage)
    }
  }

  /// Stops tracking all objects and resets the internal tracking state, including the timestamp
  /// monotonicity watermark so a new clip can start from timestamp `0`.
  ///
  /// In `.liveStream` mode, queued and undelivered results from frames submitted before `reset()`
  /// are dropped and will not be delivered to `liveStreamResultHandler`.
  public func reset() throws {
    try MpStatus.check(defaultMessage: "Failed to reset VideoTracker.") { errorMessage in
      MpVideoTrackerReset(cTracker, &errorMessage)
    }
    liveStreamContext?.invalidatePendingResults()
  }

  /// Tracks objects in a decoded video frame at monotonically increasing `timestampInMilliseconds`
  /// in `.video` running mode.
  public func track(
    videoFrame: MPImage,
    timestampInMilliseconds: Int
  ) throws -> VideoTrackerResult {
    try runner.validate(runningMode: .video)
    try Self.validateOrientation(of: videoFrame)
    let cTimestamp = try runner.cTimestamp(timestampInMilliseconds)
    var cResult = MpVideoTrackerResult()
    defer { MpVideoTrackerCloseResult(&cResult) }
    try videoFrame.withCImage { cImage in
      try MpStatus.check(defaultMessage: "Failed to track video frame.") { errorMessage in
        MpVideoTrackerTrackForVideo(cTracker, cImage, cTimestamp, &cResult, &errorMessage)
      }
    }
    return try VideoTrackerResult(cResult: cResult)
  }

  /// Sends a live-stream frame at monotonically increasing `timestampInMilliseconds` for
  /// asynchronous tracking in `.liveStream` running mode.
  ///
  /// Results are delivered to `VideoTrackerOptions.liveStreamResultHandler`.
  public func trackAsync(
    image: MPImage,
    timestampInMilliseconds: Int
  ) throws {
    try runner.validate(runningMode: .liveStream)
    try Self.validateOrientation(of: image)
    let cTimestamp = try runner.cTimestamp(timestampInMilliseconds)
    try image.withCImage { cImage in
      try MpStatus.check(defaultMessage: "Failed to send frame to VideoTracker.") { errorMessage in
        MpVideoTrackerTrackAsync(cTracker, cImage, cTimestamp, &errorMessage)
      }
    }
  }

  private static func cObjectId(_ id: Int) throws -> Int32 {
    guard let cId = Int32(exactly: id) else {
      throw TasksError.invalidArgument("Object id \(id) exceeds Int32 range.")
    }
    return cId
  }

  private static func validateOrientation(of image: MPImage) throws {
    guard image.orientation == .up else {
      throw TasksError.invalidArgument(
        "Unsupported MPImageOrientation (\(image.orientation.rawValue)); VideoTracker only "
          + "supports .up images."
      )
    }
  }
}
