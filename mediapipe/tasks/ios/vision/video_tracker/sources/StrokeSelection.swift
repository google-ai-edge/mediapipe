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
package import third_party_mediapipe_tasks_c_components_containers_keypoint
package import third_party_mediapipe_tasks_c_vision_video_tracker_video_tracker_lib

#if !MEDIAPIPE_SINGLE_MODULE
  @_exported import MediaPipeTasksCore
#endif

/// Selects an object to track with strokes, for example drawn by the user on the image.
///
/// - Important: Only models with stroke inputs use the strokes as drawn (see
///   `VideoTracker.supportsStrokes`). Other models, including EdgeTAM, emulate strokes with up to 8
///   points sampled along the positive strokes. The sampled points can select a part of an object
///   where a continuous stroke would select the whole object. Negative strokes have no effect, so
///   they cannot remove a part of a selection, and a selection without a positive stroke is
///   rejected.
public struct StrokeSelection: Sendable, Equatable, Hashable {
  /// A stroke drawn on the image: the line through `points`, or a dot if there is a single point.
  public struct Stroke: Sendable, Equatable, Hashable {
    /// The points of the stroke, normalized to `[0.0, 1.0]` with the origin at the top-left corner.
    public let points: [CGPoint]

    /// Creates a stroke through `points`.
    public init(points: [CGPoint]) {
      self.points = points
    }
  }

  /// Strokes that lie on the object.
  public let positiveStrokes: [Stroke]

  /// Strokes that lie on the background.
  public let negativeStrokes: [Stroke]

  /// Creates a selection with a single positive stroke through `points`.
  ///
  /// - Throws: `TasksError.invalidArgument` if `points` is empty.
  public init(positiveStroke points: [CGPoint]) throws {
    try self.init(positiveStrokes: [Stroke(points: points)])
  }

  /// Creates a selection with positive and/or negative strokes.
  ///
  /// - Throws: `TasksError.invalidArgument` if no stroke has a point.
  public init(positiveStrokes: [Stroke] = [], negativeStrokes: [Stroke] = []) throws {
    guard
      positiveStrokes.contains(where: { !$0.points.isEmpty })
        || negativeStrokes.contains(where: { !$0.points.isEmpty })
    else {
      throw TasksError.invalidArgument(
        "StrokeSelection requires at least one stroke with a point."
      )
    }
    self.positiveStrokes = positiveStrokes
    self.negativeStrokes = negativeStrokes
  }

  /// Invokes `body` with a C `MpVideoTrackerStrokeSelection` struct whose pointer fields remain
  /// valid for the duration of the closure call.
  package func withCStrokes<Result>(
    _ body: (UnsafePointer<MpVideoTrackerStrokeSelection>) throws -> Result
  ) rethrows -> Result {
    // The C strokes point into one array with the points of all strokes.
    let strokes = positiveStrokes + negativeStrokes
    let cPoints = strokes.flatMap { stroke in
      stroke.points.map {
        MpNormalizedKeypoint(
          x: Float($0.x),
          y: Float($0.y),
          label: nil,
          score: 0,
          has_score: false
        )
      }
    }
    return try cPoints.withUnsafeBufferPointer { pointsBuffer in
      var offset = 0
      let cStrokes = strokes.map { stroke in
        defer { offset += stroke.points.count }
        return MpVideoTrackerStroke(
          points: stroke.points.isEmpty ? nil : pointsBuffer.baseAddress.map { $0 + offset },
          points_count: UInt32(stroke.points.count)
        )
      }
      return try cStrokes.withUnsafeBufferPointer { strokesBuffer in
        var cSelection = MpVideoTrackerStrokeSelection()
        if !positiveStrokes.isEmpty {
          cSelection.positive_strokes = strokesBuffer.baseAddress
          cSelection.positive_strokes_count = UInt32(positiveStrokes.count)
        }
        if !negativeStrokes.isEmpty {
          cSelection.negative_strokes = strokesBuffer.baseAddress.map {
            $0 + positiveStrokes.count
          }
          cSelection.negative_strokes_count = UInt32(negativeStrokes.count)
        }
        return try withUnsafePointer(to: cSelection, body)
      }
    }
  }
}
