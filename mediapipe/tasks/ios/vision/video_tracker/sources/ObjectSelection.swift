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
package import third_party_mediapipe_tasks_c_components_containers_rect
package import third_party_mediapipe_tasks_c_vision_video_tracker_video_tracker_lib

#if !MEDIAPIPE_SINGLE_MODULE
  @_exported import MediaPipeTasksComponents
  @_exported import MediaPipeTasksCore
  @_exported import MediaPipeTasksVisionCore
#endif

/// Selects an object to track with positive/negative points and/or a bounding box.
///
/// At least one of `positivePoints`, `negativePoints`, or `box` must be set. At most 8 points
/// total are supported; a box counts as 2 points. Coordinates are normalized to `[0.0, 1.0]` with
/// the origin at the top-left corner. `NormalizedKeypoint.label` and `NormalizedKeypoint.score`
/// are ignored.
public struct ObjectSelection: Sendable, Equatable {
  /// Points on the object to include in normalized coordinates.
  public let positivePoints: [NormalizedKeypoint]

  /// Points outside the object to exclude in normalized coordinates.
  public let negativePoints: [NormalizedKeypoint]

  /// Normalized bounding box around the object (`minX < maxX` and `minY < maxY`), or `nil`.
  public let box: CGRect?

  /// Creates a selection with a single positive point on the object.
  public init(positivePoint: CGPoint) {
    self.positivePoints = [NormalizedKeypoint(location: positivePoint)]
    self.negativePoints = []
    self.box = nil
  }

  /// Creates a selection with positive/negative points and/or an optional bounding box.
  ///
  /// - Throws: `TasksError.invalidArgument` if both point arrays are empty and `box` is `nil`.
  public init(
    positivePoints: [NormalizedKeypoint] = [],
    negativePoints: [NormalizedKeypoint] = [],
    box: CGRect? = nil
  ) throws {
    guard !positivePoints.isEmpty || !negativePoints.isEmpty || box != nil else {
      throw TasksError.invalidArgument(
        "ObjectSelection requires at least one point or a bounding box."
      )
    }
    self.positivePoints = positivePoints
    self.negativePoints = negativePoints
    self.box = box
  }

  /// Creates a selection with a normalized bounding box around the object.
  public init(box: CGRect) {
    self.positivePoints = []
    self.negativePoints = []
    self.box = box
  }

  /// Invokes `body` with a C `MpVideoTrackerObjectSelection` struct whose pointer fields remain
  /// valid for the duration of the closure call.
  package func withCSelection<Result>(
    _ body: (UnsafePointer<MpVideoTrackerObjectSelection>) throws -> Result
  ) throws -> Result {
    let cPositivePoints = positivePoints.map {
      MpNormalizedKeypoint(
        x: Float($0.location.x),
        y: Float($0.location.y),
        label: nil,
        score: 0,
        has_score: false
      )
    }
    let cNegativePoints = negativePoints.map {
      MpNormalizedKeypoint(
        x: Float($0.location.x),
        y: Float($0.location.y),
        label: nil,
        score: 0,
        has_score: false
      )
    }
    return try cPositivePoints.withUnsafeBufferPointer { posBuffer in
      try cNegativePoints.withUnsafeBufferPointer { negBuffer in
        var cSelection = MpVideoTrackerObjectSelection()
        cSelection.positive_points = posBuffer.baseAddress
        cSelection.positive_points_count = UInt32(posBuffer.count)
        cSelection.negative_points = negBuffer.baseAddress
        cSelection.negative_points_count = UInt32(negBuffer.count)
        if let box {
          cSelection.has_box = true
          cSelection.box = MpRectF(
            left: Float(box.minX),
            top: Float(box.minY),
            bottom: Float(box.maxY),
            right: Float(box.maxX)
          )
        }
        return try withUnsafePointer(to: cSelection, body)
      }
    }
  }
}

extension ObjectSelection: Hashable {
  public func hash(into hasher: inout Hasher) {
    hasher.combine(positivePoints)
    hasher.combine(negativePoints)
    if let box {
      hasher.combine(true)
      if box.isNull {
        hasher.combine(true)
      } else {
        let standardized = box.standardized
        hasher.combine(false)
        hasher.combine(standardized.origin.x)
        hasher.combine(standardized.origin.y)
        hasher.combine(standardized.size.width)
        hasher.combine(standardized.size.height)
      }
    } else {
      hasher.combine(false)
    }
  }
}
