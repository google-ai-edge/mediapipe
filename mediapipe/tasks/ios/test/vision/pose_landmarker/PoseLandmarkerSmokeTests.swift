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
import MediaPipeTasksPoseLandmarker
import RealModule
import Testing

struct PoseLandmarkerSmokeTests {

  @Test func `options and handler coverage`() {
    var options = PoseLandmarkerOptions()
    options.runningMode = .liveStream
    options.numPoses = 2
    options.minPoseDetectionConfidence = 0.6
    options.minPosePresenceConfidence = 0.6
    options.minTrackingConfidence = 0.6
    options.outputSegmentationMasks = true
    options.liveStreamResultHandler = { _, _ in }

    #expect(options.liveStreamResultHandler != nil)
    #expect(options.runningMode == .liveStream)
    #expect(options.numPoses == 2)
    #expect(
      options.minPoseDetectionConfidence.isApproximatelyEqual(to: 0.6, absoluteTolerance: 1e-3)
    )
    #expect(
      options.minPosePresenceConfidence.isApproximatelyEqual(to: 0.6, absoluteTolerance: 1e-3)
    )
    #expect(options.minTrackingConfidence.isApproximatelyEqual(to: 0.6, absoluteTolerance: 1e-3))
    #expect(options.outputSegmentationMasks == true)
  }

  @Test func `runtime registration and initialization`() throws {
    var options = PoseLandmarkerOptions()
    options.baseOptions.modelAssetPath = "/nonexistent/pose_landmarker.task"

    let optionsError = try #require(throws: TasksError.self) {
      _ = try PoseLandmarker(options: options)
    }
    #expect((optionsError as NSError).domain == TasksError.errorDomain)
    #expect(optionsError.code == .invalidArgument || optionsError.code == .notFound)
    #expect(
      optionsError.localizedDescription.contains("Unable to open file") == true,
      "Unexpected error: \(optionsError.localizedDescription)"
    )

    let pathError = try #require(throws: TasksError.self) {
      _ = try PoseLandmarker(modelPath: "/nonexistent/pose_landmarker.task")
    }
    #expect((pathError as NSError).domain == TasksError.errorDomain)
    #expect(pathError.code == .invalidArgument || pathError.code == .notFound)
  }

  @Test func `execution method signatures compile`() {
    let _:
      (PoseLandmarker) -> (MPImage, ImageProcessingOptions?) throws ->
        PoseLandmarkerResult =
        PoseLandmarker.detect(image:imageProcessingOptions:)
    let _:
      (PoseLandmarker) -> (MPImage, Int, ImageProcessingOptions?) throws ->
        PoseLandmarkerResult =
        PoseLandmarker.detect(
          videoFrame:timestampInMilliseconds:imageProcessingOptions:
        )
    let _:
      (PoseLandmarker) -> (MPImage, Int, ImageProcessingOptions?) throws ->
        Void =
        PoseLandmarker.detectAsync(
          image:timestampInMilliseconds:imageProcessingOptions:
        )
    let _: (PoseLandmarker, MPImage) throws -> PoseLandmarkerResult = {
      try $0.detect(image: $1)
    }
    let _: (PoseLandmarker, MPImage, Int) throws -> PoseLandmarkerResult = {
      try $0.detect(videoFrame: $1, timestampInMilliseconds: $2)
    }
    let _: (PoseLandmarker, MPImage, Int) throws -> Void = {
      try $0.detectAsync(image: $1, timestampInMilliseconds: $2)
    }
  }

  @Test func `result container types`() throws {
    let landmark = NormalizedLandmark(
      x: 0.1,
      y: 0.2,
      z: 0.3,
      visibility: 0.9,
      presence: 0.8
    )
    #expect(landmark.x.isApproximatelyEqual(to: 0.1, absoluteTolerance: 1e-3))
    #expect(landmark.y.isApproximatelyEqual(to: 0.2, absoluteTolerance: 1e-3))
    #expect(landmark.z.isApproximatelyEqual(to: 0.3, absoluteTolerance: 1e-3))
    let visibility = try #require(landmark.visibility)
    #expect(visibility.isApproximatelyEqual(to: 0.9, absoluteTolerance: 1e-3))
    let presence = try #require(landmark.presence)
    #expect(presence.isApproximatelyEqual(to: 0.8, absoluteTolerance: 1e-3))

    let worldLandmark = Landmark(
      x: 1.0,
      y: 2.0,
      z: 3.0,
      visibility: 0.9,
      presence: 0.8
    )
    #expect(worldLandmark.x.isApproximatelyEqual(to: 1.0, absoluteTolerance: 1e-3))
    #expect(worldLandmark.y.isApproximatelyEqual(to: 2.0, absoluteTolerance: 1e-3))
    #expect(worldLandmark.z.isApproximatelyEqual(to: 3.0, absoluteTolerance: 1e-3))
    let worldVisibility = try #require(worldLandmark.visibility)
    #expect(worldVisibility.isApproximatelyEqual(to: 0.9, absoluteTolerance: 1e-3))
    let worldPresence = try #require(worldLandmark.presence)
    #expect(worldPresence.isApproximatelyEqual(to: 0.8, absoluteTolerance: 1e-3))

    let result = PoseLandmarkerResult(
      landmarks: [[landmark]],
      worldLandmarks: [[worldLandmark]],
      segmentationMasks: nil,
      timestampInMilliseconds: 1000
    )
    #expect(result.landmarks.count == 1)
    #expect(result.worldLandmarks.count == 1)
    #expect(result.segmentationMasks == nil)
    #expect(result.timestampInMilliseconds == 1000)
  }

  @Test func `topology connections`() {
    #expect(PoseLandmarker.poseLandmarks.isEmpty == false)
  }
}
