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
import MediaPipeTasksHolisticLandmarker
import RealModule
import Testing

struct HolisticLandmarkerSmokeTests {

  @Test func `options and handler coverage`() {
    var options = HolisticLandmarkerOptions()
    options.runningMode = .liveStream
    options.minFaceDetectionConfidence = 0.6
    options.minFaceSuppressionThreshold = 0.4
    options.minFacePresenceConfidence = 0.6
    options.minPoseDetectionConfidence = 0.6
    options.minPoseSuppressionThreshold = 0.4
    options.minPosePresenceConfidence = 0.6
    options.outputFaceBlendshapes = true
    options.outputPoseSegmentationMasks = true
    options.minHandLandmarksConfidence = 0.6
    options.liveStreamResultHandler = { _, _ in }

    #expect(options.liveStreamResultHandler != nil)
    #expect(options.runningMode == .liveStream)
    #expect(
      options.minFaceDetectionConfidence.isApproximatelyEqual(to: 0.6, absoluteTolerance: 1e-3))
    #expect(
      options.minFaceSuppressionThreshold.isApproximatelyEqual(to: 0.4, absoluteTolerance: 1e-3))
    #expect(
      options.minFacePresenceConfidence.isApproximatelyEqual(to: 0.6, absoluteTolerance: 1e-3))
    #expect(
      options.minPoseDetectionConfidence.isApproximatelyEqual(to: 0.6, absoluteTolerance: 1e-3))
    #expect(
      options.minPoseSuppressionThreshold.isApproximatelyEqual(to: 0.4, absoluteTolerance: 1e-3))
    #expect(
      options.minPosePresenceConfidence.isApproximatelyEqual(to: 0.6, absoluteTolerance: 1e-3))
    #expect(options.outputFaceBlendshapes == true)
    #expect(options.outputPoseSegmentationMasks == true)
    #expect(
      options.minHandLandmarksConfidence.isApproximatelyEqual(to: 0.6, absoluteTolerance: 1e-3))
  }

  @Test func `runtime registration and initialization`() throws {
    var options = HolisticLandmarkerOptions()
    options.baseOptions.modelAssetPath =
      "/nonexistent/holistic_landmarker.task"

    let optionsError = try #require(throws: TasksError.self) {
      try HolisticLandmarker(options: options)
    }
    #expect((optionsError as NSError).domain == TasksError.errorDomain)
    #expect(optionsError.code == .invalidArgument || optionsError.code == .notFound)
    #expect(
      optionsError.localizedDescription.contains("Unable to open file") == true,
      "Unexpected error: \(optionsError.localizedDescription)"
    )

    let modelPathError = try #require(throws: TasksError.self) {
      try HolisticLandmarker(modelPath: "/nonexistent/holistic_landmarker.task")
    }
    #expect((modelPathError as NSError).domain == TasksError.errorDomain)
    #expect(modelPathError.code == .invalidArgument || modelPathError.code == .notFound)
  }

  @Test func `execution method signatures compile`() {
    let _:
      (HolisticLandmarker) -> (MPImage, ImageProcessingOptions?) throws ->
        HolisticLandmarkerResult =
        HolisticLandmarker.detect(image:imageProcessingOptions:)
    let _:
      (HolisticLandmarker) -> (MPImage, Int, ImageProcessingOptions?) throws ->
        HolisticLandmarkerResult =
        HolisticLandmarker.detect(
          videoFrame:timestampInMilliseconds:imageProcessingOptions:
        )
    let _:
      (HolisticLandmarker) -> (MPImage, Int, ImageProcessingOptions?) throws ->
        Void =
        HolisticLandmarker.detectAsync(
          image:timestampInMilliseconds:imageProcessingOptions:
        )
    let _: (HolisticLandmarker, MPImage) throws -> HolisticLandmarkerResult = {
      try $0.detect(image: $1)
    }
    let _: (HolisticLandmarker, MPImage, Int) throws -> HolisticLandmarkerResult = {
      try $0.detect(videoFrame: $1, timestampInMilliseconds: $2)
    }
    let _: (HolisticLandmarker, MPImage, Int) throws -> Void = {
      try $0.detectAsync(image: $1, timestampInMilliseconds: $2)
    }
  }

  @Test func `result container types`() throws {
    let normalizedLandmark = NormalizedLandmark(
      x: 0.1,
      y: 0.2,
      z: 0.3,
      visibility: 0.9,
      presence: 0.8
    )
    #expect(normalizedLandmark.x.isApproximatelyEqual(to: 0.1, absoluteTolerance: 1e-3))
    #expect(normalizedLandmark.y.isApproximatelyEqual(to: 0.2, absoluteTolerance: 1e-3))
    #expect(normalizedLandmark.z.isApproximatelyEqual(to: 0.3, absoluteTolerance: 1e-3))
    let normalizedVisibility = try #require(normalizedLandmark.visibility)
    #expect(normalizedVisibility.isApproximatelyEqual(to: 0.9, absoluteTolerance: 1e-3))
    let normalizedPresence = try #require(normalizedLandmark.presence)
    #expect(normalizedPresence.isApproximatelyEqual(to: 0.8, absoluteTolerance: 1e-3))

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

    let result = HolisticLandmarkerResult(
      faceLandmarks: [normalizedLandmark],
      faceBlendshapes: nil,
      poseLandmarks: [normalizedLandmark],
      poseWorldLandmarks: [worldLandmark],
      poseSegmentationMask: nil,
      leftHandLandmarks: [normalizedLandmark],
      leftHandWorldLandmarks: [worldLandmark],
      rightHandLandmarks: [normalizedLandmark],
      rightHandWorldLandmarks: [worldLandmark],
      timestampInMilliseconds: 1000
    )
    #expect(result.faceLandmarks.count == 1)
    #expect(result.faceBlendshapes == nil)
    #expect(result.poseLandmarks.count == 1)
    #expect(result.poseWorldLandmarks.count == 1)
    #expect(result.poseSegmentationMask == nil)
    #expect(result.leftHandLandmarks.count == 1)
    #expect(result.leftHandWorldLandmarks.count == 1)
    #expect(result.rightHandLandmarks.count == 1)
    #expect(result.rightHandWorldLandmarks.count == 1)
    #expect(result.timestampInMilliseconds == 1000)
  }
}
