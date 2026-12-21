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
import MediaPipeTasksFaceDetector
import RealModule
import Testing

struct FaceDetectorSmokeTests {

  @Test func `options and delegate coverage`() {
    var options = FaceDetectorOptions()
    options.runningMode = .liveStream
    options.minDetectionConfidence = 0.7
    options.minSuppressionThreshold = 0.4
    options.liveStreamResultHandler = { _, _ in }

    #expect(options.liveStreamResultHandler != nil)
    #expect(options.runningMode == .liveStream)
    #expect(options.minDetectionConfidence.isApproximatelyEqual(to: 0.7, absoluteTolerance: 1e-3))
    #expect(options.minSuppressionThreshold.isApproximatelyEqual(to: 0.4, absoluteTolerance: 1e-3))
  }

  @Test func `runtime registration and initialization`() throws {
    var options = FaceDetectorOptions()
    options.baseOptions.modelAssetPath = "/nonexistent/face_detector.task"

    let optionsError = try #require(throws: (any Error).self) {
      try FaceDetector(options: options)
    }
    let optionsNSError = optionsError as NSError
    #expect(optionsNSError.domain == TasksError.errorDomain)
    #expect(
      optionsNSError.code == TasksErrorCode.invalidArgument.rawValue
        || optionsNSError.code == TasksErrorCode.notFound.rawValue
    )
    #expect(
      optionsNSError.localizedDescription.contains("Unable to open file") == true,
      "Unexpected error: \(optionsNSError.localizedDescription)"
    )

    let modelPathError = try #require(throws: (any Error).self) {
      try FaceDetector(modelPath: "/nonexistent/face_detector.task")
    }
    let modelPathNSError = modelPathError as NSError
    #expect(modelPathNSError.domain == TasksError.errorDomain)
    #expect(
      modelPathNSError.code == TasksErrorCode.invalidArgument.rawValue
        || modelPathNSError.code == TasksErrorCode.notFound.rawValue
    )
  }

  @Test func `execution method signatures compile`() {
    let _:
      (FaceDetector) -> (MPImage, ImageProcessingOptions?) throws ->
        FaceDetectorResult =
        FaceDetector.detect(image:imageProcessingOptions:)
    let _:
      (FaceDetector) -> (MPImage, Int, ImageProcessingOptions?) throws ->
        FaceDetectorResult =
        FaceDetector.detect(videoFrame:timestampInMilliseconds:imageProcessingOptions:)
    let _: (FaceDetector) -> (MPImage, Int, ImageProcessingOptions?) throws -> Void =
      FaceDetector.detectAsync(image:timestampInMilliseconds:imageProcessingOptions:)
  }

  @Test func `result container types`() throws {
    let keypoint = NormalizedKeypoint(
      location: CGPoint(x: 0.5, y: 0.5),
      label: "nose_tip",
      score: 0.9
    )
    #expect(keypoint.location.x.isApproximatelyEqual(to: 0.5, absoluteTolerance: 1e-3))
    #expect(keypoint.location.y.isApproximatelyEqual(to: 0.5, absoluteTolerance: 1e-3))
    #expect(keypoint.label == "nose_tip")
    let score = try #require(keypoint.score)
    #expect(score.isApproximatelyEqual(to: 0.9, absoluteTolerance: 1e-3))

    let category = ResultCategory(
      index: 0,
      score: 0.9,
      categoryName: "face",
      displayName: "Face"
    )
    #expect(category.index == 0)
    #expect(category.score.isApproximatelyEqual(to: 0.9, absoluteTolerance: 1e-3))
    #expect(category.categoryName == "face")
    #expect(category.displayName == "Face")

    let detection = Detection(
      categories: [category],
      boundingBox: CGRect(x: 0, y: 0, width: 100, height: 100),
      keypoints: [keypoint]
    )
    #expect(detection.categories.count == 1)
    #expect(detection.boundingBox.origin.x == 0)
    #expect(detection.boundingBox.origin.y == 0)
    #expect(detection.boundingBox.size.width == 100)
    #expect(detection.boundingBox.size.height == 100)
    let unwrappedKeypoints = try #require(detection.keypoints)
    #expect(unwrappedKeypoints.count == 1)

    let result = FaceDetectorResult(
      detections: [detection],
      timestampInMilliseconds: 1000
    )
    #expect(result.detections.count == 1)
    #expect(result.timestampInMilliseconds == 1000)
  }
}
