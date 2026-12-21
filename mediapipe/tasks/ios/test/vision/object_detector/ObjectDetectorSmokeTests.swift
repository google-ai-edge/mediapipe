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
import MediaPipeTasksObjectDetector
import RealModule
import Testing

struct ObjectDetectorSmokeTests {

  @Test func `options and delegate coverage`() {
    var options = ObjectDetectorOptions()
    options.runningMode = .liveStream
    options.scoreThreshold = 0.5
    options.maxResults = 3
    options.displayNamesLocale = "en"
    options.categoryAllowlist = ["cat", "dog"]
    options.categoryDenylist = ["bird"]
    options.liveStreamResultHandler = { _, _ in }

    #expect(options.liveStreamResultHandler != nil)
    #expect(options.runningMode == .liveStream)
    #expect(options.scoreThreshold.isApproximatelyEqual(to: 0.5, absoluteTolerance: 1e-3))
    #expect(options.maxResults == 3)
    #expect(options.displayNamesLocale == "en")
    #expect(options.categoryAllowlist == ["cat", "dog"])
    #expect(options.categoryDenylist == ["bird"])
  }

  @Test func `runtime registration and initialization`() throws {
    var options = ObjectDetectorOptions()
    options.baseOptions.modelAssetPath = "/nonexistent/object_detector.task"

    let optionsError = try #require(throws: (any Error).self) {
      try ObjectDetector(options: options)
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
      try ObjectDetector(modelPath: "/nonexistent/object_detector.task")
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
      (ObjectDetector) -> (MPImage, ImageProcessingOptions?) throws ->
        ObjectDetectorResult =
        ObjectDetector.detect(image:imageProcessingOptions:)
    let _:
      (ObjectDetector) -> (MPImage, Int, ImageProcessingOptions?) throws ->
        ObjectDetectorResult =
        ObjectDetector.detect(videoFrame:timestampInMilliseconds:imageProcessingOptions:)
    let _: (ObjectDetector) -> (MPImage, Int, ImageProcessingOptions?) throws -> Void =
      ObjectDetector.detectAsync(image:timestampInMilliseconds:imageProcessingOptions:)
  }

  @Test func `result container types`() {
    let category = ResultCategory(
      index: 0,
      score: 0.9,
      categoryName: "cat",
      displayName: "Cat"
    )
    #expect(category.index == 0)
    #expect(category.score.isApproximatelyEqual(to: 0.9, absoluteTolerance: 1e-3))
    #expect(category.categoryName == "cat")
    #expect(category.displayName == "Cat")

    let detection = Detection(
      categories: [category],
      boundingBox: CGRect(x: 0, y: 0, width: 100, height: 100),
      keypoints: nil
    )
    #expect(detection.categories.count == 1)
    #expect(detection.boundingBox.origin.x == 0)
    #expect(detection.boundingBox.origin.y == 0)
    #expect(detection.boundingBox.size.width == 100)
    #expect(detection.boundingBox.size.height == 100)
    #expect(detection.keypoints == nil)

    let result = ObjectDetectorResult(
      detections: [detection],
      timestampInMilliseconds: 1000
    )
    #expect(result.detections.count == 1)
    #expect(result.timestampInMilliseconds == 1000)
  }
}
