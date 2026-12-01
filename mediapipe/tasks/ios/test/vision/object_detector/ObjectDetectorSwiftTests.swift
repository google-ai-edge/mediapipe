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
import MediaPipeTasksComponents
import MediaPipeTasksCore
import MediaPipeTasksObjectDetector
import MediaPipeTasksTestCommon
import MediaPipeTasksVisionCore
import RealModule
import Testing
import UIKit

struct ObjectDetectorSwiftTests {
  private final class BundleToken {}

  private enum TestFixture {
    static let modelName = "coco_ssd_mobilenet_v1_1.0_quant_2018_06_29"
    static let modelExtension = "tflite"
    static let imageName = "cats_and_dogs"
    static let rotatedImageName = "cats_and_dogs_rotated"
    static let imageExtension = "jpg"
    static let scoreTolerance: Float = 0.02
    static let boxTolerance: CGFloat = 10.0
  }

  private func resourcePath(
    name: String, ext: String, sourceLocation: SourceLocation = #_sourceLocation
  ) throws -> String {
    try #require(
      Bundle(for: BundleToken.self).path(forResource: name, ofType: ext),
      sourceLocation: sourceLocation)
  }

  private func loadImage(
    name: String = TestFixture.imageName,
    orientation: UIImage.Orientation? = nil,
    sourceLocation: SourceLocation = #_sourceLocation
  ) throws -> MPImage {
    let path = try resourcePath(
      name: name, ext: TestFixture.imageExtension, sourceLocation: sourceLocation)
    let uiImage = try #require(UIImage(contentsOfFile: path), sourceLocation: sourceLocation)
    return try MPImage(uiImage: uiImage, orientation: orientation)
  }

  private func assertBox(
    _ actual: CGRect, near expected: CGRect, sourceLocation: SourceLocation = #_sourceLocation
  ) {
    #expect(
      actual.origin.x.isApproximatelyEqual(
        to: expected.origin.x, absoluteTolerance: TestFixture.boxTolerance),
      sourceLocation: sourceLocation)
    #expect(
      actual.origin.y.isApproximatelyEqual(
        to: expected.origin.y, absoluteTolerance: TestFixture.boxTolerance),
      sourceLocation: sourceLocation)
    #expect(
      actual.width.isApproximatelyEqual(
        to: expected.width, absoluteTolerance: TestFixture.boxTolerance),
      sourceLocation: sourceLocation)
    #expect(
      actual.height.isApproximatelyEqual(
        to: expected.height, absoluteTolerance: TestFixture.boxTolerance),
      sourceLocation: sourceLocation)
  }

  @Test func `default options values`() {
    let defaults = ObjectDetectorOptions()
    #expect(defaults.runningMode == .image)
    #expect(defaults.displayNamesLocale == "en")
    #expect(defaults.maxResults == -1)
    #expect(defaults.scoreThreshold == 0.0)
  }

  @Test func `init fails with empty model path`() {
    let error = #expect(throws: TasksError.self) {
      try ObjectDetector(modelPath: "")
    }
    #expect(error?.code == .invalidArgument)
  }

  @Test func `init fails with conflicting category allowlist and denylist`() throws {
    let modelPath = try resourcePath(name: TestFixture.modelName, ext: TestFixture.modelExtension)
    let conflictingLists = ObjectDetectorOptions(
      baseOptions: BaseOptions(modelAssetPath: modelPath),
      categoryAllowlist: ["cat"],
      categoryDenylist: ["dog"]
    )
    let error = #expect(throws: TasksError.self) {
      try ObjectDetector(options: conflictingLists)
    }
    #expect(error?.code == .invalidArgument)
  }

  @Test func `init fails in live stream mode without result handler`() throws {
    let modelPath = try resourcePath(name: TestFixture.modelName, ext: TestFixture.modelExtension)
    let missingHandler = ObjectDetectorOptions(
      baseOptions: BaseOptions(modelAssetPath: modelPath), runningMode: .liveStream)
    let error = #expect(throws: TasksError.self) {
      try ObjectDetector(options: missingHandler)
    }
    #expect(error?.code == .invalidArgument)
  }

  @Test func `init fails in image mode with result handler`() throws {
    let modelPath = try resourcePath(name: TestFixture.modelName, ext: TestFixture.modelExtension)
    let unexpectedHandler = ObjectDetectorOptions(
      baseOptions: BaseOptions(modelAssetPath: modelPath),
      runningMode: .image,
      liveStreamResultHandler: { _, _ in }
    )
    let error = #expect(throws: TasksError.self) {
      try ObjectDetector(options: unexpectedHandler)
    }
    #expect(error?.code == .invalidArgument)
  }

  @Test func `detect image returns expected detections`() throws {
    let modelPath = try resourcePath(name: TestFixture.modelName, ext: TestFixture.modelExtension)
    let image = try loadImage()

    let defaultDetector = try ObjectDetector(modelPath: modelPath)
    let fullResult = try defaultDetector.detect(image: image)
    #expect(fullResult.timestampInMilliseconds == 0)
    #expect(fullResult.detections.count == 10)
    #expect(fullResult.detections[0].categories.first?.categoryName == "cat")
    let score = try #require(fullResult.detections[0].categories.first?.score)
    #expect(score.isApproximatelyEqual(to: 0.6992, absoluteTolerance: TestFixture.scoreTolerance))
    assertBox(
      fullResult.detections[0].boundingBox, near: CGRect(x: 608, y: 161, width: 381, height: 439))
    #expect(fullResult == Set([fullResult]).first)
  }

  @Test func `detect image applies score threshold and denylist`() throws {
    let modelPath = try resourcePath(name: TestFixture.modelName, ext: TestFixture.modelExtension)
    let image = try loadImage()

    let thresholdDetector = try ObjectDetector(
      options: ObjectDetectorOptions(
        baseOptions: BaseOptions(modelAssetPath: modelPath), scoreThreshold: 0.68))
    #expect(try thresholdDetector.detect(image: image).detections.count == 1)

    let denylistDetector = try ObjectDetector(
      options: ObjectDetectorOptions(
        baseOptions: BaseOptions(modelAssetPath: modelPath), categoryDenylist: ["cat"]))
    let deniedResult = try denylistDetector.detect(image: image)
    #expect(deniedResult.detections.first?.categories.first?.categoryName == "teddy bear")
  }

  @Test func `detect image applies rotated orientation`() throws {
    let modelPath = try resourcePath(name: TestFixture.modelName, ext: TestFixture.modelExtension)
    let rotatedDetector = try ObjectDetector(
      options: ObjectDetectorOptions(
        baseOptions: BaseOptions(modelAssetPath: modelPath), maxResults: 1))
    let rotatedImage = try loadImage(name: TestFixture.rotatedImageName, orientation: .left)
    let rotatedResult = try rotatedDetector.detect(image: rotatedImage)
    #expect(rotatedResult.detections.count == 1)
    assertBox(
      rotatedResult.detections[0].boundingBox, near: CGRect(x: 0, y: 608, width: 439, height: 387))
  }

  @Test func `detect rejects unsupported and out of bounds region of interest`() throws {
    let modelPath = try resourcePath(name: TestFixture.modelName, ext: TestFixture.modelExtension)
    let detector = try ObjectDetector(modelPath: modelPath)
    let image = try loadImage()

    let unsupportedROIError = #expect(throws: TasksError.self) {
      try detector.detect(
        image: image,
        imageProcessingOptions: ImageProcessingOptions(
          regionOfInterest: CGRect(x: 0.1, y: 0.1, width: 0.5, height: 0.5)))
    }
    #expect(unsupportedROIError?.code == .invalidArgument)

    let outOfBoundsROIError = #expect(throws: TasksError.self) {
      try detector.detect(
        image: image,
        imageProcessingOptions: ImageProcessingOptions(
          regionOfInterest: CGRect(x: -0.1, y: 0.0, width: 0.5, height: 0.5)))
    }
    #expect(outOfBoundsROIError?.code == .invalidArgument)
  }

  @Test func `detect rejects mismatched running modes`() throws {
    let modelPath = try resourcePath(name: TestFixture.modelName, ext: TestFixture.modelExtension)
    let image = try loadImage()

    let imageDetector = try ObjectDetector(modelPath: modelPath)
    let imageVideoError = #expect(throws: TasksError.self) {
      try imageDetector.detect(videoFrame: image, timestampInMilliseconds: 0)
    }
    #expect(imageVideoError?.code == .invalidArgument)
    let imageAsyncError = #expect(throws: TasksError.self) {
      try imageDetector.detectAsync(image: image, timestampInMilliseconds: 0)
    }
    #expect(imageAsyncError?.code == .invalidArgument)

    let videoDetector = try ObjectDetector(
      options: ObjectDetectorOptions(
        baseOptions: BaseOptions(modelAssetPath: modelPath), runningMode: .video))
    let videoImageError = #expect(throws: TasksError.self) {
      try videoDetector.detect(image: image)
    }
    #expect(videoImageError?.code == .invalidArgument)
    let videoAsyncError = #expect(throws: TasksError.self) {
      try videoDetector.detectAsync(image: image, timestampInMilliseconds: 0)
    }
    #expect(videoAsyncError?.code == .invalidArgument)

    let liveDetector = try ObjectDetector(
      options: ObjectDetectorOptions(
        baseOptions: BaseOptions(modelAssetPath: modelPath),
        runningMode: .liveStream,
        liveStreamResultHandler: { _, _ in }
      ))
    let liveImageError = #expect(throws: TasksError.self) {
      try liveDetector.detect(image: image)
    }
    #expect(liveImageError?.code == .invalidArgument)
    let liveVideoError = #expect(throws: TasksError.self) {
      try liveDetector.detect(videoFrame: image, timestampInMilliseconds: 0)
    }
    #expect(liveVideoError?.code == .invalidArgument)
  }

  @Test func `detect video frames at monotonic timestamps`() throws {
    let modelPath = try resourcePath(name: TestFixture.modelName, ext: TestFixture.modelExtension)
    let image = try loadImage()
    let videoDetector = try ObjectDetector(
      options: ObjectDetectorOptions(
        baseOptions: BaseOptions(modelAssetPath: modelPath), runningMode: .video, maxResults: 3))

    let first = try videoDetector.detect(videoFrame: image, timestampInMilliseconds: 0)
    #expect(first.timestampInMilliseconds == 0)
    #expect(first.detections.count == 3)
    #expect(first.detections.first?.categories.first?.categoryName == "cat")

    let second = try videoDetector.detect(videoFrame: image, timestampInMilliseconds: 300)
    #expect(second.timestampInMilliseconds == 300)
    #expect(second.detections.count == 3)
    #expect(second.detections.first?.categories.first?.categoryName == "cat")
  }

  @Test func `detect video rejects non monotonic and out of range timestamps`() throws {
    let modelPath = try resourcePath(name: TestFixture.modelName, ext: TestFixture.modelExtension)
    let image = try loadImage()
    let videoDetector = try ObjectDetector(
      options: ObjectDetectorOptions(
        baseOptions: BaseOptions(modelAssetPath: modelPath), runningMode: .video))

    _ = try videoDetector.detect(videoFrame: image, timestampInMilliseconds: 300)
    #expect(throws: TasksError.self) {
      try videoDetector.detect(videoFrame: image, timestampInMilliseconds: 100)
    }
    let negativeError = #expect(throws: TasksError.self) {
      try videoDetector.detect(videoFrame: image, timestampInMilliseconds: -1)
    }
    #expect(negativeError?.code == .invalidArgument)
    let maxError = #expect(throws: TasksError.self) {
      try videoDetector.detect(videoFrame: image, timestampInMilliseconds: .max)
    }
    #expect(maxError?.code == .invalidArgument)
  }

  @Test func `detect async in live stream mode delivers result`() async throws {
    let modelPath = try resourcePath(name: TestFixture.modelName, ext: TestFixture.modelExtension)
    let image = try loadImage()
    let collector = LiveStreamCollector<LiveStreamEvent<ObjectDetectorResult>>()
    let liveDetector = try ObjectDetector(
      options: ObjectDetectorOptions(
        baseOptions: BaseOptions(modelAssetPath: modelPath),
        runningMode: .liveStream,
        maxResults: 3,
        liveStreamResultHandler: { outcome, timestamp in
          collector.record(outcome, timestampInMilliseconds: timestamp)
        }
      ))
    try liveDetector.detectAsync(image: image, timestampInMilliseconds: 42)
    let event = try await collector.next(timeout: .seconds(10))
    let liveResult = try event.outcome.get()
    #expect(event.timestampInMilliseconds == 42)
    #expect(liveResult.timestampInMilliseconds == 42)
    #expect(liveResult.detections.count == 3)
    #expect(liveResult.detections[0].categories.first?.categoryName == "cat")
  }
}
