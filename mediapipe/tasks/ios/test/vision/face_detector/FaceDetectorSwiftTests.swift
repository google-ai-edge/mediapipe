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
import MediaPipeTasksFaceDetector
import MediaPipeTasksTestCommon
import MediaPipeTasksVisionCore
import RealModule
import Testing
import UIKit
import third_party_mediapipe_tasks_c_components_containers_detection_result
import third_party_mediapipe_tasks_c_components_containers_rect
import third_party_mediapipe_tasks_c_vision_core_image
import third_party_mediapipe_tasks_c_vision_face_detector_face_detector_lib

struct FaceDetectorSwiftTests {
  private final class BundleToken {}

  private enum TestFixture {
    static let shortRangeModel = "face_detection_short_range"
    static let keypointTolerance: CGFloat = 0.02
    static let portraitKeypoints: [CGPoint] = [
      CGPoint(x: 0.44416, y: 0.17643), CGPoint(x: 0.55514, y: 0.17731),
      CGPoint(x: 0.50467, y: 0.22657), CGPoint(x: 0.50227, y: 0.27199),
      CGPoint(x: 0.36063, y: 0.20143), CGPoint(x: 0.60841, y: 0.20409),
    ]
    static let rotatedPortraitKeypoints: [CGPoint] = [
      CGPoint(x: 0.82075, y: 0.44679), CGPoint(x: 0.81965, y: 0.56261),
      CGPoint(x: 0.76194, y: 0.51719), CGPoint(x: 0.71993, y: 0.51719),
      CGPoint(x: 0.80700, y: 0.36298), CGPoint(x: 0.80882, y: 0.61204),
    ]
  }

  private static func modelPath(
    sourceLocation: SourceLocation = #_sourceLocation
  ) throws -> String {
    let bundle = Bundle(for: BundleToken.self)
    return try #require(
      bundle.path(forResource: TestFixture.shortRangeModel, ofType: "tflite"),
      sourceLocation: sourceLocation)
  }

  private static func loadImage(
    _ name: String, orientation: UIImage.Orientation = .up,
    sourceLocation: SourceLocation = #_sourceLocation
  ) throws -> MPImage {
    let bundle = Bundle(for: BundleToken.self)
    let path = try #require(
      bundle.path(forResource: name, ofType: "jpg"), sourceLocation: sourceLocation)
    let uiImage = try #require(UIImage(contentsOfFile: path), sourceLocation: sourceLocation)
    return try MPImage(uiImage: uiImage, orientation: orientation)
  }

  private func assertPortraitDetections(
    _ result: FaceDetectorResult,
    expectedKeypoints: [CGPoint] = TestFixture.portraitKeypoints,
    sourceLocation: SourceLocation = #_sourceLocation
  ) throws {
    #expect(result.detections.count == 1, sourceLocation: sourceLocation)
    let detection = try #require(result.detections.first, sourceLocation: sourceLocation)
    #expect(detection.boundingBox.isEmpty == false, sourceLocation: sourceLocation)
    let category = try #require(detection.categories.first, sourceLocation: sourceLocation)
    #expect(category.categoryName == nil, sourceLocation: sourceLocation)
    #expect(category.displayName == nil, sourceLocation: sourceLocation)
    let keypoints = try #require(detection.keypoints, sourceLocation: sourceLocation)
    #expect(keypoints.count == expectedKeypoints.count, sourceLocation: sourceLocation)
    for (actual, expected) in zip(keypoints, expectedKeypoints) {
      #expect(
        actual.location.x.isApproximatelyEqual(
          to: expected.x, absoluteTolerance: TestFixture.keypointTolerance),
        sourceLocation: sourceLocation)
      #expect(
        actual.location.y.isApproximatelyEqual(
          to: expected.y, absoluteTolerance: TestFixture.keypointTolerance),
        sourceLocation: sourceLocation)
    }
  }

  @Test func `options and result value semantics`() throws {
    let options = FaceDetectorOptions()
    #expect(options.runningMode == .image)
    #expect(options.minDetectionConfidence == 0.5)
    #expect(options.minSuppressionThreshold == 0.3)
    #expect(options.liveStreamResultHandler == nil)

    var copy = options
    copy.runningMode = .video
    copy.minDetectionConfidence = 0.7
    copy.minSuppressionThreshold = 0.4
    #expect(options.runningMode == .image)
    try copy.withCOptions { cOptions in
      #expect(cOptions.running_mode == MP_RUNNING_MODE_VIDEO)
      #expect(
        cOptions.min_detection_confidence.isApproximatelyEqual(to: 0.7, absoluteTolerance: 1e-6))
      #expect(
        cOptions.min_suppression_threshold.isApproximatelyEqual(to: 0.4, absoluteTolerance: 1e-6))
    }

    var cDetection = MpDetection(
      categories: nil, categories_count: 0,
      bounding_box: MpRect(left: 10, top: 20, bottom: 70, right: 50),
      keypoints: nil, keypoints_count: 0
    )
    withUnsafeMutablePointer(to: &cDetection) { ptr in
      let bridged = FaceDetectorResult(
        cResult: MpDetectionResult(detections: ptr, detections_count: 1),
        timestampInMilliseconds: 42
      )
      let manual = FaceDetectorResult(
        detections: [
          Detection(categories: [], boundingBox: CGRect(x: 10, y: 20, width: 40, height: 50))
        ],
        timestampInMilliseconds: 42
      )
      #expect(bridged == manual)
      #expect(Set([bridged, manual]).count == 1)
    }
  }

  @Test func `validation and wrong running mode errors`() throws {
    let emptyOptionsError = try #require(throws: (any Error).self) {
      try FaceDetector(options: FaceDetectorOptions())
    }
    #expect((emptyOptionsError as? TasksError)?.code == .invalidArgument)
    #expect((emptyOptionsError as NSError).domain == TasksError.errorDomain)

    let path = try Self.modelPath()
    #expect(throws: (any Error).self) {
      try FaceDetector(
        options: FaceDetectorOptions(
          baseOptions: BaseOptions(modelAssetPath: path), runningMode: .liveStream))
    }
    #expect(throws: (any Error).self) {
      try FaceDetector(
        options: FaceDetectorOptions(
          baseOptions: BaseOptions(modelAssetPath: path), runningMode: .image,
          liveStreamResultHandler: { _, _ in }))
    }

    let detector = try FaceDetector(modelPath: path)
    let portrait = try Self.loadImage("portrait")
    #expect(throws: (any Error).self) {
      try detector.detect(videoFrame: portrait, timestampInMilliseconds: 0)
    }
    #expect(throws: (any Error).self) {
      try detector.detectAsync(image: portrait, timestampInMilliseconds: 0)
    }
    let roi = ImageProcessingOptions(
      regionOfInterest: CGRect(x: 0.1, y: 0.1, width: 0.5, height: 0.5))
    let roiError = #expect(throws: TasksError.self) {
      try detector.detect(image: portrait, imageProcessingOptions: roi)
    }
    #expect(roiError?.code == .invalidArgument)
  }

  @Test func `image and video mode detection`() throws {
    let path = try Self.modelPath()
    let imageDetector = try FaceDetector(modelPath: path)
    try assertPortraitDetections(try imageDetector.detect(image: try Self.loadImage("portrait")))
    try assertPortraitDetections(
      try imageDetector.detect(image: try Self.loadImage("portrait_rotated", orientation: .left)),
      expectedKeypoints: TestFixture.rotatedPortraitKeypoints
    )
    #expect(try imageDetector.detect(image: try Self.loadImage("cat")).detections.isEmpty == true)

    let videoDetector = try FaceDetector(
      options: FaceDetectorOptions(
        baseOptions: BaseOptions(modelAssetPath: path), runningMode: .video)
    )
    let portrait = try Self.loadImage("portrait")
    #expect(throws: (any Error).self) {
      try videoDetector.detect(videoFrame: portrait, timestampInMilliseconds: -1)
    }
    #expect(throws: (any Error).self) {
      try videoDetector.detect(videoFrame: portrait, timestampInMilliseconds: .max)
    }
    for timestamp in [0, 33, 66] {
      let videoResult = try videoDetector.detect(
        videoFrame: portrait, timestampInMilliseconds: timestamp)
      #expect(videoResult.timestampInMilliseconds == timestamp)
      try assertPortraitDetections(videoResult)
    }
  }

  @Test func `live stream detection and out of order timestamp`() async throws {
    let collector = LiveStreamCollector<LiveStreamEvent<FaceDetectorResult>>()
    let liveDetector = try FaceDetector(
      options: FaceDetectorOptions(
        baseOptions: BaseOptions(modelAssetPath: try Self.modelPath()),
        runningMode: .liveStream,
        liveStreamResultHandler: { outcome, timestamp in
          if timestamp == 10 {
            collector.record(outcome, timestampInMilliseconds: timestamp)
          }
        }
      )
    )
    let portrait = try Self.loadImage("portrait")
    try liveDetector.detectAsync(image: portrait, timestampInMilliseconds: 10)
    #expect(throws: (any Error).self) {
      try liveDetector.detectAsync(image: portrait, timestampInMilliseconds: 5)
    }
    let event = try await collector.next(timeout: .seconds(10))
    let delivered = try event.outcome.get()
    #expect(event.timestampInMilliseconds == 10)
    #expect(delivered.timestampInMilliseconds == 10)
    try assertPortraitDetections(delivered)
  }
}
