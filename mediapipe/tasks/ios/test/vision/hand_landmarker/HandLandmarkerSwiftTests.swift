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
import MediaPipeTasksHandLandmarker
import MediaPipeTasksTestCommon
import MediaPipeTasksVisionCore
import RealModule
import Testing
import UIKit

private final class BundleToken {}

struct HandLandmarkerSwiftTests {
  private enum Fixture {
    static let landmarkTolerance: Float = 0.03
    static let scoreTolerance: Float = 0.02
    static let landmarkCount = 21
  }

  private func resourcePath(
    _ name: String, _ ext: String = "jpg", sourceLocation: SourceLocation = #_sourceLocation
  ) throws -> String {
    try #require(
      Bundle(for: BundleToken.self).path(forResource: name, ofType: ext),
      sourceLocation: sourceLocation)
  }

  private func loadImage(
    _ name: String = "thumb_up",
    orientation: UIImage.Orientation? = nil,
    sourceLocation: SourceLocation = #_sourceLocation
  ) throws -> MPImage {
    let imagePath = try resourcePath(name, sourceLocation: sourceLocation)
    let uiImage = try #require(UIImage(contentsOfFile: imagePath), sourceLocation: sourceLocation)
    return try MPImage(uiImage: uiImage, orientation: orientation)
  }

  private func makeOptions(
    _ path: String, mode: VisionRunningMode = .image, numHands: Int = 1,
    handler: HandLandmarkerOptions.LiveStreamResultHandler? = nil
  ) -> HandLandmarkerOptions {
    HandLandmarkerOptions(
      baseOptions: BaseOptions(modelAssetPath: path), runningMode: mode, numHands: numHands,
      liveStreamResultHandler: handler)
  }

  private func assertThumbUp(
    _ r: HandLandmarkerResult, sourceLocation: SourceLocation = #_sourceLocation
  ) throws {
    let tol = Fixture.landmarkTolerance
    #expect(r.landmarks.count == 1, sourceLocation: sourceLocation)
    #expect(r.worldLandmarks.count == 1, sourceLocation: sourceLocation)
    #expect(r.landmarks[0].count == Fixture.landmarkCount, sourceLocation: sourceLocation)
    #expect(r.worldLandmarks[0].count == Fixture.landmarkCount, sourceLocation: sourceLocation)
    #expect(r.handedness.first?.first?.categoryName == "Right", sourceLocation: sourceLocation)
    let score = try #require(r.handedness.first?.first?.score, sourceLocation: sourceLocation)
    #expect(
      score.isApproximatelyEqual(to: 1.0, absoluteTolerance: Fixture.scoreTolerance),
      sourceLocation: sourceLocation)
    let wrist = r.landmarks[0][HandLandmark.wrist.rawValue]
    let tip = r.landmarks[0][HandLandmark.thumbTip.rawValue]
    let worldWrist = r.worldLandmarks[0][HandLandmark.wrist.rawValue]
    #expect(
      wrist.x.isApproximatelyEqual(to: 0.6388, absoluteTolerance: tol),
      sourceLocation: sourceLocation)
    #expect(
      wrist.y.isApproximatelyEqual(to: 0.6713, absoluteTolerance: tol),
      sourceLocation: sourceLocation)
    #expect(
      tip.x.isApproximatelyEqual(to: 0.4736, absoluteTolerance: tol), sourceLocation: sourceLocation
    )
    #expect(
      tip.y.isApproximatelyEqual(to: 0.2510, absoluteTolerance: tol), sourceLocation: sourceLocation
    )
    #expect(
      worldWrist.x.isApproximatelyEqual(to: 0.0675, absoluteTolerance: tol),
      sourceLocation: sourceLocation)
    #expect(
      worldWrist.y.isApproximatelyEqual(to: 0.0311, absoluteTolerance: tol),
      sourceLocation: sourceLocation)
  }

  @Test func `options validation and topology connections`() throws {
    let d = HandLandmarkerOptions()
    #expect(d.runningMode == .image)
    #expect(d.numHands == 1)
    #expect(
      [d.minHandDetectionConfidence, d.minHandPresenceConfidence, d.minTrackingConfidence]
        == [0.5, 0.5, 0.5])
    #expect(HandLandmark.allCases.map(\.rawValue) == Array(0..<Fixture.landmarkCount))
    let counts = [
      HandLandmarker.handPalmConnections, HandLandmarker.handThumbConnections,
      HandLandmarker.handIndexFingerConnections, HandLandmarker.handMiddleFingerConnections,
      HandLandmarker.handRingFingerConnections, HandLandmarker.handPinkyConnections,
      HandLandmarker.handConnections,
    ].map(\.count)
    #expect(counts == [6, 3, 3, 3, 3, 3, 21])

    #expect(throws: (any Error).self) { try HandLandmarker(modelPath: "") }
    let path = try resourcePath("hand_landmarker", "task")
    #expect(throws: (any Error).self) {
      try HandLandmarker(options: makeOptions(path, numHands: 0))
    }
    #expect(throws: (any Error).self) {
      try HandLandmarker(options: makeOptions(path, mode: .liveStream))
    }
    #expect(throws: (any Error).self) {
      try HandLandmarker(options: makeOptions(path, handler: { _, _ in }))
    }
  }

  @Test func `image mode single multi empty orientation and roi rejection`() throws {
    let path = try resourcePath("hand_landmarker", "task")
    let landmarker = try HandLandmarker(modelPath: path)
    let img = try loadImage()

    let single = try landmarker.detect(image: img)
    #expect(single.timestampInMilliseconds == 0)
    try assertThumbUp(single)
    #expect(single == Set([single]).first)

    let empty = try landmarker.detect(image: try loadImage("cats_and_dogs"))
    #expect(
      empty.landmarks.isEmpty == true && empty.worldLandmarks.isEmpty == true
        && empty.handedness.isEmpty == true)

    let rotated = try landmarker.detect(
      image: try loadImage("pointing_up_rotated", orientation: .right))
    #expect(rotated.landmarks.count == 1)
    #expect(
      rotated.landmarks[0][0].x.isApproximatelyEqual(
        to: 0.2555, absoluteTolerance: Fixture.landmarkTolerance))
    #expect(
      rotated.landmarks[0][8].x.isApproximatelyEqual(
        to: 0.7998, absoluteTolerance: Fixture.landmarkTolerance))

    let roi = ImageProcessingOptions(
      regionOfInterest: CGRect(x: 0.1, y: 0.1, width: 0.5, height: 0.5))
    #expect(throws: (any Error).self) {
      try landmarker.detect(image: img, imageProcessingOptions: roi)
    }
    #expect(throws: (any Error).self) {
      try landmarker.detect(videoFrame: img, timestampInMilliseconds: 0)
    }
    #expect(throws: (any Error).self) {
      try landmarker.detectAsync(image: img, timestampInMilliseconds: 0)
    }

    let multi = try HandLandmarker(options: makeOptions(path, numHands: 2))
    let multiRes = try multi.detect(image: try loadImage("right_hands"))
    #expect(multiRes.handedness.count == 2)
    #expect(multiRes.landmarks.count == 2)
    #expect(multiRes.worldLandmarks.count == 2)
  }

  @Test func `video and live stream modes`() async throws {
    let path = try resourcePath("hand_landmarker", "task")
    let img = try loadImage()

    let video = try HandLandmarker(options: makeOptions(path, mode: .video))
    #expect(throws: (any Error).self) { try video.detect(image: img) }
    #expect(throws: (any Error).self) {
      try video.detect(videoFrame: img, timestampInMilliseconds: -1)
    }
    for ts in [0, 300] {
      let result = try video.detect(videoFrame: img, timestampInMilliseconds: ts)
      #expect(result.timestampInMilliseconds == ts)
      try assertThumbUp(result)
    }

    let collector = LiveStreamCollector<LiveStreamEvent<HandLandmarkerResult>>()
    let live = try HandLandmarker(
      options: makeOptions(path, mode: .liveStream) { outcome, ts in
        collector.record(outcome, timestampInMilliseconds: ts)
      })
    #expect(throws: (any Error).self) {
      try live.detectAsync(image: img, timestampInMilliseconds: -1)
    }
    try live.detectAsync(image: img, timestampInMilliseconds: 42)
    let event = try await collector.next(timeout: .seconds(10))
    let liveResult = try event.outcome.get()
    #expect(event.timestampInMilliseconds == 42)
    #expect(liveResult.timestampInMilliseconds == 42)
    try assertThumbUp(liveResult)
  }
}
