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
import MediaPipeTasksHolisticLandmarker
import MediaPipeTasksTestCommon
import MediaPipeTasksVisionCore
import RealModule
import Testing
import UIKit
import third_party_mediapipe_tasks_c_vision_core_image
import third_party_mediapipe_tasks_c_vision_holistic_landmarker_holistic_landmarker_lib

private final class BundleToken {}

struct HolisticLandmarkerSwiftTests {
  private static func resource(
    _ name: String, _ ext: String, sourceLocation: SourceLocation = #_sourceLocation
  ) throws -> String {
    let b = Bundle(for: BundleToken.self)
    return try #require(b.path(forResource: name, ofType: ext), sourceLocation: sourceLocation)
  }

  private static func loadImage(
    _ name: String,
    orientation: UIImage.Orientation = .up,
    sourceLocation: SourceLocation = #_sourceLocation
  ) throws -> MPImage {
    let imagePath = try resource(name, "jpg", sourceLocation: sourceLocation)
    let uiImage = try #require(UIImage(contentsOfFile: imagePath), sourceLocation: sourceLocation)
    return try MPImage(uiImage: uiImage, orientation: orientation)
  }

  private func assertInvalidArg(
    sourceLocation: SourceLocation = #_sourceLocation, _ body: () throws -> some Any
  ) {
    let error = #expect(throws: TasksError.self, sourceLocation: sourceLocation) {
      try body()
    }
    #expect(error?.code == .invalidArgument, sourceLocation: sourceLocation)
  }

  private static func assertHolisticLandmarks(
    _ r: HolisticLandmarkerResult, sourceLocation: SourceLocation = #_sourceLocation
  ) throws {
    let counts = [
      r.faceLandmarks.count, r.poseLandmarks.count, r.poseWorldLandmarks.count,
      r.leftHandLandmarks.count, r.leftHandWorldLandmarks.count,
      r.rightHandLandmarks.count, r.rightHandWorldLandmarks.count,
    ]
    #expect(counts == [478, 33, 33, 21, 21, 21, 21], sourceLocation: sourceLocation)
    let pose = try #require(r.poseLandmarks.first, sourceLocation: sourceLocation)
    let face = try #require(r.faceLandmarks.first, sourceLocation: sourceLocation)
    #expect(
      pose.x.isApproximatelyEqual(to: 0.51091, absoluteTolerance: 0.03),
      sourceLocation: sourceLocation)
    #expect(
      pose.y.isApproximatelyEqual(to: 0.15435, absoluteTolerance: 0.03),
      sourceLocation: sourceLocation)
    #expect(
      face.x.isApproximatelyEqual(to: 0.51220, absoluteTolerance: 0.03),
      sourceLocation: sourceLocation)
    #expect(
      face.y.isApproximatelyEqual(to: 0.18113, absoluteTolerance: 0.03),
      sourceLocation: sourceLocation)
  }

  @Test func `options value semantics and validation`() throws {
    let o = HolisticLandmarkerOptions()
    #expect(o.runningMode == .image)
    #expect(o.outputFaceBlendshapes == false && o.outputPoseSegmentationMasks == false)
    let fConf = [
      o.minFaceDetectionConfidence, o.minFaceSuppressionThreshold, o.minFacePresenceConfidence,
    ]
    let pConf = [
      o.minPoseDetectionConfidence, o.minPoseSuppressionThreshold, o.minPosePresenceConfidence,
    ]
    #expect(
      fConf + pConf + [o.minHandLandmarksConfidence] == [0.5, 0.3, 0.5, 0.5, 0.3, 0.5, 0.5])
    #expect(o.liveStreamResultHandler == nil)

    var copy = o
    copy.runningMode = .video
    copy.minFaceSuppressionThreshold = 0.4
    copy.outputFaceBlendshapes = true
    copy.outputPoseSegmentationMasks = true
    #expect(o.runningMode == .image)
    try copy.withCOptions { cOpts in
      #expect(cOpts.running_mode == MP_RUNNING_MODE_VIDEO)
      #expect(cOpts.output_face_blendshapes == true && cOpts.output_pose_segmentation_masks == true)
      #expect(
        cOpts.min_face_suppression_threshold.isApproximatelyEqual(to: 0.4, absoluteTolerance: 1e-6))
    }

    let manual = HolisticLandmarkerResult(
      faceLandmarks: [], poseLandmarks: [NormalizedLandmark(x: 0.2, y: 0.4, z: 0.1)],
      poseWorldLandmarks: [], leftHandLandmarks: [], leftHandWorldLandmarks: [],
      rightHandLandmarks: [], rightHandWorldLandmarks: [], timestampInMilliseconds: 99)
    #expect(manual == manual)

    let emptyOptionsError = try #require(throws: TasksError.self) {
      try HolisticLandmarker(options: o)
    }
    #expect(emptyOptionsError.code == .invalidArgument)
    #expect((emptyOptionsError as NSError).domain == TasksError.errorDomain)
    let path = try Self.resource("holistic_landmarker", "task")
    let base = BaseOptions(modelAssetPath: path)
    let badLive = HolisticLandmarkerOptions(baseOptions: base, runningMode: .liveStream)
    let badImg = HolisticLandmarkerOptions(baseOptions: base, liveStreamResultHandler: { _, _ in })
    assertInvalidArg { try HolisticLandmarker(options: badLive) }
    assertInvalidArg { try HolisticLandmarker(options: badImg) }
  }

  @Test func `image video live stream and orientation errors`() async throws {
    let path = try Self.resource("holistic_landmarker", "task")
    let image = try Self.loadImage("male_full_height_hands")
    let landmarker = try HolisticLandmarker(modelPath: path)
    assertInvalidArg { try landmarker.detect(videoFrame: image, timestampInMilliseconds: 0) }
    assertInvalidArg { try landmarker.detectAsync(image: image, timestampInMilliseconds: 0) }
    let leftImg = try Self.loadImage("male_full_height_hands", orientation: .left)
    assertInvalidArg { try landmarker.detect(image: leftImg) }
    let rot90 = ImageProcessingOptions(rotationDegrees: 90)
    assertInvalidArg { try landmarker.detect(image: image, imageProcessingOptions: rot90) }
    let roi = ImageProcessingOptions(
      regionOfInterest: CGRect(x: 0.1, y: 0.1, width: 0.5, height: 0.5))
    assertInvalidArg { try landmarker.detect(image: image, imageProcessingOptions: roi) }

    let res0 = try landmarker.detect(image: image)
    try Self.assertHolisticLandmarks(res0)
    #expect(res0.faceBlendshapes == nil && res0.poseSegmentationMask == nil)

    let empty = try HolisticLandmarker(modelPath: path).detect(image: try Self.loadImage("cat"))
    #expect(
      empty.faceLandmarks.isEmpty == true && empty.faceBlendshapes == nil
        && empty.poseSegmentationMask == nil)

    let buf = try Data(contentsOf: URL(fileURLWithPath: path))
    let full = try HolisticLandmarker(
      options: .init(
        baseOptions: .init(modelAssetBuffer: buf), outputFaceBlendshapes: true,
        outputPoseSegmentationMasks: true))
    let fullRes = try full.detect(image: image)
    try Self.assertHolisticLandmarks(fullRes)
    #expect(fullRes.faceBlendshapes?.categories.count == 52)
    #expect(fullRes.faceBlendshapes?.categories.first?.categoryName == "_neutral")
    let mask = try #require(fullRes.poseSegmentationMask)
    #expect(
      mask.width == Int(image.width) && mask.height == Int(image.height)
        && mask.dataType == .float32)

    let video = try HolisticLandmarker(
      options: .init(baseOptions: .init(modelAssetPath: path), runningMode: .video))
    assertInvalidArg { try video.detect(videoFrame: image, timestampInMilliseconds: -1) }
    for ts in [0, 33] {
      let r = try video.detect(videoFrame: image, timestampInMilliseconds: ts)
      #expect(r.timestampInMilliseconds == ts)
      try Self.assertHolisticLandmarks(r)
    }
    assertInvalidArg { try video.detect(videoFrame: image, timestampInMilliseconds: 10) }

    let collector = LiveStreamCollector<LiveStreamEvent<HolisticLandmarkerResult>>()
    let live = try HolisticLandmarker(
      options: .init(
        baseOptions: .init(modelAssetPath: path), runningMode: .liveStream,
        liveStreamResultHandler: { outcome, ts in
          collector.record(outcome, timestampInMilliseconds: ts)
        }))
    assertInvalidArg { try live.detectAsync(image: image, timestampInMilliseconds: -1) }
    try live.detectAsync(image: image, timestampInMilliseconds: 10)
    assertInvalidArg { try live.detectAsync(image: image, timestampInMilliseconds: 5) }
    let event = try await collector.next(timeout: .seconds(10))
    #expect(event.timestampInMilliseconds == 10)
    let liveRes = try event.outcome.get()
    #expect(liveRes.timestampInMilliseconds == 10)
    try Self.assertHolisticLandmarks(liveRes)
  }
}
