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
import MediaPipeTasksFaceLandmarker
import MediaPipeTasksTestCommon
import RealModule
import Testing
import UIKit
import third_party_mediapipe_tasks_c_components_containers_matrix
import third_party_mediapipe_tasks_c_vision_face_landmarker_face_landmarker_lib

private final class BundleToken {}

struct FaceLandmarkerSwiftTests {
  private enum Fixture {
    static let modelName = "face_landmarker_v2_with_blendshapes"
    static let tolerance: Float = 0.05
  }

  private func path(
    _ name: String, _ ext: String, sourceLocation: SourceLocation = #_sourceLocation
  ) throws -> String {
    try #require(
      Bundle(for: BundleToken.self).path(forResource: name, ofType: ext),
      "\(name).\(ext)",
      sourceLocation: sourceLocation)
  }

  private func image(
    _ name: String, sourceLocation: SourceLocation = #_sourceLocation
  ) throws -> MPImage {
    let imagePath = try path(name, "jpg", sourceLocation: sourceLocation)
    let uiImage = try #require(UIImage(contentsOfFile: imagePath), sourceLocation: sourceLocation)
    return try MPImage(uiImage: uiImage)
  }

  private func options(
    _ mode: VisionRunningMode = .image, sourceLocation: SourceLocation = #_sourceLocation
  ) throws -> FaceLandmarkerOptions {
    FaceLandmarkerOptions(
      baseOptions: BaseOptions(
        modelAssetPath: try path(Fixture.modelName, "task", sourceLocation: sourceLocation)),
      runningMode: mode, outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true)
  }

  private func assertPortraitResult(
    _ result: FaceLandmarkerResult, firstLandmark: (Float, Float), matrixColumn0: [Float],
    sourceLocation: SourceLocation = #_sourceLocation
  ) throws {
    #expect(result.faceLandmarks.first?.count == 478, sourceLocation: sourceLocation)
    let landmark = try #require(
      result.faceLandmarks.first?.first, sourceLocation: sourceLocation)
    #expect(
      landmark.x.isApproximatelyEqual(
        to: firstLandmark.0, absoluteTolerance: Fixture.tolerance),
      sourceLocation: sourceLocation)
    #expect(
      landmark.y.isApproximatelyEqual(
        to: firstLandmark.1, absoluteTolerance: Fixture.tolerance),
      sourceLocation: sourceLocation)
    let blendshape = try #require(
      result.faceBlendshapes.first?.categories.first, sourceLocation: sourceLocation)
    #expect(blendshape.categoryName == "_neutral", sourceLocation: sourceLocation)
    #expect(
      blendshape.score.isApproximatelyEqual(to: 0, absoluteTolerance: 0.12),
      sourceLocation: sourceLocation)
    let matrix = try #require(
      result.facialTransformationMatrixes.first, sourceLocation: sourceLocation)
    #expect(matrix.rows == 4, sourceLocation: sourceLocation)
    #expect(matrix.columns == 4, sourceLocation: sourceLocation)
    for (row, expected) in matrixColumn0.enumerated() {
      let actual = matrix.value(atRow: row, column: 0)
      #expect(
        actual.isApproximatelyEqual(to: expected, absoluteTolerance: Fixture.tolerance),
        sourceLocation: sourceLocation)
    }
  }

  @Test func `options matrix and connections bridging`() throws {
    let custom = FaceLandmarkerOptions(numFaces: 3, outputFaceBlendshapes: true)
    #expect(throws: (any Error).self) {
      try FaceLandmarkerOptions(numFaces: 0).withCOptions(liveStreamContext: nil) { _ in }
    }
    try custom.withCOptions(liveStreamContext: nil) { cOptions in
      #expect(cOptions.running_mode == VisionRunningMode.image.cRunningMode)
      #expect(cOptions.num_faces == 3)
      #expect(cOptions.min_tracking_confidence == 0.5)
      #expect(cOptions.output_face_blendshapes == true)
    }
    #expect(FaceLandmarker.rightIrisConnections == FaceLandmarksConnections.rightIris)
    #expect(FaceLandmarker.faceConnections == FaceLandmarksConnections.faceConnections)
    var values: [Float] = [1, 2, 3, 4, 5, 6]
    let matrix = values.withUnsafeMutableBufferPointer {
      TransformMatrix(cMatrix: MpMatrix(rows: 2, cols: 3, data: $0.baseAddress))
    }
    let expectedMatrix = try TransformMatrix(data: [1, 2, 3, 4, 5, 6], rows: 2, columns: 3)
    #expect(matrix == expectedMatrix)
    #expect(matrix.value(atRow: 1, column: 0) == 2)
    #expect(matrix.value(atRow: 0, column: 2) == 5)

    let sizeMismatchError = #expect(throws: TasksError.self) {
      try TransformMatrix(data: [1, 2, 3], rows: 2, columns: 3)
    }
    #expect(sizeMismatchError?.code == .invalidArgument)
    let negativeRowsError = #expect(throws: TasksError.self) {
      try TransformMatrix(data: [], rows: -1, columns: 0)
    }
    #expect(negativeRowsError?.code == .invalidArgument)
    let negativeColsError = #expect(throws: TasksError.self) {
      try TransformMatrix(data: [], rows: 0, columns: -1)
    }
    #expect(negativeColsError?.code == .invalidArgument)
    let overflowError = #expect(throws: TasksError.self) {
      try TransformMatrix(data: [], rows: .max, columns: 2)
    }
    #expect(overflowError?.code == .invalidArgument)
  }

  @Test func `init and running mode validation`() throws {
    let emptyOptionsError = #expect(throws: TasksError.self) {
      try FaceLandmarker(options: FaceLandmarkerOptions())
    }
    #expect(emptyOptionsError?.code == .invalidArgument)
    #expect(throws: (any Error).self) {
      try FaceLandmarker(options: options(.liveStream))
    }
    let landmarker = try FaceLandmarker(options: options())
    #expect(throws: (any Error).self) {
      try landmarker.detect(videoFrame: image("portrait"), timestampInMilliseconds: 0)
    }
    #expect(throws: (any Error).self) {
      try landmarker.detectAsync(image: image("portrait"), timestampInMilliseconds: 0)
    }
  }

  @Test func `detect image video and rotated image`() throws {
    let portrait = try image("portrait")
    let imageResult = try FaceLandmarker(options: options()).detect(image: portrait)
    try assertPortraitResult(
      imageResult, firstLandmark: (0.4977, 0.2485), matrixColumn0: [0.9991, 0.0166, -0.0374, 0])

    let rotated = try FaceLandmarker(options: options()).detect(
      image: image("portrait_rotated"),
      imageProcessingOptions: ImageProcessingOptions(rotationDegrees: -90))
    try assertPortraitResult(
      rotated, firstLandmark: (0.75075, 0.49812), matrixColumn0: [0.0212, -0.99878, -0.0374, 0])

    let videoLandmarker = try FaceLandmarker(options: options(.video))
    for timestamp in [0, 33] {
      let result = try videoLandmarker.detect(
        videoFrame: portrait, timestampInMilliseconds: timestamp)
      #expect(result.timestampInMilliseconds == timestamp)
    }
    #expect(throws: (any Error).self) {
      try videoLandmarker.detect(videoFrame: portrait, timestampInMilliseconds: -1)
    }
  }

  @Test func `live stream delivers results to handler`() async throws {
    let collector = LiveStreamCollector<LiveStreamEvent<FaceLandmarkerResult>>()
    var liveOptions = try options(.liveStream)
    liveOptions.liveStreamResultHandler = { result, timestamp in
      collector.record(result, timestampInMilliseconds: timestamp)
    }
    let landmarker = try FaceLandmarker(options: liveOptions)
    try landmarker.detectAsync(image: image("portrait"), timestampInMilliseconds: 42)
    let event = try await collector.next(timeout: .seconds(10))
    #expect(event.timestampInMilliseconds == 42)
    let result = try event.outcome.get()
    #expect(result.faceLandmarks.first?.count == 478)
  }
}
