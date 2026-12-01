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
import RealModule
import Testing

struct FaceLandmarkerSmokeTests {

  @Test func `options and handler coverage`() {
    var options = FaceLandmarkerOptions()
    options.runningMode = .liveStream
    options.numFaces = 2
    options.minFaceDetectionConfidence = 0.6
    options.minFacePresenceConfidence = 0.6
    options.minTrackingConfidence = 0.6
    options.outputFaceBlendshapes = true
    options.outputFacialTransformationMatrixes = true
    options.liveStreamResultHandler = { _, _ in }

    #expect(options.liveStreamResultHandler != nil)
    #expect(options.runningMode == .liveStream)
    #expect(options.numFaces == 2)
    #expect(
      options.minFaceDetectionConfidence.isApproximatelyEqual(to: 0.6, absoluteTolerance: 1e-3))
    #expect(
      options.minFacePresenceConfidence.isApproximatelyEqual(to: 0.6, absoluteTolerance: 1e-3))
    #expect(options.minTrackingConfidence.isApproximatelyEqual(to: 0.6, absoluteTolerance: 1e-3))
    #expect(options.outputFaceBlendshapes == true)
    #expect(options.outputFacialTransformationMatrixes == true)
  }

  @Test func `runtime registration and initialization`() throws {
    var options = FaceLandmarkerOptions()
    options.baseOptions.modelAssetPath = "/nonexistent/face_landmarker.task"

    let optionsError = try #require(throws: TasksError.self) {
      try FaceLandmarker(options: options)
    }
    #expect((optionsError as NSError).domain == TasksError.errorDomain)
    #expect(optionsError.code == .invalidArgument || optionsError.code == .notFound)
    #expect(
      optionsError.localizedDescription.contains("Unable to open file") == true,
      "Unexpected error: \(optionsError.localizedDescription)"
    )

    let modelPathError = try #require(throws: TasksError.self) {
      try FaceLandmarker(modelPath: "/nonexistent/face_landmarker.task")
    }
    #expect((modelPathError as NSError).domain == TasksError.errorDomain)
    #expect(modelPathError.code == .invalidArgument || modelPathError.code == .notFound)
  }

  @Test func `execution method signatures compile`() {
    let _:
      (FaceLandmarker) -> (MPImage, ImageProcessingOptions?) throws ->
        FaceLandmarkerResult =
        FaceLandmarker.detect(image:imageProcessingOptions:)
    let _:
      (FaceLandmarker) -> (MPImage, Int, ImageProcessingOptions?) throws ->
        FaceLandmarkerResult =
        FaceLandmarker.detect(
          videoFrame:timestampInMilliseconds:imageProcessingOptions:
        )
    let _:
      (FaceLandmarker) -> (MPImage, Int, ImageProcessingOptions?) throws ->
        Void =
        FaceLandmarker.detectAsync(
          image:timestampInMilliseconds:imageProcessingOptions:
        )
    let _: (FaceLandmarker, MPImage) throws -> FaceLandmarkerResult = {
      try $0.detect(image: $1)
    }
    let _: (FaceLandmarker, MPImage, Int) throws -> FaceLandmarkerResult = {
      try $0.detect(videoFrame: $1, timestampInMilliseconds: $2)
    }
    let _: (FaceLandmarker, MPImage, Int) throws -> Void = {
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

    let category = ResultCategory(
      index: 0,
      score: 0.8,
      categoryName: "neutral",
      displayName: "Neutral"
    )
    let blendshapes = Classifications(
      headIndex: 0,
      headName: "blendshapes",
      categories: [category]
    )

    let matrixData: [Float] = [
      1.0, 0.0, 0.0, 0.0,
      0.0, 1.0, 0.0, 0.0,
      0.0, 0.0, 1.0, 0.0,
      0.0, 0.0, 0.0, 1.0,
    ]
    let matrix = try TransformMatrix(data: matrixData, rows: 4, columns: 4)
    #expect(matrix.rows == 4)
    #expect(matrix.columns == 4)
    #expect(
      matrix.value(atRow: 0, column: 0).isApproximatelyEqual(to: 1.0, absoluteTolerance: 1e-3))

    let result = FaceLandmarkerResult(
      faceLandmarks: [[landmark]],
      faceBlendshapes: [blendshapes],
      facialTransformationMatrixes: [matrix],
      timestampInMilliseconds: 1000
    )
    #expect(result.faceLandmarks.count == 1)
    #expect(result.faceLandmarks[0].count == 1)
    #expect(result.faceBlendshapes.count == 1)
    #expect(result.facialTransformationMatrixes.count == 1)
    #expect(result.timestampInMilliseconds == 1000)
  }

  @Test func `topology connections`() {
    #expect(FaceLandmarker.lipsConnections.isEmpty == false)
    #expect(FaceLandmarker.leftEyeConnections.isEmpty == false)
    #expect(FaceLandmarker.leftEyebrowConnections.isEmpty == false)
    #expect(FaceLandmarker.leftIrisConnections.isEmpty == false)
    #expect(FaceLandmarker.rightEyeConnections.isEmpty == false)
    #expect(FaceLandmarker.rightEyebrowConnections.isEmpty == false)
    #expect(FaceLandmarker.rightIrisConnections.isEmpty == false)
    #expect(FaceLandmarker.faceOvalConnections.isEmpty == false)
    #expect(FaceLandmarker.contoursConnections.isEmpty == false)
    #expect(FaceLandmarker.tesselationConnections.isEmpty == false)
    #expect(FaceLandmarker.faceConnections.isEmpty == false)
  }
}
