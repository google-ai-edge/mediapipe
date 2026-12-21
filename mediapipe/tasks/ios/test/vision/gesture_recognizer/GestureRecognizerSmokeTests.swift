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
import MediaPipeTasksGestureRecognizer
import RealModule
import Testing

struct GestureRecognizerSmokeTests {

  @Test func `options and handler coverage`() {
    var options = GestureRecognizerOptions()
    options.runningMode = .liveStream
    options.numHands = 2
    options.minHandDetectionConfidence = 0.6
    options.minHandPresenceConfidence = 0.6
    options.minTrackingConfidence = 0.6

    var cannedOptions = ClassifierOptions()
    cannedOptions.scoreThreshold = 0.5
    options.cannedGesturesClassifierOptions = cannedOptions

    var customOptions = ClassifierOptions()
    customOptions.scoreThreshold = 0.5
    options.customGesturesClassifierOptions = customOptions

    options.liveStreamResultHandler = { _, _ in }
    #expect(options.liveStreamResultHandler != nil)
    #expect(options.runningMode == .liveStream)
    #expect(options.numHands == 2)
    #expect(
      options.minHandDetectionConfidence.isApproximatelyEqual(to: 0.6, absoluteTolerance: 1e-3))
    #expect(
      options.minHandPresenceConfidence.isApproximatelyEqual(to: 0.6, absoluteTolerance: 1e-3))
    #expect(options.minTrackingConfidence.isApproximatelyEqual(to: 0.6, absoluteTolerance: 1e-3))
    #expect(
      options.cannedGesturesClassifierOptions.scoreThreshold.isApproximatelyEqual(
        to: 0.5,
        absoluteTolerance: 1e-3
      )
    )
    #expect(
      options.customGesturesClassifierOptions.scoreThreshold.isApproximatelyEqual(
        to: 0.5,
        absoluteTolerance: 1e-3
      )
    )
  }

  @Test func `runtime registration and initialization`() throws {
    var options = GestureRecognizerOptions()
    options.baseOptions.modelAssetPath =
      "/nonexistent/gesture_recognizer.task"

    let optionsError = try #require(throws: TasksError.self) {
      _ = try GestureRecognizer(options: options)
    }
    #expect((optionsError as NSError).domain == TasksError.errorDomain)
    #expect(optionsError.code == .invalidArgument || optionsError.code == .notFound)
    #expect(
      optionsError.localizedDescription.contains("Unable to open file") == true,
      "Unexpected error: \(optionsError.localizedDescription)"
    )

    let pathError = try #require(throws: TasksError.self) {
      _ = try GestureRecognizer(modelPath: "/nonexistent/gesture_recognizer.task")
    }
    #expect((pathError as NSError).domain == TasksError.errorDomain)
    #expect(pathError.code == .invalidArgument || pathError.code == .notFound)
  }

  @Test func `execution method signatures compile`() {
    let _:
      (GestureRecognizer) -> (MPImage, ImageProcessingOptions?) throws ->
        GestureRecognizerResult =
        GestureRecognizer.recognize(image:imageProcessingOptions:)
    let _:
      (GestureRecognizer) -> (MPImage, Int, ImageProcessingOptions?) throws ->
        GestureRecognizerResult =
        GestureRecognizer.recognize(
          videoFrame:timestampInMilliseconds:imageProcessingOptions:
        )
    let _:
      (GestureRecognizer) -> (MPImage, Int, ImageProcessingOptions?) throws ->
        Void =
        GestureRecognizer.recognizeAsync(
          image:timestampInMilliseconds:imageProcessingOptions:
        )
    let _: (GestureRecognizer, MPImage) throws -> GestureRecognizerResult = {
      try $0.recognize(image: $1)
    }
    let _: (GestureRecognizer, MPImage, Int) throws -> GestureRecognizerResult = {
      try $0.recognize(videoFrame: $1, timestampInMilliseconds: $2)
    }
    let _: (GestureRecognizer, MPImage, Int) throws -> Void = {
      try $0.recognizeAsync(image: $1, timestampInMilliseconds: $2)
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
    let landmarkVisibility = try #require(landmark.visibility)
    #expect(landmarkVisibility.isApproximatelyEqual(to: 0.9, absoluteTolerance: 1e-3))
    let landmarkPresence = try #require(landmark.presence)
    #expect(landmarkPresence.isApproximatelyEqual(to: 0.8, absoluteTolerance: 1e-3))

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

    let gesture = ResultCategory(
      index: -1,
      score: 0.9,
      categoryName: "Victory",
      displayName: "Victory"
    )
    #expect(gesture.index == -1)
    #expect(gesture.score.isApproximatelyEqual(to: 0.9, absoluteTolerance: 1e-3))
    #expect(gesture.categoryName == "Victory")
    #expect(gesture.displayName == "Victory")

    let handedness = ResultCategory(
      index: 0,
      score: 0.9,
      categoryName: "Left",
      displayName: "Left"
    )
    #expect(handedness.index == 0)
    #expect(handedness.score.isApproximatelyEqual(to: 0.9, absoluteTolerance: 1e-3))
    #expect(handedness.categoryName == "Left")
    #expect(handedness.displayName == "Left")

    let result = GestureRecognizerResult(
      gestures: [[gesture]],
      handedness: [[handedness]],
      landmarks: [[landmark]],
      worldLandmarks: [[worldLandmark]],
      timestampInMilliseconds: 1000
    )
    #expect(result.gestures.count == 1)
    #expect(result.handedness.count == 1)
    #expect(result.landmarks.count == 1)
    #expect(result.worldLandmarks.count == 1)
    #expect(result.timestampInMilliseconds == 1000)
  }
}
