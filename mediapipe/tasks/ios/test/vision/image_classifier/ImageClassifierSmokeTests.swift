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
import MediaPipeTasksImageClassifier
import RealModule
import Testing

struct ImageClassifierSmokeTests {

  @Test func `options and delegate coverage`() {
    var options = ImageClassifierOptions()
    options.runningMode = .liveStream
    options.scoreThreshold = 0.5
    options.maxResults = 3
    options.displayNamesLocale = "fr"
    options.categoryAllowlist = ["cat", "dog"]
    options.categoryDenylist = ["bird"]
    options.liveStreamResultHandler = { _, _ in }

    #expect(options.liveStreamResultHandler != nil)
    #expect(options.runningMode == .liveStream)
    #expect(options.scoreThreshold.isApproximatelyEqual(to: 0.5, absoluteTolerance: 1e-3))
    #expect(options.maxResults == 3)
    #expect(options.displayNamesLocale == "fr")
    #expect(options.categoryAllowlist == ["cat", "dog"])
    #expect(options.categoryDenylist == ["bird"])
  }

  @Test func `runtime registration and initialization`() throws {
    var options = ImageClassifierOptions()
    options.baseOptions.modelAssetPath = "/nonexistent/classifier.task"

    let optionsError = try #require(throws: (any Error).self) {
      _ = try ImageClassifier(options: options)
    }
    let optionsNsError = optionsError as NSError
    #expect(optionsNsError.domain == TasksError.errorDomain)
    #expect(
      optionsNsError.code == TasksErrorCode.invalidArgument.rawValue
        || optionsNsError.code == TasksErrorCode.notFound.rawValue
    )
    #expect(
      optionsNsError.localizedDescription.contains("Unable to open file") == true,
      "Unexpected error: \(optionsNsError.localizedDescription)"
    )

    let pathError = try #require(throws: (any Error).self) {
      _ = try ImageClassifier(modelPath: "/nonexistent/classifier.task")
    }
    let pathNsError = pathError as NSError
    #expect(pathNsError.domain == TasksError.errorDomain)
    #expect(
      pathNsError.code == TasksErrorCode.invalidArgument.rawValue
        || pathNsError.code == TasksErrorCode.notFound.rawValue
    )
  }

  @Test func `execution method signatures compile`() {
    let _:
      (ImageClassifier) -> (MPImage, ImageProcessingOptions?) throws ->
        ImageClassifierResult =
        ImageClassifier.classify(image:imageProcessingOptions:)
    let _:
      (ImageClassifier) -> (MPImage, Int, ImageProcessingOptions?) throws ->
        ImageClassifierResult =
        ImageClassifier.classify(videoFrame:timestampInMilliseconds:imageProcessingOptions:)
    let _: (ImageClassifier) -> (MPImage, Int, ImageProcessingOptions?) throws -> Void =
      ImageClassifier.classifyAsync(image:timestampInMilliseconds:imageProcessingOptions:)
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

    let classifications = Classifications(
      headIndex: 0,
      headName: "head",
      categories: [category]
    )
    #expect(classifications.headIndex == 0)
    #expect(classifications.headName == "head")
    #expect(classifications.categories.count == 1)

    let classificationResult = ClassificationResult(
      classifications: [classifications],
      timestampInMilliseconds: 1000
    )
    #expect(classificationResult.classifications.count == 1)
    #expect(classificationResult.timestampInMilliseconds == 1000)

    let result = ImageClassifierResult(
      classificationResult: classificationResult,
      timestampInMilliseconds: 1000
    )
    #expect(result.classificationResult.classifications.count == 1)
    #expect(result.timestampInMilliseconds == 1000)
  }
}
