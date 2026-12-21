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
import MediaPipeTasksTextClassifier
import RealModule
import Testing

struct TextClassifierSmokeTests {

  @Test func `options coverage`() {
    var options = TextClassifierOptions()
    options.scoreThreshold = 0.5
    options.maxResults = 3
    options.displayNamesLocale = "de"
    options.categoryAllowlist = ["positive"]
    options.categoryDenylist = ["negative"]

    #expect(options.scoreThreshold.isApproximatelyEqual(to: 0.5, absoluteTolerance: 1e-3))
    #expect(options.maxResults == 3)
    #expect(options.displayNamesLocale == "de")
    #expect(options.categoryAllowlist == ["positive"])
    #expect(options.categoryDenylist == ["negative"])
  }

  @Test func `runtime registration and initialization`() throws {
    var options = TextClassifierOptions()
    options.baseOptions.modelAssetPath = "/nonexistent/text_classifier.task"

    let optionsError = try #require(throws: TasksError.self) {
      _ = try TextClassifier(options: options)
    }
    #expect(optionsError.code == .invalidArgument || optionsError.code == .notFound)
    let nsError = optionsError as NSError
    #expect(nsError.domain == TasksError.errorDomain)
    #expect(
      nsError.code == TasksErrorCode.invalidArgument.rawValue
        || nsError.code == TasksErrorCode.notFound.rawValue
    )
    #expect(
      optionsError.localizedDescription.contains("Unable to open file") == true,
      "Unexpected error: \(optionsError.localizedDescription)"
    )

    let pathError = try #require(throws: TasksError.self) {
      _ = try TextClassifier(modelPath: "/nonexistent/text_classifier.task")
    }
    #expect(pathError.code == .invalidArgument || pathError.code == .notFound)
    #expect(
      pathError.localizedDescription.contains("Unable to open file") == true,
      "Unexpected error: \(pathError.localizedDescription)"
    )
  }

  @Test func `execution method signatures compile`() {
    let _: (TextClassifier) -> (String) throws -> TextClassifierResult =
      TextClassifier.classify(text:)
  }

  @Test func `result container types`() {
    let category = ResultCategory(
      index: 0,
      score: 0.95,
      categoryName: "positive",
      displayName: "Positive"
    )
    #expect(category.index == 0)
    #expect(category.score.isApproximatelyEqual(to: 0.95, absoluteTolerance: 1e-3))
    #expect(category.categoryName == "positive")
    #expect(category.displayName == "Positive")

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

    let result = TextClassifierResult(
      classificationResult: classificationResult,
      timestampInMilliseconds: 1000
    )
    #expect(result.classificationResult.classifications.count == 1)
    #expect(result.timestampInMilliseconds == 1000)
  }
}
