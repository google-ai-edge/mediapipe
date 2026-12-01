// Copyright 2023 The MediaPipe Authors.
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

struct TextClassifierTests {

  private final class BundleToken {}

  static let bundle = Bundle(for: BundleToken.self)

  static let bertModelPath = bundle.path(
    forResource: "bert_text_classifier",
    ofType: "tflite")

  static let positiveText = "it's a charming and often affecting journey"

  static let negativeText = "unflinchingly bleak and desperate"

  static let bertNegativeTextResults = [
    ResultCategory(
      index: 0,
      score: 0.96,
      categoryName: "negative",
      displayName: nil),
    ResultCategory(
      index: 1,
      score: 0.04,
      categoryName: "positive",
      displayName: nil),
  ]

  static let bertNegativeTextResultsForEdgeTestCases = [
    ResultCategory(
      index: 0,
      score: 0.96,
      categoryName: "negative",
      displayName: nil)
  ]

  func assertEqualErrorDescriptions(
    _ error: Error,
    expectedLocalizedDescription: String,
    sourceLocation: SourceLocation = #_sourceLocation
  ) {
    #expect(
      error.localizedDescription == expectedLocalizedDescription,
      sourceLocation: sourceLocation
    )
  }

  func assertCategoriesAreEqual(
    category: ResultCategory,
    expectedCategory: ResultCategory,
    indexInCategoryList: Int,
    sourceLocation: SourceLocation = #_sourceLocation
  ) {
    #expect(
      category.index == expectedCategory.index,
      "category[\(indexInCategoryList)].index and expectedCategory[\(indexInCategoryList)].index are not equal.",
      sourceLocation: sourceLocation
    )
    #expect(
      category.score.isApproximatelyEqual(to: expectedCategory.score, absoluteTolerance: 1e-2),
      "category[\(indexInCategoryList)].score and expectedCategory[\(indexInCategoryList)].score are not equal.",
      sourceLocation: sourceLocation
    )
    #expect(
      category.categoryName == expectedCategory.categoryName,
      "category[\(indexInCategoryList)].categoryName and expectedCategory[\(indexInCategoryList)].categoryName are not equal.",
      sourceLocation: sourceLocation
    )
    #expect(
      category.displayName == expectedCategory.displayName,
      "category[\(indexInCategoryList)].displayName and expectedCategory[\(indexInCategoryList)].displayName are not equal.",
      sourceLocation: sourceLocation
    )
  }

  func assertEqualCategoryArrays(
    categoryArray: [ResultCategory],
    expectedCategoryArray: [ResultCategory],
    sourceLocation: SourceLocation = #_sourceLocation
  ) {
    #expect(categoryArray.count == expectedCategoryArray.count, sourceLocation: sourceLocation)

    for (index, (category, expectedCategory)) in zip(categoryArray, expectedCategoryArray)
      .enumerated()
    {
      assertCategoriesAreEqual(
        category: category,
        expectedCategory: expectedCategory,
        indexInCategoryList: index,
        sourceLocation: sourceLocation)
    }
  }

  func assertTextClassifierResultHasOneHead(
    _ textClassifierResult: TextClassifierResult,
    sourceLocation: SourceLocation = #_sourceLocation
  ) {
    #expect(
      textClassifierResult.classificationResult.classifications.count == 1,
      sourceLocation: sourceLocation
    )
    #expect(
      textClassifierResult.classificationResult.classifications[0].headIndex == 0,
      sourceLocation: sourceLocation
    )
  }

  func textClassifierOptionsWithModelPath(
    _ modelPath: String?,
    sourceLocation: SourceLocation = #_sourceLocation
  ) throws -> TextClassifierOptions {
    let modelPath = try #require(modelPath, sourceLocation: sourceLocation)

    var textClassifierOptions = TextClassifierOptions()
    textClassifierOptions.baseOptions.modelAssetPath = modelPath

    return textClassifierOptions
  }

  func assertCreateTextClassifierThrowsError(
    textClassifierOptions: TextClassifierOptions,
    expectedErrorDescription: String,
    sourceLocation: SourceLocation = #_sourceLocation
  ) throws {
    let error = try #require(throws: TasksError.self, sourceLocation: sourceLocation) {
      _ = try TextClassifier(options: textClassifierOptions)
    }
    assertEqualErrorDescriptions(
      error,
      expectedLocalizedDescription: expectedErrorDescription,
      sourceLocation: sourceLocation)
  }

  func assertResultsForClassify(
    text: String,
    using textClassifier: TextClassifier,
    equals expectedCategories: [ResultCategory],
    sourceLocation: SourceLocation = #_sourceLocation
  ) throws {
    let textClassifierResult = try textClassifier.classify(text: text)
    assertTextClassifierResultHasOneHead(textClassifierResult, sourceLocation: sourceLocation)
    assertEqualCategoryArrays(
      categoryArray:
        textClassifierResult.classificationResult.classifications[0].categories,
      expectedCategoryArray: expectedCategories,
      sourceLocation: sourceLocation)
  }

  @Test func `create text classifier with invalid max results fails`() throws {
    var textClassifierOptions =
      try textClassifierOptionsWithModelPath(TextClassifierTests.bertModelPath)
    textClassifierOptions.maxResults = 0

    try assertCreateTextClassifierThrowsError(
      textClassifierOptions: textClassifierOptions,
      expectedErrorDescription: """
        Invalid `max_results` option: value must be != 0.
        """)
  }

  @Test func `create text classifier with category allowlist and denylist fails`() throws {

    var textClassifierOptions =
      try textClassifierOptionsWithModelPath(TextClassifierTests.bertModelPath)
    textClassifierOptions.categoryAllowlist = ["positive"]
    textClassifierOptions.categoryDenylist = ["positive"]

    try assertCreateTextClassifierThrowsError(
      textClassifierOptions: textClassifierOptions,
      expectedErrorDescription: """
        `category_allowlist` and `category_denylist` are \
        mutually exclusive options.
        """)
  }

  @Test func `classify with bert succeeds`() throws {

    let modelPath = try #require(TextClassifierTests.bertModelPath)
    let textClassifier = try TextClassifier(modelPath: modelPath)

    try assertResultsForClassify(
      text: TextClassifierTests.negativeText,
      using: textClassifier,
      equals: TextClassifierTests.bertNegativeTextResults)
  }

  @Test func `classify with max results succeeds`() throws {
    var textClassifierOptions =
      try textClassifierOptionsWithModelPath(TextClassifierTests.bertModelPath)
    textClassifierOptions.maxResults = 1

    let textClassifier = try TextClassifier(options: textClassifierOptions)

    try assertResultsForClassify(
      text: TextClassifierTests.negativeText,
      using: textClassifier,
      equals: TextClassifierTests.bertNegativeTextResultsForEdgeTestCases)
  }

  @Test func `classify with category allowlist succeeds`() throws {
    var textClassifierOptions =
      try textClassifierOptionsWithModelPath(TextClassifierTests.bertModelPath)
    textClassifierOptions.categoryAllowlist = ["negative"]

    let textClassifier = try TextClassifier(options: textClassifierOptions)

    try assertResultsForClassify(
      text: TextClassifierTests.negativeText,
      using: textClassifier,
      equals: TextClassifierTests.bertNegativeTextResultsForEdgeTestCases)
  }

  @Test func `classify with category denylist succeeds`() throws {
    var textClassifierOptions =
      try textClassifierOptionsWithModelPath(TextClassifierTests.bertModelPath)
    textClassifierOptions.categoryDenylist = ["positive"]

    let textClassifier = try TextClassifier(options: textClassifierOptions)

    try assertResultsForClassify(
      text: TextClassifierTests.negativeText,
      using: textClassifier,
      equals: TextClassifierTests.bertNegativeTextResultsForEdgeTestCases)
  }

  @Test func `classify with score threshold succeeds`() throws {
    var textClassifierOptions =
      try textClassifierOptionsWithModelPath(TextClassifierTests.bertModelPath)
    textClassifierOptions.scoreThreshold = 0.5

    let textClassifier = try TextClassifier(options: textClassifierOptions)

    try assertResultsForClassify(
      text: TextClassifierTests.negativeText,
      using: textClassifier,
      equals: TextClassifierTests.bertNegativeTextResultsForEdgeTestCases)
  }

}
