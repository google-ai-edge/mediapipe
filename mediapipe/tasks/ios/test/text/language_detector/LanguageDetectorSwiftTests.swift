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
import MediaPipeTasksLanguageDetector
import RealModule
import Testing
import third_party_mediapipe_tasks_c_text_language_detector_language_detector_lib

struct LanguageDetectorSwiftTests {

  private final class BundleToken {}

  private enum TestFixture {
    static let modelName = "language_detector"
    static let modelExtension = "tflite"
    static let probabilityAccuracy: Float = 1e-3
    static let englishText = "To be, or not to be, that is the question"
    static let frenchText =
      "Il y a beaucoup de bouches qui parlent et fort peu de têtes qui pensent."
    static let russianText = "это какой-то английский язык"
    static let mixedText = "分久必合合久必分"
  }

  private func resolveModelPath(
    sourceLocation: SourceLocation = #_sourceLocation
  ) throws -> String {
    try #require(
      Bundle(for: BundleToken.self).path(
        forResource: TestFixture.modelName,
        ofType: TestFixture.modelExtension
      ),
      sourceLocation: sourceLocation
    )
  }

  private func assertPredictions(
    _ actual: [LanguagePrediction],
    match expected: [LanguagePrediction],
    sourceLocation: SourceLocation = #_sourceLocation
  ) {
    #expect(actual.count == expected.count, sourceLocation: sourceLocation)
    guard actual.count == expected.count else { return }
    for (lhs, rhs) in zip(actual, expected) {
      #expect(lhs.languageCode == rhs.languageCode, sourceLocation: sourceLocation)
      #expect(
        lhs.probability.isApproximatelyEqual(
          to: rhs.probability, absoluteTolerance: TestFixture.probabilityAccuracy
        ),
        sourceLocation: sourceLocation
      )
    }
  }

  private func assertThrowsTasksError<T>(
    _ expression: @autoclosure () throws -> T,
    expectedCode: TasksErrorCode,
    messageSubstring: String? = nil,
    sourceLocation: SourceLocation = #_sourceLocation
  ) throws {
    let tasksError = try #require(throws: TasksError.self, sourceLocation: sourceLocation) {
      _ = try expression()
    }
    #expect(tasksError.code == expectedCode, sourceLocation: sourceLocation)
    let nsError = tasksError as NSError
    #expect(nsError.domain == TasksError.errorDomain, sourceLocation: sourceLocation)
    #expect(nsError.code == expectedCode.rawValue, sourceLocation: sourceLocation)
    if let messageSubstring {
      #expect(
        tasksError.message.contains(messageSubstring) == true,
        sourceLocation: sourceLocation
      )
    }
  }

  @Test func `options and result value semantics and C bridging`() {
    let defaultOptions = LanguageDetectorOptions()
    #expect(defaultOptions.baseOptions.modelAssetPath == "")
    #expect(defaultOptions.baseOptions.modelAssetBuffer == nil)
    #expect(defaultOptions.baseOptions.delegate == .cpu)
    #expect(defaultOptions.displayNamesLocale == "en")
    #expect(defaultOptions.maxResults == -1)
    #expect(defaultOptions.scoreThreshold == 0.0)
    #expect(defaultOptions.categoryAllowlist == [])
    #expect(defaultOptions.categoryDenylist == [])

    var mutated = defaultOptions
    mutated.baseOptions.modelAssetPath = "/tmp/language_detector.tflite"
    mutated.maxResults = 2
    mutated.displayNamesLocale = "fr"
    #expect(defaultOptions != mutated)
    #expect(Set([defaultOptions, mutated, defaultOptions]).count == 2)

    let emptyResult = LanguageDetectorResult(
      cResult: MpLanguageDetectorResult(predictions: nil, predictions_count: 0)
    )
    #expect(emptyResult.languages.isEmpty == true)
    #expect(emptyResult.timestampInMilliseconds == 0)

    var frChars = Array("fr".utf8CString)
    frChars.withUnsafeMutableBufferPointer { frBuffer in
      var cPredictions = [
        MpLanguageDetectorPrediction(language_code: frBuffer.baseAddress, probability: 0.8),
        MpLanguageDetectorPrediction(language_code: nil, probability: 0.2),
      ]
      cPredictions.withUnsafeMutableBufferPointer { buffer in
        let cResult = MpLanguageDetectorResult(
          predictions: buffer.baseAddress, predictions_count: UInt32(buffer.count)
        )
        let bridged = LanguageDetectorResult(cResult: cResult, timestampInMilliseconds: 100)
        #expect(bridged.timestampInMilliseconds == 100)
        #expect(
          bridged.languages == [
            LanguagePrediction(languageCode: "fr", probability: 0.8),
            LanguagePrediction(languageCode: "", probability: 0.2),
          ]
        )
      }
    }
  }

  @Test func `init fails with invalid model or options`() throws {
    try assertThrowsTasksError(
      try LanguageDetector(modelPath: ""),
      expectedCode: .invalidArgument,
      messageSubstring: "ExternalFile"
    )
    try assertThrowsTasksError(
      try LanguageDetector(options: LanguageDetectorOptions()),
      expectedCode: .invalidArgument,
      messageSubstring: "ExternalFile"
    )
    let nonexistentError = try #require(throws: TasksError.self) {
      _ = try LanguageDetector(modelPath: "/nonexistent/language_detector.tflite")
    }
    #expect((nonexistentError as NSError).domain == TasksError.errorDomain)

    let modelPath = try resolveModelPath()
    let exclusiveOptions = LanguageDetectorOptions(
      baseOptions: BaseOptions(modelAssetPath: modelPath),
      categoryAllowlist: ["en"],
      categoryDenylist: ["fr"]
    )
    try assertThrowsTasksError(
      try LanguageDetector(options: exclusiveOptions),
      expectedCode: .invalidArgument,
      messageSubstring: "mutually exclusive"
    )

    let zeroMaxResultsOptions = LanguageDetectorOptions(
      baseOptions: BaseOptions(modelAssetPath: modelPath),
      maxResults: 0
    )
    try assertThrowsTasksError(
      try LanguageDetector(options: zeroMaxResultsOptions),
      expectedCode: .invalidArgument,
      messageSubstring: "max_results"
    )
  }

  @Test func `detect languages and model asset buffer succeeds`() throws {
    let modelPath = try resolveModelPath()
    let detector = try LanguageDetector(modelPath: modelPath)

    let enResult = try detector.detect(text: TestFixture.englishText)
    #expect(enResult.timestampInMilliseconds == 0)
    assertPredictions(
      enResult.languages,
      match: [LanguagePrediction(languageCode: "en", probability: 0.9998559)]
    )
    assertPredictions(
      try detector.detect(text: TestFixture.frenchText).languages,
      match: [LanguagePrediction(languageCode: "fr", probability: 0.9997813)]
    )
    assertPredictions(
      try detector.detect(text: TestFixture.russianText).languages,
      match: [LanguagePrediction(languageCode: "ru", probability: 0.9933616)]
    )
    assertPredictions(
      try detector.detect(text: TestFixture.mixedText).languages,
      match: [
        LanguagePrediction(languageCode: "zh", probability: 0.505424),
        LanguagePrediction(languageCode: "ja", probability: 0.481617),
      ]
    )

    let modelData = try Data(contentsOf: URL(fileURLWithPath: modelPath))
    let bufferDetector = try LanguageDetector(
      options: LanguageDetectorOptions(baseOptions: BaseOptions(modelAssetBuffer: modelData))
    )
    assertPredictions(
      try bufferDetector.detect(text: TestFixture.englishText).languages,
      match: [LanguagePrediction(languageCode: "en", probability: 0.9998559)]
    )
  }

  @Test func `detect filtering options succeed`() throws {
    let modelPath = try resolveModelPath()
    let base = BaseOptions(modelAssetPath: modelPath)

    let maxResultsDetector = try LanguageDetector(
      options: LanguageDetectorOptions(baseOptions: base, maxResults: 1)
    )
    assertPredictions(
      try maxResultsDetector.detect(text: TestFixture.mixedText).languages,
      match: [LanguagePrediction(languageCode: "zh", probability: 0.505424)]
    )

    let thresholdDetector = try LanguageDetector(
      options: LanguageDetectorOptions(baseOptions: base, scoreThreshold: 0.5)
    )
    assertPredictions(
      try thresholdDetector.detect(text: TestFixture.mixedText).languages,
      match: [LanguagePrediction(languageCode: "zh", probability: 0.505424)]
    )

    let allowlistDetector = try LanguageDetector(
      options: LanguageDetectorOptions(baseOptions: base, categoryAllowlist: ["zh"])
    )
    assertPredictions(
      try allowlistDetector.detect(text: TestFixture.mixedText).languages,
      match: [LanguagePrediction(languageCode: "zh", probability: 0.505424)]
    )

    let denylistDetector = try LanguageDetector(
      options: LanguageDetectorOptions(baseOptions: base, categoryDenylist: ["zh"])
    )
    assertPredictions(
      try denylistDetector.detect(text: TestFixture.mixedText).languages,
      match: [LanguagePrediction(languageCode: "ja", probability: 0.481617)]
    )
  }
}
