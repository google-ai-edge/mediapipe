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

struct LanguageDetectorSmokeTests {

  @Test func `options coverage`() {
    var options = LanguageDetectorOptions()
    options.displayNamesLocale = "fr"
    options.maxResults = 3
    options.scoreThreshold = 0.5
    options.categoryAllowlist = ["en", "fr"]
    options.categoryDenylist = ["de"]

    #expect(options.displayNamesLocale == "fr")
    #expect(options.maxResults == 3)
    #expect(options.scoreThreshold.isApproximatelyEqual(to: 0.5, absoluteTolerance: 1e-3))
    #expect(options.categoryAllowlist == ["en", "fr"])
    #expect(options.categoryDenylist == ["de"])
  }

  @Test func `runtime registration and initialization`() throws {
    var options = LanguageDetectorOptions()
    options.baseOptions.modelAssetPath = "/nonexistent/language_detector.tflite"

    let optionsError = try #require(throws: TasksError.self) {
      _ = try LanguageDetector(options: options)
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
      _ = try LanguageDetector(modelPath: "/nonexistent/language_detector.tflite")
    }
    #expect(pathError.code == .invalidArgument || pathError.code == .notFound)
    #expect(
      pathError.localizedDescription.contains("Unable to open file") == true,
      "Unexpected error: \(pathError.localizedDescription)"
    )
  }

  @Test func `execution method signatures compile`() {
    let _: (LanguageDetector) -> (String) throws -> LanguageDetectorResult =
      LanguageDetector.detect(text:)
  }

  @Test func `result container types`() throws {
    let prediction = LanguagePrediction(languageCode: "en", probability: 0.95)
    #expect(prediction.languageCode == "en")
    #expect(prediction.probability.isApproximatelyEqual(to: 0.95, absoluteTolerance: 1e-3))

    let result = LanguageDetectorResult(
      languages: [prediction],
      timestampInMilliseconds: 1000
    )
    #expect(result.languages.count == 1)
    let firstLanguage = try #require(result.languages.first)
    #expect(firstLanguage.languageCode == "en")
    #expect(result.timestampInMilliseconds == 1000)
  }
}
