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
import MediaPipeTasksAudioClassifier
import RealModule
import Testing

struct AudioClassifierSmokeTests {

  @Test func `options and callback coverage`() {
    var options = AudioClassifierOptions()
    options.runningMode = .audioStream
    options.scoreThreshold = 0.5
    options.maxResults = 3
    options.displayNamesLocale = "fr"
    options.categoryAllowlist = ["speech", "music"]
    options.categoryDenylist = ["noise"]
    options.audioStreamResultHandler = { _ in }

    #expect(options.audioStreamResultHandler != nil)
    #expect(options.runningMode == .audioStream)
    #expect(options.scoreThreshold.isApproximatelyEqual(to: 0.5, absoluteTolerance: 1e-3))
    #expect(options.maxResults == 3)
    #expect(options.displayNamesLocale == "fr")
    #expect(options.categoryAllowlist == ["speech", "music"])
    #expect(options.categoryDenylist == ["noise"])
  }

  @Test func `runtime registration and initialization`() throws {
    var options = AudioClassifierOptions()
    options.baseOptions.modelAssetPath = "/nonexistent/audio_classifier.task"

    let optionsError = try #require(throws: TasksError.self) {
      _ = try AudioClassifier(options: options)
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
      _ = try AudioClassifier(modelPath: "/nonexistent/audio_classifier.task")
    }
    #expect(pathError.code == .invalidArgument || pathError.code == .notFound)
    #expect(
      pathError.localizedDescription.contains("Unable to open file") == true,
      "Unexpected error: \(pathError.localizedDescription)"
    )
  }

  @Test func `execution method signatures compile`() {
    let _: (AudioClassifier) -> (AudioData) throws -> AudioClassifierResult =
      AudioClassifier.classify(audioClip:)
    let _: (AudioClassifier) -> (AudioData, Int) throws -> Void =
      AudioClassifier.classifyAsync(audioBlock:timestampInMilliseconds:)
    let _: (AudioClassifier) -> () throws -> Void = AudioClassifier.close
    let _: (Int, Double, Int) throws -> AudioRecord =
      AudioClassifier.createAudioRecord(channelCount:sampleRate:bufferLength:)
    let _: (AudioRecord) -> () throws -> Void = AudioRecord.startRecording
    let _: (AudioRecord) -> () throws -> Void = AudioRecord.stop
    let _: (AudioRecord) -> (Int, Int) throws -> FloatBuffer =
      AudioRecord.read(offset:length:)
  }

  @Test func `result container types`() throws {
    let category = ResultCategory(
      index: 0,
      score: 0.8,
      categoryName: "speech",
      displayName: "Speech"
    )
    #expect(category.index == 0)
    #expect(category.score.isApproximatelyEqual(to: 0.8, absoluteTolerance: 1e-3))
    #expect(category.categoryName == "speech")
    #expect(category.displayName == "Speech")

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

    let result = AudioClassifierResult(
      classificationResults: [classificationResult],
      timestampInMilliseconds: 1000
    )
    #expect(result.classificationResults.count == 1)
    #expect(result.timestampInMilliseconds == 1000)

    let format = AudioDataFormat(channelCount: 1, sampleRate: 16000)
    #expect(format.channelCount == 1)
    #expect(format.sampleRate.isApproximatelyEqual(to: 16000.0, absoluteTolerance: 1e-3))

    let formatMono = AudioDataFormat(sampleRate: 16000)
    #expect(formatMono.channelCount == 1)
    #expect(formatMono.sampleRate.isApproximatelyEqual(to: 16000.0, absoluteTolerance: 1e-3))

    let audioData = AudioData(format: format, sampleCount: 100)
    #expect(audioData.format.channelCount == 1)
    #expect(audioData.bufferLength == 100)

    let buffer = FloatBuffer(length: 10)
    try audioData.load(buffer: buffer, offset: 0, length: 10)

    let audioRecord = try AudioRecord(audioDataFormat: formatMono, bufferLength: 100)
    #expect(audioRecord.bufferLength == 100)
    #expect(audioRecord.audioDataFormat.channelCount == 1)
    #expect(throws: (any Error).self) {
      try audioData.load(audioRecord: audioRecord)
    }
  }
}
