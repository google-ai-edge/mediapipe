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
import MediaPipeTasksImageSegmenter
import RealModule
import Testing

struct ImageSegmenterSmokeTests {

  @Test func `options and delegate coverage`() {
    var options = ImageSegmenterOptions()
    #expect(options.outputConfidenceMasks == true)
    #expect(options.outputCategoryMask == false)

    options.runningMode = .liveStream
    options.displayNamesLocale = "en"
    options.outputConfidenceMasks = false
    options.outputCategoryMask = true
    options.liveStreamResultHandler = { _, _ in }

    #expect(options.liveStreamResultHandler != nil)
    #expect(options.runningMode == .liveStream)
    #expect(options.displayNamesLocale == "en")
    #expect(options.outputConfidenceMasks == false)
    #expect(options.outputCategoryMask == true)
  }

  @Test func `runtime registration and initialization`() throws {
    var options = ImageSegmenterOptions()
    options.baseOptions.modelAssetPath =
      "/nonexistent/image_segmenter.task"

    let optionsError = try #require(throws: (any Error).self) {
      try ImageSegmenter(options: options)
    }
    let optionsNSError = optionsError as NSError
    #expect(optionsNSError.domain == TasksError.errorDomain)
    #expect(
      optionsNSError.code == TasksErrorCode.invalidArgument.rawValue
        || optionsNSError.code == TasksErrorCode.notFound.rawValue
    )
    #expect(
      optionsNSError.localizedDescription.contains("Unable to open file") == true,
      "Unexpected error: \(optionsNSError.localizedDescription)"
    )

    let modelPathError = try #require(throws: (any Error).self) {
      try ImageSegmenter(modelPath: "/nonexistent/image_segmenter.task")
    }
    let modelPathNSError = modelPathError as NSError
    #expect(modelPathNSError.domain == TasksError.errorDomain)
    #expect(
      modelPathNSError.code == TasksErrorCode.invalidArgument.rawValue
        || modelPathNSError.code == TasksErrorCode.notFound.rawValue
    )
    #expect(
      modelPathNSError.localizedDescription.contains("Unable to open file") == true,
      "Unexpected error: \(modelPathNSError.localizedDescription)"
    )
  }

  @Test func `execution method signatures compile`() {
    let _:
      (ImageSegmenter) -> (MPImage, ImageProcessingOptions?) throws ->
        ImageSegmenterResult =
        ImageSegmenter.segment(image:imageProcessingOptions:)
    let _:
      (ImageSegmenter) -> (MPImage, Int, ImageProcessingOptions?) throws ->
        ImageSegmenterResult =
        ImageSegmenter.segment(videoFrame:timestampInMilliseconds:imageProcessingOptions:)
    let _: (ImageSegmenter) -> (MPImage, Int, ImageProcessingOptions?) throws -> Void =
      ImageSegmenter.segmentAsync(image:timestampInMilliseconds:imageProcessingOptions:)
    let _: KeyPath<ImageSegmenter, [String]> = \ImageSegmenter.labels
  }

  @Test func `result container types`() throws {
    var uint8Pixel: UInt8 = 128
    let mask = Mask(
      uint8Data: &uint8Pixel,
      width: 1,
      height: 1
    )
    #expect(mask.width == 1)
    #expect(mask.height == 1)
    #expect(mask.dataType == .uInt8)

    var float32Pixel: Float = 0.5
    let floatMask = Mask(
      float32Data: &float32Pixel,
      width: 1,
      height: 1
    )
    #expect(floatMask.width == 1)
    #expect(floatMask.height == 1)
    #expect(floatMask.dataType == .float32)

    let result = ImageSegmenterResult(
      confidenceMasks: [floatMask],
      categoryMask: mask,
      qualityScores: [0.95],
      timestampInMilliseconds: 1000
    )
    let unwrappedConfidenceMasks = try #require(result.confidenceMasks)
    #expect(unwrappedConfidenceMasks.count == 1)
    #expect(result.categoryMask != nil)
    #expect(result.qualityScores.count == 1)
    let firstScore = try #require(result.qualityScores.first)
    #expect(firstScore.isApproximatelyEqual(to: 0.95, absoluteTolerance: 1e-3))
    #expect(result.timestampInMilliseconds == 1000)
  }
}
