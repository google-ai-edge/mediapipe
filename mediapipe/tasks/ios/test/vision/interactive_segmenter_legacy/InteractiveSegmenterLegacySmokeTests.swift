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

import CoreGraphics
import Foundation
import MediaPipeTasksInteractiveSegmenterLegacy
import RealModule
import Testing

struct InteractiveSegmenterLegacySmokeTests {

  @Test func `options coverage`() {
    var options = InteractiveSegmenterLegacyOptions()
    #expect(options.outputConfidenceMasks == true)
    #expect(options.outputCategoryMask == false)
    #expect(options.displayNamesLocale == "en")

    options.outputConfidenceMasks = false
    options.outputCategoryMask = true
    options.displayNamesLocale = "fr"

    #expect(options.outputConfidenceMasks == false)
    #expect(options.outputCategoryMask == true)
    #expect(options.displayNamesLocale == "fr")
  }

  @Test func `runtime registration and initialization`() throws {
    var options = InteractiveSegmenterLegacyOptions()
    options.baseOptions.modelAssetPath =
      "/nonexistent/interactive_segmenter.task"

    let optionsError = try #require(throws: (any Error).self) {
      try InteractiveSegmenterLegacy(options: options)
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
      try InteractiveSegmenterLegacy(modelPath: "/nonexistent/interactive_segmenter.task")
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
      (InteractiveSegmenterLegacy) -> (
        MPImage,
        RegionOfInterest,
        ImageProcessingOptions?
      ) throws -> InteractiveSegmenterLegacyResult =
        InteractiveSegmenterLegacy.segment(image:regionOfInterest:imageProcessingOptions:)
    let _: KeyPath<InteractiveSegmenterLegacy, [String]> = \InteractiveSegmenterLegacy.labels
  }

  @Test func `region of interest and result container`() throws {
    let keypoint = NormalizedKeypoint(
      location: CGPoint(x: 0.5, y: 0.5),
      label: "point",
      score: 1.0
    )
    let roiPoint = RegionOfInterest(keypoint: keypoint)
    #expect(roiPoint.keypoint != nil)
    #expect(roiPoint.scribbles == nil)

    let roiScribbles = RegionOfInterest(scribbles: [keypoint])
    #expect(roiScribbles.scribbles != nil)
    #expect(roiScribbles.keypoint == nil)

    var uint8Pixel: UInt8 = 128
    let mask = Mask(
      uint8Data: &uint8Pixel,
      width: 1,
      height: 1
    )

    let result = InteractiveSegmenterLegacyResult(
      confidenceMasks: nil,
      categoryMask: mask,
      qualityScores: [0.9],
      timestampInMilliseconds: 1000
    )
    #expect(result.confidenceMasks == nil)
    #expect(result.categoryMask != nil)
    #expect(result.qualityScores.count == 1)
    let firstScore = try #require(result.qualityScores.first)
    #expect(firstScore.isApproximatelyEqual(to: 0.9, absoluteTolerance: 1e-3))
    #expect(result.timestampInMilliseconds == 1000)
  }
}
