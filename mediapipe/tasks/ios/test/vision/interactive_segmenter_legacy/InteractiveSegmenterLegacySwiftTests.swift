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
import UIKit
import third_party_mediapipe_tasks_c_vision_interactive_segmenter_legacy_interactive_segmenter_legacy_lib

private final class BundleToken {}

struct InteractiveSegmenterLegacySwiftTests {
  private enum TestFixture {
    static let modelName = "ptm_512_hdt_ptm_woid"
    static let imageName = "cats_and_dogs"
    static let dogPoint = CGPoint(x: 0.44, y: 0.7)
    static let backgroundPoint = CGPoint(x: 0.02, y: 0.02)
    static let dogScribbles = [0.7, 0.71, 0.72].map {
      NormalizedKeypoint(location: CGPoint(x: 0.44, y: $0))
    }
  }

  private func path(
    _ name: String, _ ext: String, sourceLocation: SourceLocation = #_sourceLocation
  ) throws -> String {
    try #require(
      Bundle(for: BundleToken.self).path(forResource: name, ofType: ext),
      sourceLocation: sourceLocation)
  }

  private func makeSegmenter(
    categoryMask: Bool = false,
    displayNamesLocale: String = "en",
    sourceLocation: SourceLocation = #_sourceLocation
  ) throws -> InteractiveSegmenterLegacy {
    try InteractiveSegmenterLegacy(
      options: InteractiveSegmenterLegacyOptions(
        baseOptions: BaseOptions(
          modelAssetPath: path(
            TestFixture.modelName, "tflite", sourceLocation: sourceLocation)),
        outputConfidenceMasks: !categoryMask,
        outputCategoryMask: categoryMask,
        displayNamesLocale: displayNamesLocale))
  }

  private func makeImage(
    orientation: UIImage.Orientation = .up, sourceLocation: SourceLocation = #_sourceLocation
  ) throws -> MPImage {
    let imagePath = try path(TestFixture.imageName, "jpg", sourceLocation: sourceLocation)
    let uiImage = try #require(
      UIImage(contentsOfFile: imagePath), sourceLocation: sourceLocation)
    return try MPImage(uiImage: uiImage, orientation: orientation)
  }

  private func pixelIndex(of point: CGPoint, in mask: MPMask) -> Int {
    Int(point.y * CGFloat(mask.height)) * mask.width + Int(point.x * CGFloat(mask.width))
  }

  @Test func `options display names locale and labels`() throws {
    let defaultOptions = InteractiveSegmenterLegacyOptions()
    #expect(defaultOptions.outputConfidenceMasks == true)
    #expect(defaultOptions.outputCategoryMask == false)
    #expect(defaultOptions.displayNamesLocale == "en")
    defaultOptions.withCOptions { cOptions in
      #expect(cOptions.display_names_locale.map { String(cString: $0) } == "en")
      #expect(cOptions.output_confidence_masks == true)
      #expect(cOptions.output_category_mask == false)
    }

    let customOptions = InteractiveSegmenterLegacyOptions(displayNamesLocale: "fr")
    #expect(customOptions.displayNamesLocale == "fr")
    #expect(defaultOptions != customOptions)
    customOptions.withCOptions { cOptions in
      #expect(cOptions.display_names_locale.map { String(cString: $0) } == "fr")
    }

    let segmenter = try makeSegmenter(displayNamesLocale: "fr")
    #expect(segmenter.labels == [])
  }

  @Test func `region of interest bridges keypoint and scribbles to c`() throws {
    let keypoint = RegionOfInterest(keypoint: NormalizedKeypoint(location: TestFixture.dogPoint))
    try keypoint.withCRegionOfInterest { cRegion in
      #expect(cRegion.pointee.format == MP_REGION_OF_INTEREST_FORMAT_KEYPOINT)
      #expect(cRegion.pointee.keypoint.x.isApproximatelyEqual(to: 0.44, absoluteTolerance: 1e-6))
      #expect(cRegion.pointee.keypoint.y.isApproximatelyEqual(to: 0.7, absoluteTolerance: 1e-6))
      #expect(cRegion.pointee.scribble == nil)
    }
    try RegionOfInterest(scribbles: TestFixture.dogScribbles).withCRegionOfInterest { cRegion in
      #expect(cRegion.pointee.format == MP_REGION_OF_INTEREST_FORMAT_SCRIBBLE)
      #expect(cRegion.pointee.scribble_count == 3)
      let scribble = try #require(cRegion.pointee.scribble)
      #expect(scribble[2].y.isApproximatelyEqual(to: 0.72, absoluteTolerance: 1e-6))
    }
    let emptyScribblesError = #expect(throws: TasksError.self) {
      try RegionOfInterest(scribbles: []).withCRegionOfInterest { _ in }
    }
    #expect(emptyScribblesError?.code == .invalidArgument)
    #expect(
      Set([keypoint, keypoint, RegionOfInterest(scribbles: TestFixture.dogScribbles)]).count == 2)
  }

  @Test func `init validation errors`() {
    let emptyOptionsError = #expect(throws: TasksError.self) {
      try InteractiveSegmenterLegacy(options: .init())
    }
    #expect(emptyOptionsError?.code == .invalidArgument)
    #expect(throws: (any Error).self) {
      try InteractiveSegmenterLegacy(modelPath: "/nonexistent/model.tflite")
    }
  }

  @Test func `segment with keypoint produces category and confidence masks`() throws {
    let image = try makeImage()
    let region = RegionOfInterest(keypoint: NormalizedKeypoint(location: TestFixture.dogPoint))

    let category = try makeSegmenter(categoryMask: true).segment(
      image: image, regionOfInterest: region)
    #expect(category.confidenceMasks == nil)
    #expect(category.timestampInMilliseconds == 0)
    let categoryMask = try #require(category.categoryMask)
    #expect(categoryMask.dataType == .uInt8)
    #expect(categoryMask.width == Int(image.width))
    #expect(categoryMask.height == Int(image.height))
    let categories = categoryMask.uint8Elements
    #expect(categories[pixelIndex(of: TestFixture.dogPoint, in: categoryMask)] == 1)
    #expect(categories[pixelIndex(of: TestFixture.backgroundPoint, in: categoryMask)] == 0)

    let confidence = try makeSegmenter().segment(image: image, regionOfInterest: region)
    #expect(confidence.categoryMask == nil)
    let masks = try #require(confidence.confidenceMasks)
    #expect(masks.count == 2)
    let foreground = masks[1].float32Elements
    #expect(foreground[pixelIndex(of: TestFixture.dogPoint, in: masks[1])] > 0.5)
    #expect(foreground[pixelIndex(of: TestFixture.backgroundPoint, in: masks[1])] < 0.5)
  }

  @Test func `segment with scribbles and rotated image`() throws {
    let segmenter = try makeSegmenter(categoryMask: true)
    let result = try segmenter.segment(
      image: makeImage(), regionOfInterest: RegionOfInterest(scribbles: TestFixture.dogScribbles))
    let categoryMask = try #require(result.categoryMask)
    #expect(
      categoryMask.uint8Elements[pixelIndex(of: TestFixture.dogPoint, in: categoryMask)] == 1)

    let rotated = try makeSegmenter().segment(
      image: makeImage(orientation: .left),
      regionOfInterest: RegionOfInterest(
        keypoint: NormalizedKeypoint(location: TestFixture.dogPoint))
    )
    #expect(rotated.confidenceMasks?.count == 2)
    #expect(rotated.categoryMask == nil)
  }
}
