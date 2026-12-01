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
import MediaPipeTasksTestCommon
import Testing
import UIKit
import third_party_mediapipe_tasks_c_core_mp_status
import third_party_mediapipe_tasks_c_vision_core_image
import third_party_mediapipe_tasks_c_vision_image_segmenter_image_segmenter_result

struct ImageSegmenterSwiftTests {
  private final class BundleToken {}

  private enum TestFixture {
    static let deeplabModel = "deeplabv3"
    static let selfieModel = "selfie_segm_128_128_3"
    static let deeplabLabelCount = 21
  }

  private func path(
    _ name: String, _ ext: String, sourceLocation: SourceLocation = #_sourceLocation
  ) throws -> String {
    try #require(
      Bundle(for: BundleToken.self).path(forResource: name, ofType: ext),
      sourceLocation: sourceLocation)
  }

  private func image(
    _ name: String, sourceLocation: SourceLocation = #_sourceLocation
  ) throws -> MPImage {
    let imagePath = try path(name, "jpg", sourceLocation: sourceLocation)
    let uiImage = try #require(UIImage(contentsOfFile: imagePath), sourceLocation: sourceLocation)
    return try MPImage(uiImage: uiImage)
  }

  private func options(
    _ model: String,
    mode: VisionRunningMode = .image,
    sourceLocation: SourceLocation = #_sourceLocation
  ) throws -> ImageSegmenterOptions {
    ImageSegmenterOptions(
      baseOptions: BaseOptions(
        modelAssetPath: try path(model, "tflite", sourceLocation: sourceLocation)),
      runningMode: mode)
  }

  @Test func `result deep copies C masks and scores`() throws {
    let floats: [Float] = [0.0, 0.25, 0.5, 1.0]
    let bytes: [UInt8] = [0, 1, 2, 3]
    var cFloatMask: MpImagePtr?
    var cByteMask: MpImagePtr?
    try MpStatus.check {
      MpImageCreateFromFloatData(kMpImageFormatVec32F1, 2, 2, floats, 4, &cFloatMask, &$0)
    }
    try MpStatus.check {
      MpImageCreateFromUint8Data(kMpImageFormatGray8, 2, 2, bytes, 4, &cByteMask, &$0)
    }
    defer {
      for mask in [cFloatMask, cByteMask].compactMap({ $0 }) {
        MpImageFree(mask)
      }
    }
    var cMasks: [MpImagePtr?] = [cFloatMask]
    var scores: [Float] = [0.9]
    let result = try cMasks.withUnsafeMutableBufferPointer { masks in
      try scores.withUnsafeMutableBufferPointer { scoreBuffer in
        var cResult = MpImageSegmenterResult()
        cResult.confidence_masks = masks.baseAddress
        cResult.confidence_masks_count = 1
        cResult.category_mask = cByteMask
        cResult.has_category_mask = 1
        cResult.quality_scores = scoreBuffer.baseAddress
        cResult.quality_scores_count = 1
        return try ImageSegmenterResult(cResult: cResult, timestampInMilliseconds: 7)
      }
    }
    #expect(result.confidenceMasks?.first?.float32Elements == floats)
    #expect(result.categoryMask?.uint8Elements == bytes)
    #expect(result.qualityScores == [0.9])
    #expect(result.timestampInMilliseconds == 7)
  }

  @Test func `empty C result produces nil masks and empty scores`() throws {
    let empty = try ImageSegmenterResult(
      cResult: MpImageSegmenterResult(), timestampInMilliseconds: 0)
    #expect(empty.confidenceMasks == nil)
    #expect(empty.categoryMask == nil)
    #expect(empty.qualityScores == [])
  }

  @Test func `init fails with missing model`() {
    let error = #expect(throws: TasksError.self) {
      try ImageSegmenter(options: ImageSegmenterOptions())
    }
    #expect(error?.code == .invalidArgument)
  }

  @Test func `init fails with nonexistent model path`() {
    #expect(throws: TasksError.self) {
      try ImageSegmenter(modelPath: "/nonexistent/model.tflite")
    }
  }

  @Test func `init fails in live stream mode without result handler`() throws {
    let liveStreamWithoutHandler = try options(TestFixture.selfieModel, mode: .liveStream)
    let error = #expect(throws: TasksError.self) {
      try ImageSegmenter(options: liveStreamWithoutHandler)
    }
    #expect(error?.code == .invalidArgument)
  }

  @Test func `init fails in image mode with result handler`() throws {
    var imageWithHandler = try options(TestFixture.selfieModel)
    imageWithHandler.liveStreamResultHandler = { _, _ in }
    let error = #expect(throws: TasksError.self) {
      try ImageSegmenter(options: imageWithHandler)
    }
    #expect(error?.code == .invalidArgument)
  }

  @Test func `segment image outputs confidence masks and labels`() throws {
    let catImage = try image("cat")
    let segmenter = try ImageSegmenter(options: options(TestFixture.deeplabModel))
    #expect(segmenter.labels.count == TestFixture.deeplabLabelCount)
    #expect(segmenter.labels.first == "background")
    #expect(segmenter.labels[8] == "cat")

    let confidence = try segmenter.segment(image: catImage)
    #expect(confidence.categoryMask == nil)
    let masks = try #require(confidence.confidenceMasks)
    #expect(masks.count == TestFixture.deeplabLabelCount)
    #expect(masks[8].dataType == .float32)
    #expect(masks[8].width == Int(catImage.width))
    #expect(masks[8].height == Int(catImage.height))
    #expect(masks[8].float32Elements.allSatisfy { (0.0...1.0).contains($0) } == true)
  }

  @Test func `segment image outputs category mask`() throws {
    let catImage = try image("cat")
    let categoryOptions = ImageSegmenterOptions(
      baseOptions: BaseOptions(modelAssetPath: try path(TestFixture.deeplabModel, "tflite")),
      outputConfidenceMasks: false,
      outputCategoryMask: true
    )
    let category = try ImageSegmenter(options: categoryOptions).segment(image: catImage)
    #expect(category.confidenceMasks == nil)
    let categoryMask = try #require(category.categoryMask)
    #expect(categoryMask.dataType == .uInt8)
    #expect(categoryMask.uint8Elements.contains(8) == true)
    #expect(categoryMask.uint8Elements.allSatisfy { $0 < TestFixture.deeplabLabelCount } == true)
  }

  @Test func `segment rejects unsupported and out of bounds region of interest`() throws {
    let mozart = try image("mozart_square")
    let segmenter = try ImageSegmenter(options: options(TestFixture.selfieModel))

    let unsupportedROIError = #expect(throws: TasksError.self) {
      try segmenter.segment(
        image: mozart,
        imageProcessingOptions: ImageProcessingOptions(
          regionOfInterest: CGRect(x: 0.1, y: 0.1, width: 0.5, height: 0.5)))
    }
    #expect(unsupportedROIError?.code == .invalidArgument)

    let outOfBoundsROIError = #expect(throws: TasksError.self) {
      try segmenter.segment(
        image: mozart,
        imageProcessingOptions: ImageProcessingOptions(
          regionOfInterest: CGRect(x: -0.1, y: 0.0, width: 0.5, height: 0.5)))
    }
    #expect(outOfBoundsROIError?.code == .invalidArgument)
  }

  @Test func `segment rejects mismatched running modes`() throws {
    let mozart = try image("mozart_square")

    let imageSegmenter = try ImageSegmenter(options: options(TestFixture.selfieModel, mode: .image))
    let imageVideoError = #expect(throws: TasksError.self) {
      try imageSegmenter.segment(videoFrame: mozart, timestampInMilliseconds: 0)
    }
    #expect(imageVideoError?.code == .invalidArgument)
    let imageAsyncError = #expect(throws: TasksError.self) {
      try imageSegmenter.segmentAsync(image: mozart, timestampInMilliseconds: 0)
    }
    #expect(imageAsyncError?.code == .invalidArgument)

    let videoSegmenter = try ImageSegmenter(options: options(TestFixture.selfieModel, mode: .video))
    let videoImageError = #expect(throws: TasksError.self) {
      try videoSegmenter.segment(image: mozart)
    }
    #expect(videoImageError?.code == .invalidArgument)
    let videoAsyncError = #expect(throws: TasksError.self) {
      try videoSegmenter.segmentAsync(image: mozart, timestampInMilliseconds: 0)
    }
    #expect(videoAsyncError?.code == .invalidArgument)

    var liveOptions = try options(TestFixture.selfieModel, mode: .liveStream)
    liveOptions.liveStreamResultHandler = { _, _ in }
    let liveSegmenter = try ImageSegmenter(options: liveOptions)
    let liveImageError = #expect(throws: TasksError.self) {
      try liveSegmenter.segment(image: mozart)
    }
    #expect(liveImageError?.code == .invalidArgument)
    let liveVideoError = #expect(throws: TasksError.self) {
      try liveSegmenter.segment(videoFrame: mozart, timestampInMilliseconds: 0)
    }
    #expect(liveVideoError?.code == .invalidArgument)
  }

  @Test func `segment video frames at monotonic timestamps`() throws {
    let mozart = try image("mozart_square")
    let segmenter = try ImageSegmenter(options: options(TestFixture.selfieModel, mode: .video))

    let first = try segmenter.segment(videoFrame: mozart, timestampInMilliseconds: 0)
    #expect(first.timestampInMilliseconds == 0)
    #expect(first.confidenceMasks?.count == 2)

    let second = try segmenter.segment(videoFrame: mozart, timestampInMilliseconds: 33)
    #expect(second.timestampInMilliseconds == 33)
    #expect(second.confidenceMasks?.count == 2)
  }

  @Test func `segment video rejects non monotonic and out of range timestamps`() throws {
    let mozart = try image("mozart_square")
    let segmenter = try ImageSegmenter(options: options(TestFixture.selfieModel, mode: .video))

    _ = try segmenter.segment(videoFrame: mozart, timestampInMilliseconds: 33)
    #expect(throws: TasksError.self) {
      try segmenter.segment(videoFrame: mozart, timestampInMilliseconds: 10)
    }
    let negativeError = #expect(throws: TasksError.self) {
      try segmenter.segment(videoFrame: mozart, timestampInMilliseconds: -1)
    }
    #expect(negativeError?.code == .invalidArgument)
    let maxError = #expect(throws: TasksError.self) {
      try segmenter.segment(videoFrame: mozart, timestampInMilliseconds: .max)
    }
    #expect(maxError?.code == .invalidArgument)
  }

  @Test func `live stream delivers results to handler`() async throws {
    let collector = LiveStreamCollector<LiveStreamEvent<ImageSegmenterResult>>()
    let mozart = try image("mozart_square")
    var liveOptions = try options(TestFixture.selfieModel, mode: .liveStream)
    liveOptions.liveStreamResultHandler = { outcome, timestamp in
      collector.record(outcome, timestampInMilliseconds: timestamp)
    }
    var segmenter: ImageSegmenter? = try ImageSegmenter(options: liveOptions)
    try segmenter?.segmentAsync(image: mozart, timestampInMilliseconds: 42)
    let event = try await collector.next(timeout: .seconds(10))
    #expect(event.timestampInMilliseconds == 42)
    #expect(try event.outcome.get().confidenceMasks?.count == 2)
    segmenter = nil
  }
}
