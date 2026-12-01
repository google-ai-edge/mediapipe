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
import MediaPipeTasksTextEmbedder
import RealModule
import Testing

/// Unit tests for `TextEmbedder` across MobileBERT, Gecko, and EmbeddingGemma models.
struct TextEmbedderTests {

  private final class BundleToken {}

  static let bundle = Bundle(for: BundleToken.self)

  static let bertModelPath = bundle.path(
    forResource: "mobilebert_embedding_with_metadata",
    ofType: "tflite")

  static let text1 = "it's a charming and often affecting journey"

  static let text2 = "what a great and fantastic trip"

  static let floatDiffTolerance: Float = 1e-4

  static let doubleDiffTolerance: Double = 1e-4

  static let cosineSimilarityThreshold: Double = 0.95

  func assertTextEmbedderResultHasOneEmbedding(
    _ textEmbedderResult: TextEmbedderResult,
    sourceLocation: SourceLocation = #_sourceLocation
  ) {
    #expect(
      textEmbedderResult.embeddingResult.embeddings.count == 1,
      sourceLocation: sourceLocation
    )
  }

  func assertEmbeddingIsFloat(
    _ embedding: Embedding,
    sourceLocation: SourceLocation = #_sourceLocation
  ) {
    #expect(embedding.quantizedEmbedding == nil, sourceLocation: sourceLocation)
    #expect(embedding.floatEmbedding != nil, sourceLocation: sourceLocation)
  }

  func assertEmbedding(
    _ floatEmbedding: [Float],
    hasCount embeddingCount: Int,
    hasFirstValue firstValue: Float,
    sourceLocation: SourceLocation = #_sourceLocation
  ) {
    #expect(floatEmbedding.count == embeddingCount, sourceLocation: sourceLocation)
    #expect(
      floatEmbedding[0].isApproximatelyEqual(
        to: firstValue,
        absoluteTolerance: TextEmbedderTests.floatDiffTolerance),
      sourceLocation: sourceLocation
    )
  }

  func assertFloatEmbeddingResultsForEmbed(
    text: String,
    using textEmbedder: TextEmbedder,
    hasCount embeddingCount: Int,
    hasFirstValue firstValue: Float,
    sourceLocation: SourceLocation = #_sourceLocation
  ) throws -> Embedding {
    let textEmbedderResult = try textEmbedder.embed(text: text)
    assertTextEmbedderResultHasOneEmbedding(textEmbedderResult, sourceLocation: sourceLocation)
    assertEmbeddingIsFloat(
      textEmbedderResult.embeddingResult.embeddings[0],
      sourceLocation: sourceLocation)
    let floatEmbedding = try #require(
      textEmbedderResult.embeddingResult.embeddings[0].floatEmbedding,
      sourceLocation: sourceLocation)
    assertEmbedding(
      floatEmbedding,
      hasCount: embeddingCount,
      hasFirstValue: firstValue,
      sourceLocation: sourceLocation)

    return textEmbedderResult.embeddingResult.embeddings[0]
  }

  @Test func `embed with bert succeeds`() throws {

    let modelPath = try #require(TextEmbedderTests.bertModelPath)
    let textEmbedder = try TextEmbedder(modelPath: modelPath)

    let embedding1 = try assertFloatEmbeddingResultsForEmbed(
      text: TextEmbedderTests.text1,
      using: textEmbedder,
      hasCount: 512,
    hasFirstValue: 21.178507)

    let embedding2 = try assertFloatEmbeddingResultsForEmbed(
      text: TextEmbedderTests.text2,
      using: textEmbedder,
      hasCount: 512,
    hasFirstValue: 19.684338)

    let cosineSimilarity = try TextEmbedder.cosineSimilarity(
      embedding1: embedding1,
      embedding2: embedding2)

    #expect(cosineSimilarity >= TextEmbedderTests.cosineSimilarityThreshold)
  }

  @Test func `embed with gecko succeeds`() throws {
    let modelPath = try #require(
      TextEmbedderTests.bundle.path(forResource: "gecko", ofType: "task"))
    let textEmbedder = try TextEmbedder(modelPath: modelPath)

    var textFormatContext = TextFormatContext()
    textFormatContext.embeddingType = .retrievalQuery
    textFormatContext.textRole = .query

    let result = try textEmbedder.embed(
      text: TextEmbedderTests.text1,
      textFormatContext: textFormatContext)

    assertTextEmbedderResultHasOneEmbedding(result)
    #expect(result.embeddingResult.embeddings[0].floatEmbedding?.count == 768)
  }

  @Test func `embed with embedding gemma succeeds`() throws {
    let modelPath = try #require(
      TextEmbedderTests.bundle.path(forResource: "embedding_gemma", ofType: "task"))
    let textEmbedder = try TextEmbedder(modelPath: modelPath)

    var textFormatContext = TextFormatContext()
    textFormatContext.embeddingType = .retrievalQuery
    textFormatContext.textRole = .query

    let result1 = try textEmbedder.embed(
      text: TextEmbedderTests.text1,
      textFormatContext: textFormatContext)

    assertTextEmbedderResultHasOneEmbedding(result1)
    #expect(result1.embeddingResult.embeddings[0].floatEmbedding?.count == 768)

    let result2 = try textEmbedder.embed(
      text: TextEmbedderTests.text2,
      textFormatContext: textFormatContext)

    assertTextEmbedderResultHasOneEmbedding(result2)
    #expect(result2.embeddingResult.embeddings[0].floatEmbedding?.count == 768)

    let cosineSimilarity = try TextEmbedder.cosineSimilarity(
      embedding1: result1.embeddingResult.embeddings[0],
      embedding2: result2.embeddingResult.embeddings[0])

    #expect(cosineSimilarity.isApproximatelyEqual(to: 0.52, absoluteTolerance: 0.05))
  }

  @Test func `embed with L2 normalize and quantize options succeeds`() throws {
    let modelPath = try #require(TextEmbedderTests.bertModelPath)

    var normalizedOptions = TextEmbedderOptions()
    normalizedOptions.baseOptions.modelAssetPath = modelPath
    normalizedOptions.l2Normalize = true
    let normalizedEmbedder = try TextEmbedder(options: normalizedOptions)
    let normalizedResult = try normalizedEmbedder.embed(text: TextEmbedderTests.text1)
    let normalizedValues = try #require(
      normalizedResult.embeddingResult.embeddings.first?.floatEmbedding)
    let normSquared = normalizedValues.reduce(Float.zero) { $0 + $1 * $1 }
    #expect(
      normSquared.isApproximatelyEqual(
        to: 1.0, absoluteTolerance: TextEmbedderTests.floatDiffTolerance)
    )

    var quantizedOptions = normalizedOptions
    quantizedOptions.quantize = true
    let quantizedEmbedder = try TextEmbedder(options: quantizedOptions)
    let quantizedResult = try quantizedEmbedder.embed(text: TextEmbedderTests.text1)
    let quantizedEmbedding = try #require(quantizedResult.embeddingResult.embeddings.first)
    #expect(quantizedEmbedding.floatEmbedding == nil)
    #expect(quantizedEmbedding.quantizedEmbedding?.count == 512)
  }
}
