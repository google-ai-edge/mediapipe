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
import MediaPipeTasksImageEmbedder
import RealModule
import Testing

struct ImageEmbedderSmokeTests {

  @Test func `options and delegate coverage`() {
    var options = ImageEmbedderOptions()
    options.runningMode = .liveStream
    options.l2Normalize = true
    options.quantize = true
    options.liveStreamResultHandler = { _, _ in }

    #expect(options.liveStreamResultHandler != nil)
    #expect(options.runningMode == .liveStream)
    #expect(options.l2Normalize == true)
    #expect(options.quantize == true)
  }

  @Test func `runtime registration and initialization`() throws {
    var options = ImageEmbedderOptions()
    options.baseOptions.modelAssetPath = "/nonexistent/embedder.task"

    let optionsError = try #require(throws: (any Error).self) {
      _ = try ImageEmbedder(options: options)
    }
    let optionsNsError = optionsError as NSError
    #expect(optionsNsError.domain == TasksError.errorDomain)
    #expect(
      optionsNsError.code == TasksErrorCode.invalidArgument.rawValue
        || optionsNsError.code == TasksErrorCode.notFound.rawValue
    )
    #expect(
      optionsNsError.localizedDescription.contains("Unable to open file") == true,
      "Unexpected error: \(optionsNsError.localizedDescription)"
    )

    let pathError = try #require(throws: (any Error).self) {
      _ = try ImageEmbedder(modelPath: "/nonexistent/embedder.task")
    }
    let pathNsError = pathError as NSError
    #expect(pathNsError.domain == TasksError.errorDomain)
    #expect(
      pathNsError.code == TasksErrorCode.invalidArgument.rawValue
        || pathNsError.code == TasksErrorCode.notFound.rawValue
    )
  }

  @Test func `execution method signatures compile`() {
    let _:
      (ImageEmbedder) -> (MPImage, ImageProcessingOptions?) throws ->
        ImageEmbedderResult =
        ImageEmbedder.embed(image:imageProcessingOptions:)
    let _:
      (ImageEmbedder) -> (MPImage, Int, ImageProcessingOptions?) throws ->
        ImageEmbedderResult =
        ImageEmbedder.embed(videoFrame:timestampInMilliseconds:imageProcessingOptions:)
    let _: (ImageEmbedder) -> (MPImage, Int, ImageProcessingOptions?) throws -> Void =
      ImageEmbedder.embedAsync(image:timestampInMilliseconds:imageProcessingOptions:)
    let _: (Embedding, Embedding) throws -> Double =
      ImageEmbedder.cosineSimilarity(embedding1:embedding2:)
  }

  @Test func `result container types`() {
    let embedding = Embedding(
      floatEmbedding: [0.1, 0.2, 0.3],
      quantizedEmbedding: nil,
      headIndex: 0,
      headName: "head"
    )
    #expect(embedding.floatEmbedding == [0.1, 0.2, 0.3])
    #expect(embedding.quantizedEmbedding == nil)
    #expect(embedding.headIndex == 0)
    #expect(embedding.headName == "head")

    let embeddingResult = EmbeddingResult(
      embeddings: [embedding],
      timestampInMilliseconds: 1000
    )
    #expect(embeddingResult.embeddings.count == 1)
    #expect(embeddingResult.timestampInMilliseconds == 1000)

    let result = ImageEmbedderResult(
      embeddingResult: embeddingResult,
      timestampInMilliseconds: 1000
    )
    #expect(result.embeddingResult.embeddings.count == 1)
    #expect(result.timestampInMilliseconds == 1000)
  }

  @Test func `cosine similarity`() throws {
    let embedding1 = Embedding(
      floatEmbedding: [1.0, 0.0],
      quantizedEmbedding: nil,
      headIndex: 0,
      headName: "head"
    )
    let embedding2 = Embedding(
      floatEmbedding: [1.0, 0.0],
      quantizedEmbedding: nil,
      headIndex: 0,
      headName: "head"
    )

    let similarity = try ImageEmbedder.cosineSimilarity(
      embedding1: embedding1,
      embedding2: embedding2
    )
    #expect(similarity.isApproximatelyEqual(to: 1.0, absoluteTolerance: 1e-3))
  }
}
