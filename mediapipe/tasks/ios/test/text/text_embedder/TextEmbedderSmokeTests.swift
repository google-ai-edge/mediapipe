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
import MediaPipeTasksTextEmbedder
import RealModule
import Testing

struct TextEmbedderSmokeTests {

  @Test func `options coverage`() {
    var options = TextEmbedderOptions()
    options.l2Normalize = true
    options.quantize = false
    options.sentencePieceModelPath = "/tmp/sentencepiece.model"

    #expect(options.l2Normalize == true)
    #expect(options.quantize == false)
    #expect(options.sentencePieceModelPath == "/tmp/sentencepiece.model")

    var context = TextFormatContext()
    context.embeddingType = .retrievalQuery
    context.title = "Doc Title"
    context.textRole = .document
    #expect(context.embeddingType == .retrievalQuery)
    #expect(context.title == "Doc Title")
    #expect(context.textRole == .document)
  }

  @Test func `runtime registration and initialization`() throws {
    var options = TextEmbedderOptions()
    options.baseOptions.modelAssetPath = "/nonexistent/text_embedder.task"

    let optionsError = try #require(throws: TasksError.self) {
      _ = try TextEmbedder(options: options)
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
      _ = try TextEmbedder(modelPath: "/nonexistent/text_embedder.task")
    }
    #expect(pathError.code == .invalidArgument || pathError.code == .notFound)
    #expect(
      pathError.localizedDescription.contains("Unable to open file") == true,
      "Unexpected error: \(pathError.localizedDescription)"
    )
  }

  @Test func `execution method signatures compile`() {
    let _: (TextEmbedder, String) throws -> TextEmbedderResult = { embedder, text in
      try embedder.embed(text: text)
    }
    let _: (TextEmbedder) -> (String, TextFormatContext?) throws -> TextEmbedderResult =
      TextEmbedder.embed(text:textFormatContext:)
    let _: (Embedding, Embedding) throws -> Double =
      TextEmbedder.cosineSimilarity(embedding1:embedding2:)
  }

  @Test func `result container types`() {
    let embedding = Embedding(
      floatEmbedding: [1.0, 0.0],
      quantizedEmbedding: nil,
      headIndex: 0,
      headName: "head"
    )
    #expect(embedding.floatEmbedding == [1.0, 0.0])
    #expect(embedding.quantizedEmbedding == nil)
    #expect(embedding.headIndex == 0)
    #expect(embedding.headName == "head")

    let embeddingResult = EmbeddingResult(
      embeddings: [embedding],
      timestampInMilliseconds: 1000
    )
    #expect(embeddingResult.embeddings.count == 1)
    #expect(embeddingResult.timestampInMilliseconds == 1000)

    let result = TextEmbedderResult(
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

    let similarity = try TextEmbedder.cosineSimilarity(
      embedding1: embedding1,
      embedding2: embedding2
    )
    #expect(similarity.isApproximatelyEqual(to: 1.0, absoluteTolerance: 1e-3))
  }
}
