/* Copyright 2026 The MediaPipe Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "mediapipe/tasks/c/retrieval/semantic_retriever/text_chunker.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "absl/status/status.h"        // from @com_google_absl
#include "absl/strings/ascii.h"        // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "mediapipe/tasks/c/core/mp_status.h"
#include "mediapipe/tasks/c/core/mp_status_converter.h"
#include "mediapipe/tasks/cc/text/utils/genai_utils.h"

namespace mediapipe::tasks::c::retrieval::semantic_retriever {

absl::Status CppTextChunkerChunk(absl::string_view text, int chunk_size,
                                 int chunk_overlap, int word_threshold,
                                 enum MpChunkingMode mode,
                                 struct MpTextChunksResult* result) {
  if (result == nullptr) {
    return absl::InvalidArgumentError("Output result pointer cannot be null.");
  }
  *result = MpTextChunksResult{};

  if (chunk_size <= 0) {
    return absl::InvalidArgumentError("Chunk size must be positive.");
  }
  if (mode == kMpChunkingModeCharacter) {
    if (chunk_overlap < 0 || chunk_overlap >= chunk_size) {
      return absl::InvalidArgumentError(
          "Chunk overlap must be non-negative and less than chunk size.");
    }
  } else if (mode == kMpChunkingModeWord) {
    if (word_threshold <= 0 ||
        word_threshold == std::numeric_limits<int>::max()) {
      return absl::InvalidArgumentError(
          "Word threshold must be positive and less than INT_MAX.");
    }
    if (chunk_size > word_threshold) {
      return absl::InvalidArgumentError(
          "Chunk size (word chunk size) must be less than or equal to word "
          "threshold.");
    }
  } else {
    return absl::InvalidArgumentError("Unsupported chunking mode.");
  }

  if (absl::StripAsciiWhitespace(text).empty()) {
    return absl::OkStatus();
  }

  std::vector<std::string> cpp_chunks;
  if (mode == kMpChunkingModeCharacter) {
    cpp_chunks = ::mediapipe::tasks::text::utils::ChunkTextByCountingCharacters(
        text, chunk_size, chunk_overlap);
  } else {
    std::vector<::mediapipe::tasks::text::utils::TextChunk> raw_chunks =
        ::mediapipe::tasks::text::utils::ChunkText(text, word_threshold,
                                                   chunk_size);
    cpp_chunks.reserve(raw_chunks.size());
    for (const ::mediapipe::tasks::text::utils::TextChunk& chunk : raw_chunks) {
      cpp_chunks.emplace_back(chunk.text);
    }
  }

  result->chunks_count = static_cast<uint32_t>(cpp_chunks.size());
  if (!cpp_chunks.empty()) {
    result->chunks = new char*[cpp_chunks.size()];
    for (size_t i = 0; i < cpp_chunks.size(); ++i) {
      result->chunks[i] = strdup(cpp_chunks[i].c_str());
    }
  }
  return absl::OkStatus();
}

void CppTextChunkerCloseResult(struct MpTextChunksResult* result) {
  if (result == nullptr) {
    return;
  }
  if (result->chunks != nullptr) {
    for (uint32_t i = 0; i < result->chunks_count; ++i) {
      free(result->chunks[i]);
    }
    delete[] result->chunks;
    result->chunks = nullptr;
  }
  result->chunks_count = 0;
}

}  // namespace mediapipe::tasks::c::retrieval::semantic_retriever

extern "C" {

MP_EXPORT MpStatus MpTextChunkerChunk(const char* text, int chunk_size,
                                      int chunk_overlap, int word_threshold,
                                      enum MpChunkingMode mode,
                                      struct MpTextChunksResult* result,
                                      char** error_msg) {
  absl::Status status =
      mediapipe::tasks::c::retrieval::semantic_retriever::CppTextChunkerChunk(
          absl::NullSafeStringView(text), chunk_size, chunk_overlap,
          word_threshold, mode, result);
  return mediapipe::tasks::c::core::HandleStatus(status, error_msg);
}

MP_EXPORT void MpTextChunkerCloseResult(struct MpTextChunksResult* result) {
  mediapipe::tasks::c::retrieval::semantic_retriever::CppTextChunkerCloseResult(
      result);
}

}  // extern "C"
