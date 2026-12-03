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

#ifndef MEDIAPIPE_TASKS_C_RETRIEVAL_SEMANTIC_RETRIEVER_TEXT_CHUNKER_H_
#define MEDIAPIPE_TASKS_C_RETRIEVAL_SEMANTIC_RETRIEVER_TEXT_CHUNKER_H_

#include <stdint.h>

#include "mediapipe/tasks/c/core/mp_status.h"

#ifndef MP_EXPORT
#if defined(_MSC_VER)
#define MP_EXPORT __declspec(dllexport)
#else
#define MP_EXPORT __attribute__((visibility("default")))
#endif  // _MSC_VER
#endif  // MP_EXPORT

#ifdef __cplusplus
extern "C" {
#endif

// Mode for text chunking.
typedef enum MpChunkingMode {
  kMpChunkingModeCharacter = 0,
  kMpChunkingModeWord = 1,
} MpChunkingMode;

// Represents a list of text chunks produced by `MpTextChunkerChunk`.
typedef struct MpTextChunksResult {
  char** chunks;
  uint32_t chunks_count;
} MpTextChunksResult;

// Splits UTF-8 `text` into chunks according to `mode`. Free `result` with
// `MpTextChunkerCloseResult`.
MP_EXPORT MpStatus MpTextChunkerChunk(const char* text, int chunk_size,
                                      int chunk_overlap, int word_threshold,
                                      enum MpChunkingMode mode,
                                      struct MpTextChunksResult* result,
                                      char** error_msg);

// Frees memory owned inside `result` without freeing `result` itself.
MP_EXPORT void MpTextChunkerCloseResult(struct MpTextChunksResult* result);

#ifdef __cplusplus
}  // extern C
#endif

#endif  // MEDIAPIPE_TASKS_C_RETRIEVAL_SEMANTIC_RETRIEVER_TEXT_CHUNKER_H_
