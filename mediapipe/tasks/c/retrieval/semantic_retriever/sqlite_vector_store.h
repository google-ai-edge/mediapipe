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

#ifndef MEDIAPIPE_TASKS_C_RETRIEVAL_SEMANTIC_RETRIEVER_SQLITE_VECTOR_STORE_H_
#define MEDIAPIPE_TASKS_C_RETRIEVAL_SEMANTIC_RETRIEVER_SQLITE_VECTOR_STORE_H_

#include <stdbool.h>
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

typedef struct MpSqliteVectorStoreInternal* MpSqliteVectorStorePtr;

// A simple key-value string pair representation for metadata.
typedef struct MpKeyValuePair {
  const char* key;
  const char* value;
} MpKeyValuePair;

// Represents the kind of content inside a multimodal query part.
typedef enum MpTaskPartKind {
  kMpTaskPartText = 0,
  kMpTaskPartImage = 1,
  kMpTaskPartAudio = 2
} MpTaskPartKind;

typedef struct MpTextPart {
  const char* text;
} MpTextPart;

typedef struct MpImagePart {
  const uint8_t* image_bytes;
  int image_bytes_size;
  const char* file_path;
} MpImagePart;

typedef struct MpAudioPart {
  const float* audio_data;
  int audio_data_size;
  const char* audio_path;
} MpAudioPart;

// A C-compatible representation of core::TaskPart.
typedef struct MpTaskPart {
  enum MpTaskPartKind kind;
  struct MpTextPart text_part;
  struct MpImagePart image_part;
  struct MpAudioPart audio_part;
} MpTaskPart;

// Represents a list of record IDs.
typedef struct MpRecordIdsResult {
  char** ids;
  uint32_t ids_count;
} MpRecordIdsResult;

// Represents a single record persisted in or read from `MpSqliteVectorStore`.
// Parent container records (`child_ids_count > 0`) may omit `embeddings`
// (`embeddings == NULL && embeddings_count == 0`).
typedef struct MpVectorStoreRecord {
  const char* id;
  const struct MpTaskPart* parts;
  int parts_count;
  const float* embeddings;
  int embeddings_count;
  bool has_similarity_score;
  float similarity_score;
  const struct MpKeyValuePair* metadata;
  int metadata_count;
  const char* parent_id;
  const char* const* child_ids;
  int child_ids_count;
} MpVectorStoreRecord;

// Represents a list of vector store records.
typedef struct MpVectorStoreRecordsResult {
  struct MpVectorStoreRecord* records;
  uint32_t records_count;
} MpVectorStoreRecordsResult;

// Frees the memory allocated inside an MpRecordIdsResult.
MP_EXPORT void MpSemanticRetrieverCloseRecordIdsResult(
    struct MpRecordIdsResult* result);

// Creates a SQLite-backed vector store at `database_path` (or in-memory when
// `database_path` is null, empty, or `":memory:"`) for vectors of size
// `embedding_dimension`.
MP_EXPORT MpStatus MpSqliteVectorStoreCreate(const char* database_path,
                                             int embedding_dimension,
                                             MpSqliteVectorStorePtr* store,
                                             char** error_msg);

// Inserts or replaces `records_count` records in `store`.
//
// Validates all input records upfront before mutating `store`, then deletes any
// superseded rows with matching IDs and stale child chunk rows before inserting
// the batch. Because deletion and batch insertion execute in separate SQLite
// statements/transactions, replacing existing records is not atomic across a
// subsequent SQLite I/O failure.
MP_EXPORT MpStatus MpSqliteVectorStoreUpsert(
    MpSqliteVectorStorePtr store, const struct MpVectorStoreRecord* records,
    int records_count, char** error_msg);

// Searches `store` for up to `limit` records whose cosine similarity to
// `query_embedding` is at least `min_similarity_score`, optionally restricted
// to records matching all `metadata_filter` pairs. Free `result` with
// `MpSqliteVectorStoreCloseRecordsResult`.
MP_EXPORT MpStatus MpSqliteVectorStoreSearch(
    MpSqliteVectorStorePtr store, const float* query_embedding,
    int query_embedding_size, int limit, float min_similarity_score,
    const struct MpKeyValuePair* metadata_filter, int metadata_filter_count,
    struct MpVectorStoreRecordsResult* result, char** error_msg);

// Fetches all stored records whose identifiers appear in `ids`. Free `result`
// with `MpSqliteVectorStoreCloseRecordsResult`.
MP_EXPORT MpStatus MpSqliteVectorStoreGetRecords(
    MpSqliteVectorStorePtr store, const char* const* ids, int ids_count,
    struct MpVectorStoreRecordsResult* result, char** error_msg);

// Returns all top-level record identifiers in `store`. Free `result` with
// `MpSemanticRetrieverCloseRecordIdsResult`.
MP_EXPORT MpStatus MpSqliteVectorStoreGetAllRecordIds(
    MpSqliteVectorStorePtr store, struct MpRecordIdsResult* result,
    char** error_msg);

// Deletes all records matching `ids` (including child chunk/part rows).
MP_EXPORT MpStatus MpSqliteVectorStoreDeleteByIds(MpSqliteVectorStorePtr store,
                                                  const char* const* ids,
                                                  int ids_count,
                                                  char** error_msg);

// Deletes all records matching all `metadata_filter` pairs (including child
// chunk/part rows).
MP_EXPORT MpStatus MpSqliteVectorStoreDeleteByMetadata(
    MpSqliteVectorStorePtr store, const struct MpKeyValuePair* metadata_filter,
    int metadata_filter_count, char** error_msg);

// Deletes every record in `store`.
MP_EXPORT MpStatus MpSqliteVectorStoreDeleteAll(MpSqliteVectorStorePtr store,
                                                char** error_msg);

// Frees memory owned inside `result` without freeing `result` itself.
MP_EXPORT void MpSqliteVectorStoreCloseRecordsResult(
    struct MpVectorStoreRecordsResult* result);

// Closes `store` and releases its underlying SQLite connection.
MP_EXPORT MpStatus MpSqliteVectorStoreClose(MpSqliteVectorStorePtr store,
                                            char** error_msg);

#ifdef __cplusplus
}  // extern C
#endif

#endif  // MEDIAPIPE_TASKS_C_RETRIEVAL_SEMANTIC_RETRIEVER_SQLITE_VECTOR_STORE_H_
